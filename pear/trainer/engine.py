import copy
import dataclasses
import gc
from collections.abc import Callable
from functools import partial
from inspect import signature

import torch
from tensordict import TensorDict
from torch.distributed.tensor import DTensor
from torch.optim.adam import _multi_tensor_adam
from veomni.arguments import MixedPrecisionConfig
from veomni.distributed.torch_parallelize import build_parallelize_model
from veomni.models.auto import build_foundation_model

from verl.models.transformers.attention_retention import retain_attention_in_checkpoints
from verl.utils import torch_functional as verl_F
from verl.utils.activation_offload import enable_activation_offloading
from verl.utils.device import set_fp32_matmul_tf32
from verl.utils.fsdp_utils import _autocast_disabled
from verl.utils.import_utils import load_class_from_fqn
from verl.workers.config import FSDPOptimizerConfig, VeOmniOptimizerConfig
from verl.workers.engine import EngineRegistry
from verl.workers.engine.fsdp.transformer_impl import FSDPEngineWithLMHead
from verl.workers.engine.veomni.transformer_impl import (
    EngineTrainModeCtx,
    VeOmniEngineWithLMHead,
    _build_ops_implementation_config,
)
from verl.workers.engine.veomni.utils import load_safetensors_index


# under verl's own backend name, in place of verl's class: on the vendor's key, which the registry looks up before the
# device keys verl's VeOmni engine is registered on
@EngineRegistry.register(model_type="language_model", backend=["veomni"], device="cuda", vendor="nvidia")
class PearVeOmniEngine(VeOmniEngineWithLMHead):
    """verl's VeOmni engine of a language model, with a model family's training kernels on VeOmni's own model code."""

    CONFIG_KEY = "actor.veomni"  # the engine's config in an actor config, which the errors name
    FP32_ATTENTION = "sdpa"  # the fp32 modules' attention: FlashAttention has no fp32 path
    # the optimizer config's fields of VeOmni's own schedule, which keep verl's defaults: with the kernels the FSDP
    # engine's optimizer and schedule run, which have none of them
    VEOMNI_SCHEDULE_FIELDS = ("optimizer", "lr_min", "lr_start", "lr_decay_ratio")
    # the leaves the FSDP engine shards as units of their own when untied (verl's _select_fsdp2_wrap_targets): VeOmni
    # keeps them in its root, gathered from the forward to the end of the backward
    OWN_UNIT_LEAVES = ("embed_tokens", "lm_head")

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)

        # verl's own config class (a reference policy's) has none of PEAR's keys: the engine is then verl's
        kernels_path = getattr(self.engine_config, "kernels", None)
        self.kernels = load_class_from_fqn(kernels_path, f"{self.CONFIG_KEY}.kernels") if kernels_path else None
        self.streamed_adamw = None
        self.fp32_roots: list[torch.nn.Module] = []  # the fp32 modules' roots, once VeOmni built the model

        if self.kernels is not None:
            # the kernels' model takes the FSDP engine's packed position_ids; VeOmni's own inputs compute theirs
            self._veomni_handles_position_ids = False
            # the FSDP engine's AdamW over every parameter: VeOmni's builder takes the norms and biases out of the
            # weight decay
            self.optimizer_config = self.new_fsdp_optimizer_config(self.optimizer_config)

    @classmethod
    def require_registered(cls, strategy: str) -> None:
        """Raise unless the engine registry builds this engine for a language model in this process."""
        engine_class = EngineRegistry.get_engine_cls("language_model", strategy)
        if engine_class is not cls:
            raise RuntimeError(
                f"{cls.CONFIG_KEY}.strategy={strategy} builds {engine_class.__name__}, not {cls.__name__}: the actor "
                f"would train without {cls.CONFIG_KEY}.kernels"
            )

    def initialize(self) -> None:
        super().initialize()

        if self.kernels is not None:
            # the model, its modules and the imported libraries leave the garbage collector's generations: a full
            # collection scans them, stalling the GPU's queue
            gc.collect()
            gc.freeze()

    def train_mode(self, **kwargs):
        return StreamedStepTrainModeCtx(self, **kwargs)

    def forward_backward_batch(
        self, data: TensorDict, loss_function: Callable, forward_only: bool = False
    ) -> list[TensorDict]:
        run = partial(super().forward_backward_batch, data, loss_function, forward_only)
        if self.kernels is None:
            return run()

        # a batch the GPU backend gives up after running it runs again: without the gradients of the run given up
        def before_rerun() -> None:
            if not forward_only:
                self.optimizer_zero_grad()

        return self.kernels.run_checked(run, before_rerun)

    def prepare_model_inputs(self, micro_batch: TensorDict):
        if self.kernels is None:
            return super().prepare_model_inputs(micro_batch)

        # the kernels' model takes the FSDP engine's inputs: VeOmni's transforms (its image masks, its sharding of the
        # pixels over the sequence-parallel ranks, its attention keyword arguments) are its own sequence parallelism's
        return FSDPEngineWithLMHead.prepare_model_inputs(self, micro_batch)

    def optimizer_step(self) -> float:
        if self.kernels is None:
            return super().optimizer_step()

        # the FSDP engine's step: its gradient clipping of an FSDP2 module, then the update (_optimizer_update)
        return FSDPEngineWithLMHead.optimizer_step(self)

    def load_checkpoint(
        self, local_path: str, hdfs_path: str | None = None, del_local_after_load: int = True, **kwargs
    ) -> None:
        configured_lrs = list(self.lr_scheduler.base_lrs) if self.lr_scheduler is not None else None

        super().load_checkpoint(local_path, hdfs_path=hdfs_path, del_local_after_load=del_local_after_load, **kwargs)

        # the configured learning rates win over the checkpoint's, as in the FSDP engine; the schedule keeps its
        # position
        if configured_lrs is not None:
            verl_F.apply_configured_lrs(self.optimizer, self.lr_scheduler, configured_lrs)

    def _build_model_optimizer(self) -> None:
        if self.kernels is None:
            super()._build_model_optimizer()
            return

        # here, not in the config class: the driver builds that too, and would import the kernels to ask them
        self.kernels.check_config(self.engine_config)

        module = self._build_veomni_module()
        self.pass_packed_cu_seqlens = "cu_seqlens" in signature(module.forward).parameters
        self._maybe_apply_async_activation_offload(module)
        self._before_parallelize(module)

        module = build_parallelize_model(
            module,
            init_device=self.engine_config.init_device,
            weights_path=self.model_config.local_path,
            enable_reshard_after_forward=self.engine_config.enable_full_shard,
            # the layers take the fp32 residual stream as it is, not cast to the parameters' bf16
            mixed_precision=MixedPrecisionConfig(
                enable=self.engine_config.mixed_precision, cast_forward_inputs=not self.engine_config.fp32_residual
            ),
            low_precision_reduce_scatter_comm=self.engine_config.low_precision_reduce_scatter_comm,
            # enabled already, as the FSDP engine enables it, with the kernels' recompute
            enable_gradient_checkpointing=False,
            enable_fsdp_offload=self.engine_config.enable_fsdp_offload,
            basic_modules=self._parallelize_basic_modules(module),
            enable_reentrant=self.engine_config.enable_reentrant,
            enable_forward_prefetch=self.engine_config.forward_prefetch,
            broadcast_model_weights_from_rank0=self.engine_config.broadcast_model_weights_from_rank0,
            ep_sharded_stream_load=self.engine_config.ep_sharded_stream_load,
            fqn_to_index_mapping=load_safetensors_index(self.model_config.local_path),
        )
        self._after_parallelize(module)

        # as the FSDP engine after its sharding: the checkpointed layers' inputs in pinned host memory, then the HSDP
        # replicate group's communicator set up while the device memory is still free
        if self.model_config.enable_activation_offload:
            enable_activation_offloading(module, "fsdp2", self.model_config.enable_gradient_checkpointing)
        self._warm_up_replicate_group(module)
        self.module = module

        if self.engine_config.forward_only:
            self.optimizer, self.lr_scheduler = None, None
        else:
            self.optimizer = FSDPEngineWithLMHead._build_optimizer(self, module)
            self.lr_scheduler = FSDPEngineWithLMHead._build_lr_scheduler(self, self.optimizer)

        # optimizer_offload_step streams the optimizer's states through the device in chunks
        if self.engine_config.optimizer_offload_step:
            self.streamed_adamw = StreamedAdamW(self.optimizer)

    def _build_veomni_module(self) -> torch.nn.Module:
        """VeOmni's own model code of the model, patched by the kernels."""
        hf_config = self.model_config.hf_config
        module = build_foundation_model(
            # the FSDP engine's config of the model, with its overrides (the tokenizer's special tokens among them)
            config_path=copy.deepcopy(hf_config),
            weights_path=self.model_config.local_path,
            torch_dtype="float32" if self.engine_config.mixed_precision else "bfloat16",
            # the language model's attention in the model config, which the kernels run under their own sequence
            # parallelism, not the engine config's (VeOmni's); a per-sub-config mapping leaves it on the text config
            attn_implementation=hf_config.get_text_config()._attn_implementation,
            ops_implementation=_build_ops_implementation_config(self.engine_config),
            init_device=self.engine_config.init_device,
        )

        # as the FSDP engine enables it: the attention outputs kept, the kernels' recompute added at their install
        if self.model_config.enable_gradient_checkpointing:
            module.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            if self.model_config.gradient_checkpointing_retain_attention:
                retain_attention_in_checkpoints(module)

        self._install_training_kernels(module)

        return module

    def _install_training_kernels(self, module: torch.nn.Module) -> None:
        """Install the kernels on the module VeOmni built, then their GPU backend, before it is sharded."""
        fused_kernel_options = self.model_config.fused_kernel_options
        fused_kernels_backend = fused_kernel_options.get("impl_backend") if fused_kernel_options is not None else None
        use_fused_kernels = self.model_config.use_fused_kernels

        # a fixed order: what the kernels install on any GPU, then the GPU backend, which wraps or replaces it
        self.kernels.install(
            module,
            fp32_residual=self.engine_config.fp32_residual,
            use_fused_kernels=use_fused_kernels,
            fused_kernels_backend=fused_kernels_backend,
        )
        self.kernels.check_model(self.use_remove_padding, use_fused_kernels, fused_kernels_backend)
        self.kernels.install_gpu_backend(module)
        if self.model_config.enable_gradient_checkpointing:
            self.kernels.install_checkpointing(module)

    def _before_parallelize(self, module: torch.nn.Module) -> None:
        # verl's own config class (a reference policy's) has no fp32 modules
        if getattr(self.engine_config, "fp32_modules", None):
            self.fp32_roots = self._prepare_fp32_modules(module)

    def _prepare_fp32_modules(self, module: torch.nn.Module) -> list[torch.nn.Module]:
        """The fp32 modules' roots, set up to run in fp32 under VeOmni's sharding."""
        roots = [module.get_submodule(name) for name in self.engine_config.fp32_modules]

        for root in roots:
            if hasattr(getattr(root, "config", None), "_attn_implementation"):
                root.config._attn_implementation = self.FP32_ATTENTION

        # their matmuls on TF32 tensor cores or in IEEE fp32: process-wide flags, every other matmul runs in bf16
        set_fp32_matmul_tf32(self.engine_config.fp32_modules_tf32)

        # VeOmni shards the instances of these classes inside its wrap targets without the mixed precision policy: the
        # roots' classes and those of the wrapped layers inside them
        wrapped_names = set(super()._parallelize_basic_modules(module))
        fp32_classes = tuple(
            {type(root) for root in roots}
            | {type(member) for root in roots for member in root.modules() if type(member).__name__ in wrapped_names}
        )
        module.get_ignore_modules_in_mixed_precision = lambda: fp32_classes

        return roots

    def _parallelize_basic_modules(self, module: torch.nn.Module) -> list[str]:
        # verl's, the fp32 modules' roots and, with the kernels, scoped to their place (VeOmni's <fqn>.<class>), the
        # untied token embedding and head, which the FSDP engine shards as units of their own
        names = set(super()._parallelize_basic_modules(module)) | {type(root).__name__ for root in self.fp32_roots}
        if self.kernels is not None and not module.config.tie_word_embeddings:
            names |= {
                f"{fqn}.{type(leaf).__name__}"
                for fqn, leaf in module.named_modules()
                if fqn.rpartition(".")[2] in self.OWN_UNIT_LEAVES
            }

        return sorted(names)

    def _after_parallelize(self, module: torch.nn.Module) -> None:
        for root in self.fp32_roots:
            # VeOmni keeps the units it shards outside mixed precision gathered from their forward to their backward;
            # the FSDP engine's reshard after the forward as every other unit
            root.set_reshard_after_forward(self.engine_config.enable_full_shard)
            # the engine runs the forward under autocast in bf16, which would lower these modules' matmuls back to it
            root.forward = _autocast_disabled(root.forward)

    def _optimizer_update(self) -> None:
        if self.streamed_adamw is not None and self.streamed_adamw.is_ready():
            self.streamed_adamw.step()
        else:
            super()._optimizer_update()

    @classmethod
    def new_fsdp_optimizer_config(cls, optimizer_config: VeOmniOptimizerConfig) -> FSDPOptimizerConfig:
        """The FSDP engine's optimizer config of the fields both engines' configs share."""
        default_by_field = {field.name: field.default for field in dataclasses.fields(VeOmniOptimizerConfig)}
        non_default_value_by_field = {
            name: getattr(optimizer_config, name)
            for name in cls.VEOMNI_SCHEDULE_FIELDS
            if getattr(optimizer_config, name) != default_by_field[name]
        }
        if non_default_value_by_field:
            raise ValueError(
                f"actor.optim {non_default_value_by_field}: with {cls.CONFIG_KEY}.kernels the FSDP engine's AdamW and "
                "schedule run, which have no such keys"
            )

        return FSDPOptimizerConfig(
            lr=optimizer_config.lr,
            lr_warmup_steps_ratio=optimizer_config.lr_warmup_steps_ratio,
            total_training_steps=optimizer_config.total_training_steps,
            weight_decay=optimizer_config.weight_decay,
            lr_warmup_steps=optimizer_config.lr_warmup_steps,
            betas=optimizer_config.betas,
            clip_grad=optimizer_config.clip_grad,
            lr_scheduler_type=optimizer_config.lr_scheduler_type,
            override_optimizer_config=optimizer_config.override_optimizer_config,
        )


class StreamedStepTrainModeCtx(EngineTrainModeCtx):
    """VeOmni's train mode under optimizer_offload_step."""

    def __init__(self, engine: PearVeOmniEngine, **kwargs) -> None:
        super().__init__(engine, **kwargs)

        # verl's own config class (a reference policy's) has no such key
        self.is_step_offloaded = getattr(engine.engine_config, "optimizer_offload_step", False) and not (
            self.disable_auto_offload
        )

    def _context_switch(self, device: str) -> None:
        if not (self.is_step_offloaded and device != "cpu"):
            return super()._context_switch(device)

        # the optimizer states stay on the host: the update brings them onto the device
        if self.engine.is_param_offload_enabled:  # the model and its gradients only
            self.engine.to(device=device, model=True, optimizer=False, grad=True)


class StreamedAdamW:
    """AdamW's step with its host-resident states streamed through the device in chunks, the update torch's own."""

    CHUNK_BYTES = 2 << 30  # host state bytes (exp_avg + exp_avg_sq) per chunk
    SLOTS = 3  # staging buffers on the device: one loading, one updating, one writing back

    # The states of a chunk come in on one stream while the compute stream updates the previous chunk with the
    # multi-tensor AdamW that AdamW.step runs (its updates are per tensor, so chunking changes nothing) and another
    # stream writes the chunk before back; the step counters stay on the host, so the bias corrections need no sync.
    def __init__(self, optimizer: torch.optim.AdamW):
        (group,) = optimizer.param_groups
        if group["fused"] or group["foreach"] is False:
            raise ValueError("the streamed AdamW step runs torch's multi-tensor AdamW, not a fused or for-loop one")

        self.optimizer = optimizer
        self.h2d = torch.cuda.Stream()
        self.d2h = torch.cuda.Stream()

        # the states exist before the first step, as AdamW makes them (zero moments, the step counters on the host),
        # so that it streams too: made on the device by the stock step, then offloaded, they would peak the device's
        # memory and pin the host's
        for p in group["params"]:
            if p.requires_grad:
                optimizer.state[p] = {
                    "step": torch.tensor(0.0, dtype=torch.float32),
                    "exp_avg": self.zeros(p),
                    "exp_avg_sq": self.zeros(p),
                }

    def is_ready(self) -> bool:
        """Whether every state is on the host."""
        states = [self.optimizer.state.get(p) for p in self.optimizer.param_groups[0]["params"] if p.grad is not None]
        return all(
            state and self.local(state["exp_avg"]).device.type == "cpu" and state["step"].device.type == "cpu"
            for state in states
        )

    @torch.no_grad()
    def step(self) -> None:
        group = self.optimizer.param_groups[0]
        params = [p for p in group["params"] if p.grad is not None]
        chunks = self.chunks(params)
        offsets = [self.offsets(chunk) for chunk in chunks]

        # the staging slots are allocated on the compute stream (a side stream's blocks would stay reserved for that
        # stream after the step); the copies into a slot wait for the write-back that last read it
        compute = torch.cuda.current_stream()
        capacity = max(total for _, total in offsets)
        buffers = [
            torch.empty(capacity, device="cuda", dtype=torch.float32) for _ in range(min(self.SLOTS, len(chunks)))
        ]
        freed = [None] * len(buffers)
        self.h2d.wait_stream(compute)  # the gradients are final, the slots allocated

        def load(i):
            slot = i % len(buffers)
            with torch.cuda.stream(self.h2d):
                if freed[slot] is not None:
                    self.h2d.wait_event(freed[slot])
                staged = []
                for p, (offset, n) in zip(chunks[i], offsets[i][0], strict=True):
                    state = self.optimizer.state[p]
                    exp_avg, exp_avg_sq = self.local(state["exp_avg"]), self.local(state["exp_avg_sq"])
                    m = buffers[slot][offset : offset + n].view_as(exp_avg)
                    v = buffers[slot][offset + n : offset + 2 * n].view_as(exp_avg_sq)
                    m.copy_(exp_avg, non_blocking=True)
                    v.copy_(exp_avg_sq, non_blocking=True)
                    staged.append((m, v))
                loaded = torch.cuda.Event()
                loaded.record(self.h2d)

            return staged, loaded

        beta1, beta2 = group["betas"]
        pending = [load(i) for i in range(len(buffers) - 1)]

        for i, chunk in enumerate(chunks):
            if i + len(buffers) - 1 < len(chunks):
                pending.append(load(i + len(buffers) - 1))
            staged, loaded = pending.pop(0)
            compute.wait_event(loaded)
            _multi_tensor_adam(
                [self.local(p) for p in chunk],
                [self.local(p.grad) for p in chunk],
                [m for m, _ in staged],
                [v for _, v in staged],
                [],
                [self.optimizer.state[p]["step"] for p in chunk],
                None,
                None,
                amsgrad=group["amsgrad"],
                has_complex=False,
                beta1=beta1,
                beta2=beta2,
                lr=group["lr"],
                weight_decay=group["weight_decay"],
                eps=group["eps"],
                maximize=group["maximize"],
                capturable=False,
                differentiable=False,
                decoupled_weight_decay=True,
            )
            updated = torch.cuda.Event()
            updated.record(compute)
            with torch.cuda.stream(self.d2h):
                self.d2h.wait_event(updated)
                for p, (m, v) in zip(chunk, staged, strict=True):
                    state = self.optimizer.state[p]
                    self.local(state["exp_avg"]).copy_(m, non_blocking=True)
                    self.local(state["exp_avg_sq"]).copy_(v, non_blocking=True)
                written = torch.cuda.Event()
                written.record(self.d2h)
            freed[i % len(buffers)] = written

        compute.wait_stream(self.d2h)  # the slots return to the compute stream's pool after the write-backs
        self.d2h.synchronize()  # the next step's copies read the host states again

    def chunks(self, params: list) -> list:
        """The parameters in order, cut where a chunk's host states reach CHUNK_BYTES."""
        chunks, current, size = [], [], 0

        for p in params:
            current.append(p)
            size += 2 * self.local(self.optimizer.state[p]["exp_avg"]).numel() * 4
            if size >= self.CHUNK_BYTES:
                chunks.append(current)
                current, size = [], 0
        if current:
            chunks.append(current)

        return chunks

    def offsets(self, chunk: list) -> tuple[list, int]:
        """Each parameter's (offset, numel) in a staging slot (exp_avg, then exp_avg_sq) and the slot's size."""
        offsets, total = [], 0

        for p in chunk:
            n = self.local(self.optimizer.state[p]["exp_avg"]).numel()
            offsets.append((total, n))
            total += 2 * n

        return offsets, total

    @classmethod
    def zeros(cls, param: torch.Tensor) -> torch.Tensor:
        """A zero state of the parameter in pinned host memory, with the parameter's placements."""
        local = cls.local(param)
        zeros = torch.zeros(local.shape, dtype=local.dtype, pin_memory=True)
        # the parameter's spec around the local zeros, as DTensor.to leaves a state (from_local would move a host tensor
        # to the mesh's device)
        return DTensor(zeros, param._spec, requires_grad=False) if isinstance(param, DTensor) else zeros

    @staticmethod
    def local(tensor: torch.Tensor) -> torch.Tensor:
        return tensor.to_local() if isinstance(tensor, DTensor) else tensor
