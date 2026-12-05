from types import SimpleNamespace

import pytest
import torch
from torch import nn
from transformers import PretrainedConfig

from pear.models.kernels import TrainingKernels
from pear.trainer import engine as engine_module
from pear.trainer.config import PearVeOmniEngineConfig
from pear.trainer.engine import PearVeOmniEngine, StreamedStepTrainModeCtx
from verl.utils import fsdp_utils
from verl.workers.config import FSDPOptimizerConfig, VeOmniOptimizerConfig
from verl.workers.engine import EngineRegistry
from verl.workers.engine.fsdp.transformer_impl import FSDPEngineWithLMHead
from verl.workers.engine.veomni.transformer_impl import VeOmniEngine, VeOmniEngineWithLMHead

# the fake below by class path, as the engine config names the kernels
KERNELS = f"{__name__}.FakeKernels"
EVENTS = []  # what the fakes were asked to do, in order
# the fp32 parts the family's config gives the engine (pear/models/qwen3_5/config.yaml)
FP32_PRECISION = {"fp32_residual": True, "fp32_modules": ["model.visual"], "fp32_modules_tf32": True}
CONFIGURED_LR = 1e-6  # the learning rate the engine is configured with
CHECKPOINT_LR = 5e-6  # the learning rate a checkpoint's schedule carries


class FakeKernels(TrainingKernels):
    """Training kernels that record what the engine asks of them."""

    @classmethod
    def check_config(cls, engine_config) -> None:
        fp32_settings = (
            engine_config.fp32_residual,
            tuple(engine_config.fp32_modules),
            engine_config.fp32_modules_tf32,
        )
        EVENTS.append(("check_config", *fp32_settings))

    @classmethod
    def install(cls, module, fp32_residual, use_fused_kernels, fused_kernels_backend) -> None:
        EVENTS.append(("install", next(module.parameters()).device.type, fp32_residual))

    @classmethod
    def check_model(cls, use_remove_padding, use_fused_kernels, fused_kernels_backend) -> None:
        EVENTS.append(("check_model",))

    @classmethod
    def install_gpu_backend(cls, module) -> None:
        EVENTS.append(("install_gpu_backend",))

    @classmethod
    def install_checkpointing(cls, module) -> None:
        EVENTS.append(("install_checkpointing",))

    @classmethod
    def run_checked(cls, run, before_rerun):
        return run()


class TinyBlock(nn.Module):
    """A vision block: a layer the model wraps."""

    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Linear(2, 2)


class TinyTower(nn.Module):
    """A vision tower with its own parameters around its blocks."""

    def __init__(self) -> None:
        super().__init__()
        self.config = SimpleNamespace(_attn_implementation="flash_attention_4")
        self.patch_embed = nn.Linear(2, 2)
        self.blocks = nn.ModuleList([TinyBlock()])

    def forward(self, x):
        return self.patch_embed(x)

    def set_reshard_after_forward(self, reshard_after_forward, recurse=True) -> None:
        EVENTS.append(("reshard_after_forward", reshard_after_forward, recurse))


class TinyModel(nn.Module):
    """VeOmni's model as the engine sees it: its wrapped layers, a vision tower, HF's gradient checkpointing."""

    _no_split_modules = {"TinyBlock", "TinyLayer"}

    def __init__(self) -> None:
        super().__init__()
        self.config = SimpleNamespace(tie_word_embeddings=False)
        self.model = nn.Module()
        self.model.visual = TinyTower()
        self.model.language_model = nn.Module()
        self.model.language_model.embed_tokens = nn.Embedding(4, 2)
        self.lm_head = nn.Linear(2, 2)

    def forward(self, input_ids=None, cu_seqlens=None):
        return input_ids

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs) -> None:
        EVENTS.append(("gradient_checkpointing", gradient_checkpointing_kwargs))


class TwoTowerConfig(PretrainedConfig):
    """A model config with a language model's and a vision tower's sub-configs, as Qwen3.5's."""

    sub_configs = {"text_config": PretrainedConfig, "vision_config": PretrainedConfig}

    def __init__(self, **kwargs) -> None:
        self.text_config = PretrainedConfig()
        self.vision_config = PretrainedConfig()
        super().__init__(**kwargs)


@pytest.fixture
def events():
    """The fakes' record, empty at the start of a test."""
    EVENTS.clear()

    return EVENTS


@pytest.fixture
def nvidia_gpu(monkeypatch):
    """The engine registry's lookup as on an NVIDIA GPU machine."""
    monkeypatch.setenv("VERL_ENGINE_DEVICE", "cuda")
    monkeypatch.setenv("VERL_ENGINE_VENDOR", "nvidia")


class EngineUnderTest:
    """A PearVeOmniEngine without verl's constructor, which needs a process group and VeOmni's parallel state."""

    @staticmethod
    def of(kernels=None, **engine_config) -> PearVeOmniEngine:
        engine = object.__new__(PearVeOmniEngine)
        engine.kernels = kernels
        engine.fp32_roots = []
        engine.streamed_adamw = None
        engine.use_remove_padding = True
        engine.ulysses_sequence_parallel_size = 4
        engine.engine_config = SimpleNamespace(**engine_config)
        engine.model_config = SimpleNamespace(
            hf_config=PretrainedConfig(attn_implementation="flash_attention_4", pad_token_id=0),
            local_path="/model",
            fused_kernel_options={"impl_backend": "torch"},
            use_fused_kernels=True,
            enable_gradient_checkpointing=True,
            gradient_checkpointing_retain_attention=True,
            enable_activation_offload=False,
        )

        return engine


def test_the_registry_builds_pear_s_veomni_engine_for_a_language_model_only(nvidia_gpu):
    assert EngineRegistry.get_engine_cls("language_model", "veomni") is PearVeOmniEngine
    assert not issubclass(EngineRegistry.get_engine_cls("value_model", "veomni"), PearVeOmniEngine)


def test_the_residual_stream_and_the_streamed_step_need_kernels_and_optimizer_offload(nvidia_gpu):
    with pytest.raises(ValueError, match="actor.veomni.fp32_residual requires actor.veomni.kernels"):
        PearVeOmniEngineConfig(fp32_residual=True)
    with pytest.raises(ValueError, match="optimizer_offload_step requires training with optimizer_offload"):
        PearVeOmniEngineConfig(kernels=KERNELS, optimizer_offload_step=True)

    PearVeOmniEngineConfig(kernels=KERNELS, optimizer_offload=True, optimizer_offload_step=True)
    # VeOmni's own inputs: fp32 modules
    PearVeOmniEngineConfig(fp32_modules=["model.visual"])
    # without PEAR's keys the engine it builds is verl's in what it does
    PearVeOmniEngineConfig()


def test_with_kernels_the_fsdp_engine_s_optimizer_runs_on_the_fields_both_configs_share():
    veomni_config = VeOmniOptimizerConfig(
        lr=1e-6, weight_decay=0.1, betas=(0.9, 0.95), clip_grad=0.5, lr_warmup_steps=3
    )
    fsdp_config = PearVeOmniEngine.new_fsdp_optimizer_config(veomni_config)

    assert isinstance(fsdp_config, FSDPOptimizerConfig)
    assert (fsdp_config.optimizer, fsdp_config.optimizer_impl, fsdp_config.lr_scheduler_type) == (
        "AdamW",
        "torch.optim",
        "constant",
    )
    assert (
        fsdp_config.lr,
        fsdp_config.weight_decay,
        tuple(fsdp_config.betas),
        fsdp_config.clip_grad,
        fsdp_config.lr_warmup_steps,
    ) == (
        1e-6,
        0.1,
        (0.9, 0.95),
        0.5,
        3,
    )
    # VeOmni's own schedule has no counterpart in the FSDP engine's
    with pytest.raises(ValueError, match=r"actor.optim \{'lr_min': 1e-07\}"):
        PearVeOmniEngine.new_fsdp_optimizer_config(VeOmniOptimizerConfig(lr_min=1e-7))


def test_with_kernels_veomni_s_model_code_is_adapted_patched_and_sharded(monkeypatch, events):
    build_kwargs = {}  # what the stand-ins of VeOmni's builders were given

    def build_foundation_model(
        config_path, weights_path, torch_dtype, attn_implementation, ops_implementation, init_device
    ):
        events.append(("build_foundation_model", torch_dtype, attn_implementation, ops_implementation, init_device))
        build_kwargs["config"] = config_path
        with torch.device("meta"):
            return TinyModel()

    def build_parallelize_model(module, **kwargs):
        events.append(("build_parallelize_model", kwargs["enable_gradient_checkpointing"]))
        build_kwargs.update(kwargs, fp32_classes=module.get_ignore_modules_in_mixed_precision())
        return module

    monkeypatch.setattr(engine_module, "build_foundation_model", build_foundation_model)
    monkeypatch.setattr(engine_module, "_build_ops_implementation_config", lambda engine_config: "ops")
    monkeypatch.setattr(engine_module, "retain_attention_in_checkpoints", lambda model: events.append(("retain",)))
    monkeypatch.setattr(engine_module, "set_fp32_matmul_tf32", lambda enable: events.append(("tf32", enable)))
    monkeypatch.setattr(engine_module, "load_safetensors_index", lambda path: {"lm_head.weight": "model.safetensors"})
    monkeypatch.setattr(engine_module, "build_parallelize_model", build_parallelize_model)
    monkeypatch.setattr(
        FSDPEngineWithLMHead, "_build_optimizer", lambda self, module: events.append(("optimizer",)) or "optimizer"
    )
    monkeypatch.setattr(
        FSDPEngineWithLMHead,
        "_build_lr_scheduler",
        lambda self, optimizer: events.append(("lr_scheduler", optimizer)) or "lr_scheduler",
    )
    monkeypatch.setattr(PearVeOmniEngine, "_maybe_apply_async_activation_offload", lambda self, module: None)
    monkeypatch.setattr(
        engine_module,
        "enable_activation_offloading",
        lambda model, strategy, enable_ckpt: events.append(("activation_offload", strategy, enable_ckpt)),
    )
    monkeypatch.setattr(PearVeOmniEngine, "_warm_up_replicate_group", lambda self, module: events.append(("warm_up",)))

    engine = EngineUnderTest.of(
        FakeKernels,
        **FP32_PRECISION,
        mixed_precision=True,
        forward_only=False,
        optimizer_offload_step=False,
        init_device="meta",
        enable_full_shard=True,
        low_precision_reduce_scatter_comm=False,
        enable_fsdp_offload=False,
        enable_reentrant=False,
        forward_prefetch=False,
        broadcast_model_weights_from_rank0=False,
        ep_sharded_stream_load=True,
        basic_modules=[],
    )
    engine.model_config.enable_activation_offload = True
    engine._build_model_optimizer()

    # VeOmni's model code in fp32 on the meta device with the model config's attention, HF's gradient checkpointing,
    # the kernels' patches, then VeOmni's sharding, the FSDP engine's activation offload and replicate
    # group warm-up, and the FSDP optimizer
    assert events == [
        ("check_config", True, ("model.visual",), True),
        ("build_foundation_model", "float32", "flash_attention_4", "ops", "meta"),
        ("gradient_checkpointing", {"use_reentrant": False}),
        ("retain",),
        ("install", "meta", True),
        ("check_model",),
        ("install_gpu_backend",),
        ("install_checkpointing",),
        ("tf32", True),
        ("build_parallelize_model", False),
        ("reshard_after_forward", True, True),
        ("activation_offload", "fsdp2", True),
        ("warm_up",),
        ("optimizer",),
        ("lr_scheduler", "optimizer"),
    ]
    # the fp32 units reshard after their forward as the FSDP engine's do; the config of the model is the FSDP engine's,
    # copied: VeOmni converts the config it is given in place
    assert (
        build_kwargs["config"] == engine.model_config.hf_config
        and build_kwargs["config"] is not engine.model_config.hf_config
    )
    # the layers take the residual stream uncast; the tower and its blocks are units of their own in fp32
    assert build_kwargs["mixed_precision"].enable and not build_kwargs["mixed_precision"].cast_forward_inputs
    # the untied token embedding and head units of their own, scoped to their place, as the FSDP engine shards them
    assert build_kwargs["basic_modules"] == [
        "TinyBlock",
        "TinyLayer",
        "TinyTower",
        "lm_head.Linear",
        "model.language_model.embed_tokens.Embedding",
    ]
    assert set(build_kwargs["fp32_classes"]) == {TinyTower, TinyBlock}
    assert (build_kwargs["weights_path"], build_kwargs["enable_reshard_after_forward"]) == ("/model", True)
    # the tower's attention on SDPA, its forward wrapped to run without autocast
    tower = engine.module.model.visual
    assert tower.config._attn_implementation == "sdpa"
    assert tower.forward.__wrapped__ == TinyTower.forward.__get__(tower)
    assert (engine.optimizer, engine.lr_scheduler, engine.pass_packed_cu_seqlens) == ("optimizer", "lr_scheduler", True)


def test_veomni_s_model_code_gets_the_language_model_s_attention_of_a_per_sub_config_mapping(monkeypatch, events):
    # the H100 recipe's: FlashAttention-3 for the language model, whose layers the kernels run, FlashAttention-2 for
    # the vision tower; HF keeps a mapping's entries on the sub-configs alone, its top level None
    def build_foundation_model(config_path, attn_implementation, **kwargs):
        events.append(("build_foundation_model", attn_implementation))
        with torch.device("meta"):
            return TinyModel()

    monkeypatch.setattr(engine_module, "build_foundation_model", build_foundation_model)
    monkeypatch.setattr(engine_module, "_build_ops_implementation_config", lambda engine_config: "ops")
    monkeypatch.setattr(engine_module, "retain_attention_in_checkpoints", lambda model: None)
    engine = EngineUnderTest.of(FakeKernels, mixed_precision=True, init_device="meta", fp32_residual=True)
    engine.model_config.hf_config = TwoTowerConfig(pad_token_id=0)
    engine.model_config.hf_config._attn_implementation = {
        "text_config": "flash_attention_3",
        "vision_config": "flash_attention_2",
    }

    engine._build_veomni_module()

    assert engine.model_config.hf_config._attn_implementation is None
    assert events[0] == ("build_foundation_model", "flash_attention_3")


def test_without_kernels_veomni_s_model_gets_the_fp32_modules(monkeypatch, events):
    monkeypatch.setattr(engine_module, "set_fp32_matmul_tf32", lambda enable: events.append(("tf32", enable)))
    engine = EngineUnderTest.of(
        fp32_modules=["model.visual"], fp32_modules_tf32=True, enable_full_shard=True, basic_modules=[]
    )
    module = TinyModel()

    # verl's VeOmniEngine._build_model_optimizer calls these around VeOmni's sharding
    engine._before_parallelize(module)
    basic_modules = engine._parallelize_basic_modules(module)
    engine._after_parallelize(module)

    # the fp32 modules: their own units in fp32, on SDPA, resharded after their forward, which runs without the
    # engine's autocast
    assert events == [("tf32", True), ("reshard_after_forward", True, True)]
    assert basic_modules == ["TinyBlock", "TinyLayer", "TinyTower"]
    assert set(module.get_ignore_modules_in_mixed_precision()) == {TinyTower, TinyBlock}
    tower = module.model.visual
    assert tower.config._attn_implementation == "sdpa"
    assert tower.forward.__wrapped__ == TinyTower.forward.__get__(tower)


def test_the_fp32_modules_compute_in_fp32_under_the_engine_s_bf16_autocast(monkeypatch):
    # the engine's forward runs under autocast in bf16 (FSDPEngineWithLMHead.forward_step), here the CPU's
    monkeypatch.setattr(fsdp_utils, "get_device_name", lambda: "cpu")
    monkeypatch.setattr(engine_module, "set_fp32_matmul_tf32", lambda enable: None)
    engine = EngineUnderTest.of(
        fp32_modules=["model.visual"], fp32_modules_tf32=False, enable_full_shard=True, basic_modules=[]
    )
    module = TinyModel()

    # the hooks verl's VeOmniEngine._build_model_optimizer calls around VeOmni's sharding
    engine._before_parallelize(module)
    engine._after_parallelize(module)

    with torch.autocast("cpu", dtype=torch.bfloat16):
        tower_output = module.model.visual(torch.ones(1, 2))
        head_output = module.lm_head(torch.ones(1, 2))

    # the tower's matmuls in fp32; the head's, outside the fp32 modules, in bf16
    assert (tower_output.dtype, head_output.dtype) == (torch.float32, torch.bfloat16)


def test_without_kernels_or_fp32_modules_the_sharding_is_verl_s(events):
    engine = EngineUnderTest.of(fp32_modules=[], basic_modules=["TinyLayer"])
    module = TinyModel()

    engine._before_parallelize(module)
    basic_modules = engine._parallelize_basic_modules(module)
    engine._after_parallelize(module)

    assert events == []
    assert basic_modules == ["TinyBlock", "TinyLayer"]
    assert not hasattr(module, "get_ignore_modules_in_mixed_precision")


def test_without_kernels_the_engine_builds_as_verl_s(monkeypatch, events):
    monkeypatch.setattr(VeOmniEngine, "_build_model_optimizer", lambda self: events.append(("verl",)))

    EngineUnderTest.of()._build_model_optimizer()

    assert events == [("verl",)]


@pytest.mark.parametrize("kernels", [None, FakeKernels])
def test_with_kernels_the_engine_takes_the_fsdp_engine_s_inputs_and_step(monkeypatch, kernels):
    for engine_class, engine_name in ((FSDPEngineWithLMHead, "fsdp"), (VeOmniEngineWithLMHead, "veomni")):
        monkeypatch.setattr(
            engine_class, "prepare_model_inputs", lambda self, batch, engine_name=engine_name: (engine_name, batch)
        )
    monkeypatch.setattr(FSDPEngineWithLMHead, "optimizer_step", lambda self: "fsdp step")
    monkeypatch.setattr(VeOmniEngine, "optimizer_step", lambda self: "veomni step")

    engine = EngineUnderTest.of(kernels)

    expected = "fsdp" if kernels else "veomni"
    assert engine.prepare_model_inputs("batch") == (expected, "batch")
    assert engine.optimizer_step() == f"{expected} step"


def test_a_resumed_engine_trains_at_the_configured_learning_rate(monkeypatch):
    def load_checkpoint(self, local_path, hdfs_path=None, del_local_after_load=True, **kwargs):
        # the checkpoint's learning rates, which the restored schedule carries
        for group in self.optimizer.param_groups:
            group["lr"] = group["initial_lr"] = CHECKPOINT_LR
        self.lr_scheduler.base_lrs = [CHECKPOINT_LR]

    monkeypatch.setattr(VeOmniEngine, "load_checkpoint", load_checkpoint)
    engine = EngineUnderTest.of()
    engine.optimizer = torch.optim.AdamW([nn.Parameter(torch.zeros(1))], lr=CONFIGURED_LR)
    engine.lr_scheduler = torch.optim.lr_scheduler.LambdaLR(engine.optimizer, lambda step: 1.0)

    engine.load_checkpoint("/checkpoint")

    assert engine.lr_scheduler.base_lrs == [CONFIGURED_LR]
    assert engine.optimizer.param_groups[0]["lr"] == pytest.approx(CONFIGURED_LR)


@pytest.mark.parametrize("is_param_offload_enabled", [False, True])
def test_optimizer_offload_step_keeps_the_optimizer_states_on_the_host(events, is_param_offload_enabled):
    engine = SimpleNamespace(
        engine_config=SimpleNamespace(optimizer_offload_step=True),
        is_param_offload_enabled=is_param_offload_enabled,
        is_optimizer_offload_enabled=True,
        to=lambda device, model, optimizer, grad: events.append((device, model, optimizer, grad)),
    )

    context = StreamedStepTrainModeCtx(engine)
    context._context_switch("cuda")
    context._context_switch("cpu")

    # onto the device: the model and its gradients only when they are offloaded; back to the host: as verl does
    onto_device_calls = [("cuda", True, False, True)] if is_param_offload_enabled else []
    assert events == [*onto_device_calls, ("cpu", is_param_offload_enabled, True, is_param_offload_enabled)]


@pytest.mark.parametrize("forward_only", [False, True])
def test_a_batch_the_gpu_backend_gives_up_reruns_without_its_gradients(monkeypatch, events, forward_only):
    def run_checked(run, before_rerun):
        events.append(("run_checked",))
        before_rerun()
        return run()

    monkeypatch.setattr(FakeKernels, "run_checked", staticmethod(run_checked))
    monkeypatch.setattr(
        VeOmniEngineWithLMHead,
        "forward_backward_batch",
        lambda self, data, loss_function, forward_only: events.append(("verl", data, forward_only)) or "outputs",
    )
    monkeypatch.setattr(PearVeOmniEngine, "optimizer_zero_grad", lambda self: events.append(("zero_grad",)))

    engine = EngineUnderTest.of(FakeKernels)
    assert engine.forward_backward_batch("batch", None, forward_only) == "outputs"
    dropped = [] if forward_only else [("zero_grad",)]
    assert events == [("run_checked",), *dropped, ("verl", "batch", forward_only)]

    # without the kernels: verl's run, once
    events.clear()
    assert EngineUnderTest.of().forward_backward_batch("batch", None, forward_only) == "outputs"
    assert events == [("verl", "batch", forward_only)]


@pytest.mark.parametrize("ready", [False, True])
def test_the_streamed_step_takes_over_once_the_states_live_on_the_host(events, ready):
    engine = EngineUnderTest.of(optimizer_offload_step=False)
    engine.optimizer = SimpleNamespace(step=lambda: events.append(("step",)))
    engine.streamed_adamw = SimpleNamespace(is_ready=lambda: ready, step=lambda: events.append(("streamed step",)))

    engine._optimizer_update()

    # states not all on the host take verl's update
    assert events == [("streamed step",) if ready else ("step",)]
