import os
from functools import partial

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from transformers import Qwen3_5ForConditionalGeneration
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5Config, Qwen3_5TextConfig, Qwen3_5VisionConfig

from pear.models.qwen3_5.trainer.training_kernels import Qwen3_5TrainingKernels
from pear.trainer.config import PearVeOmniEngineConfig
from verl import DataProto
from verl.trainer.config import CheckpointConfig
from verl.utils import tensordict_utils as tu
from verl.utils.device import get_device_capability
from verl.workers.config import ActorConfig, HFModelConfig, VeOmniOptimizerConfig
from verl.workers.engine import EngineRegistry
from verl.workers.utils.losses import ppo_loss
from verl.workers.utils.padding import left_right_2_no_padding

KERNELS = "pear.models.qwen3_5.trainer.training_kernels.Qwen3_5TrainingKernels"
WORLD_SIZE = 2  # GPUs: one FSDP2 shard group
SP = 2  # the Ulysses group over both GPUs: the kernels' attention, the Gated DeltaNet's context parallelism
SAMPLE_N = 4  # sequences of a batch
SEQUENCE_TOKEN_N = 96  # tokens of a sequence, its response the last half
SHARD_BYTES = "2MB"  # the checkpoint's file size: several files and their index, as a real checkpoint has
LR = 1e-3
# the fp32 parts the family's config gives the engine (pear/models/qwen3_5/config.yaml)
FP32_PRECISION = {"fp32_residual": True, "fp32_modules": ["model.visual"], "fp32_modules_tf32": True}
VISION = {"depth": 1, "hidden_size": 64, "num_heads": 2, "intermediate_size": 128, "out_hidden_size": 512}
IMAGE_TOKEN_ID, VIDEO_TOKEN_ID = 999, 998  # the placeholders, in the small vocabulary
TEXT_TOKEN_IDS = (10, 900)  # the range of the random text's token ids, below the placeholders
# the image batch's images by sample, in patches (t, h, w) merged 2 x 2 into tokens, which start at IMAGE_START: one
# image per sequence-parallel rank; the other samples are text
IMAGE_GRID_BY_SAMPLE = {0: (1, 4, 4), 2: (1, 8, 4)}
IMAGE_START = 4
# the attention as the recipes give it: the GPU backend's implementation as a string (GB300's), or as the language
# model's entry of a per-sub-config mapping (H100's), whose top level HF leaves unset
ATTENTION_FORMS = ("string", "mapping")


class TinyQwen3_5:
    """A small Qwen3.5 vision-language checkpoint with random weights."""

    @staticmethod
    def save(path: str) -> str:
        text_config = Qwen3_5TextConfig(
            hidden_size=512,
            intermediate_size=1024,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            linear_num_key_heads=2,
            linear_num_value_heads=4,
            vocab_size=1000,
            layer_types=["linear_attention", "full_attention"],
        )
        vision_config = Qwen3_5VisionConfig(**VISION)
        config = Qwen3_5Config(
            text_config=text_config.to_dict(),
            vision_config=vision_config.to_dict(),
            image_token_id=IMAGE_TOKEN_ID,
            video_token_id=VIDEO_TOKEN_ID,
            tie_word_embeddings=False,
        )
        torch.manual_seed(0)
        Qwen3_5ForConditionalGeneration(config).save_pretrained(path, max_shard_size=SHARD_BYTES)

        return path


class EngineRun:
    """PEAR's VeOmni engine on a checkpoint and its batches, with the kernels' GPU backend: a text batch's eval
    log-probs, a training step's grad norm, the log-probs after the update, then an image batch's log-probs,
    saved by rank 0."""

    def __init__(self, model_path: str, out_path: str, attention_form: str) -> None:
        self.model_path = model_path
        self.out_path = out_path
        self.attention_form = attention_form

    def run(self, rank: int, rendezvous: str) -> None:
        # VeOmni sizes its mesh from the launcher's variables, which torchrun and verl's workers set
        os.environ.update(WORLD_SIZE=str(WORLD_SIZE), RANK=str(rank), LOCAL_RANK=str(rank))
        torch.cuda.set_device(rank)
        dist.init_process_group("nccl", init_method=f"file://{rendezvous}", rank=rank, world_size=WORLD_SIZE)

        # the attention the GPU backend's Ulysses kernel runs, in the form the test is of
        implementation = Qwen3_5TrainingKernels.select_gpu_backend(get_device_capability()).attention_cls.implementation
        if self.attention_form == "mapping":
            implementation = {"text_config": implementation, "vision_config": "sdpa"}
        model_config = HFModelConfig(
            path=self.model_path,
            load_tokenizer=False,
            use_remove_padding=True,
            enable_gradient_checkpointing=True,
            use_fused_kernels=True,
            fused_kernel_options={"impl_backend": "torch"},
            override_config={"attn_implementation": implementation},
        )
        model_config.model_type = "language_model"
        engine_config, optimizer_config = self.configs()
        engine = EngineRegistry.new(
            model_type="language_model",
            backend=engine_config.strategy,
            model_config=model_config,
            engine_config=engine_config,
            optimizer_config=optimizer_config,
            checkpoint_config=CheckpointConfig(),
        )
        engine.initialize()
        loss_fn = partial(ppo_loss, config=ActorConfig(strategy="fsdp2", rollout_n=1, ppo_micro_batch_size_per_gpu=-1))

        with engine.eval_mode():
            infer_output = engine.infer_batch(self.batch(), loss_function=None)
        with engine.train_mode():
            train_output = engine.train_batch(self.batch(), loss_function=loss_fn)
        # after the update: the optimizer's step compared too; then the images, on the updated weights
        with engine.eval_mode():
            infer_output_after_update = engine.infer_batch(self.batch(), loss_function=None)
            image_infer_output = engine.infer_batch(self.batch(IMAGE_GRID_BY_SAMPLE), loss_function=None)

        if rank == 0:
            result = {
                "engine": type(engine).__name__,
                "log_probs": self.rows(infer_output),
                "updated_log_probs": self.rows(infer_output_after_update),
                "image_log_probs": self.rows(image_infer_output),
                "grad_norm": train_output["metrics"]["grad_norm"],
            }
            torch.save(result, self.out_path)
        dist.barrier()
        dist.destroy_process_group()

    def configs(self):
        """The engine's and its optimizer's configs, as the recipes give them (pear/configs/trainer_backend/)."""
        engine_config = PearVeOmniEngineConfig(
            ulysses_parallel_size=SP,
            mixed_precision=True,
            enable_full_shard=True,
            use_torch_compile=True,
            forward_prefetch=False,
            kernels=KERNELS,
            **FP32_PRECISION,
            # one micro-batch: both images in it, one per sequence-parallel rank
            use_dynamic_bsz=False,
            micro_batch_size_per_gpu=SAMPLE_N,
            infer_micro_batch_size_per_gpu=SAMPLE_N,
        )

        return engine_config, VeOmniOptimizerConfig(lr=LR, lr_scheduler_type="constant")

    @staticmethod
    def batch(image_grid_by_sample: dict | None = None):
        """The same batch on every rank and run: random tokens, the response the last half, mixed advantages; Qwen3.5's
        4-row positions (the text's and M-RoPE's, equal here); with image_grid_by_sample, an image's placeholders in those
        samples' prompts and its patches."""
        generator = torch.Generator().manual_seed(1)
        input_ids = torch.randint(*TEXT_TOKEN_IDS, (SAMPLE_N, SEQUENCE_TOKEN_N), generator=generator)
        multi_modal_inputs = np.empty(SAMPLE_N, dtype=object)
        vision_config = Qwen3_5VisionConfig(**VISION)
        patch_dim = vision_config.in_channels * vision_config.temporal_patch_size * vision_config.patch_size**2

        for sample, (frame_n, height, width) in (image_grid_by_sample or {}).items():
            patch_n = frame_n * height * width
            token_n = patch_n // vision_config.spatial_merge_size**2
            input_ids[sample, IMAGE_START : IMAGE_START + token_n] = IMAGE_TOKEN_ID
            pixel_values = torch.randn(patch_n, patch_dim, generator=generator)
            multi_modal_inputs[sample] = {
                "pixel_values": pixel_values,
                "image_grid_thw": torch.tensor([[frame_n, height, width]]),
            }

        response_n = SEQUENCE_TOKEN_N // 2
        responses = input_ids[:, -response_n:]
        advantages = torch.linspace(-1, 1, SAMPLE_N).unsqueeze(1).expand(-1, response_n).contiguous()
        data = DataProto.from_single_dict(
            {
                "input_ids": input_ids,
                "prompts": input_ids[:, :-response_n],
                "attention_mask": torch.ones_like(input_ids),
                "position_ids": torch.arange(SEQUENCE_TOKEN_N).expand(SAMPLE_N, 4, SEQUENCE_TOKEN_N).contiguous(),
                "responses": responses,
                "response_mask": torch.ones_like(responses),
                "old_log_probs": torch.zeros_like(responses, dtype=torch.float32),
                "advantages": advantages,
                **({"multi_modal_inputs": multi_modal_inputs} if image_grid_by_sample else {}),
            },
            meta_info={"temperature": 1.0},
        )
        batch = left_right_2_no_padding(data.to_tensordict())
        tu.assign_non_tensor(
            batch,
            global_batch_size=SAMPLE_N * WORLD_SIZE // SP,
            use_remove_padding=True,
            use_dynamic_bsz=False,
            micro_batch_size_per_gpu=SAMPLE_N,
            use_fused_kernels=True,
        )
        return batch

    @staticmethod
    def rows(output) -> list[torch.Tensor]:
        """The model output's log-probs, one row per sample."""
        return [row.float().cpu() for row in output["model_output"]["log_probs"].unbind()]


@pytest.mark.skipif(torch.cuda.device_count() < WORLD_SIZE, reason=f"needs {WORLD_SIZE} GPUs")
@pytest.mark.parametrize("attention_form", ATTENTION_FORMS)
def test_the_engine_trains_veomni_s_model_code_with_the_kernels(tmp_path, attention_form):
    model_path = TinyQwen3_5.save(str(tmp_path / "model"))
    out_path = str(tmp_path / "engine.pt")

    run = EngineRun(model_path, out_path, attention_form)
    mp.spawn(run.run, args=(str(tmp_path / "rendezvous"),), nprocs=WORLD_SIZE)
    result = torch.load(out_path, weights_only=False)

    assert result["engine"] == "PearVeOmniEngine"
    # the step changed the model
    assert result["grad_norm"] > 0
    assert not torch.equal(torch.cat(result["log_probs"]), torch.cat(result["updated_log_probs"]))
    # the images, each sequence-parallel rank encoding its own
    assert all(torch.isfinite(row).all() for row in result["image_log_probs"])
