from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from omegaconf import OmegaConf

from pear.models.kernels import RolloutKernels, TrainingKernels
from repository import REPO
from verl.utils.import_utils import load_class_from_fqn

KERNELS = "pear.models.qwen3_5.trainer.training_kernels.Qwen3_5TrainingKernels"
# as the recipes compose pear/models/qwen3_5/config.yaml
FAMILY_CONFIG = ["+qwen3_5=config"]
# what the family's config sets on top of pear/configs/base.yaml, as overrides
OVERRIDES = [
    "data.image_patch_size=16",
    "data.pixel_dtype=bf16",
    "actor_rollout_ref.model.use_fused_kernels=True",
    "+actor_rollout_ref.model.liger_kwargs.rms_norm=false",
    "actor_rollout_ref.rollout.dtype=bfloat16",
    "actor_rollout_ref.rollout.fp32_modules=[visual,A_log]",
    "actor_rollout_ref.rollout.kernels=pear.models.qwen3_5.rollout.rollout_kernels.Qwen3_5RolloutKernels",
    "actor_rollout_ref.rollout.multi_turn.format=qwen3_8",
    "+actor_rollout_ref.rollout.engine_kwargs.vllm.enable_extensible_kv_cache=false",
    "+actor_rollout_ref.rollout.engine_kwargs.vllm.mm_encoder_attn_backend=TORCH_SDPA",
    "+actor_rollout_ref.rollout.engine_kwargs.vllm.mm_device_do_normalize=false",
    "+actor_rollout_ref.rollout.engine_kwargs.vllm.hf_overrides={head_dtype: float32}",
]
# and what it sets on the VeOmni engine: the training kernels and the fp32 parts
ENGINE_OVERRIDES = [
    "actor_rollout_ref.actor.veomni.fp32_modules=[model.visual]",
    "actor_rollout_ref.actor.veomni.fp32_modules_tf32=true",
    "actor_rollout_ref.actor.veomni.fp32_residual=true",
    f"actor_rollout_ref.actor.veomni.kernels={KERNELS}",
]


class TrainerConfig:
    """The training's config composed with overrides, as its entry point composes it."""

    @staticmethod
    def of(overrides: list[str]) -> dict:
        GlobalHydra.instance().clear()
        with initialize_config_dir(config_dir=str(REPO / "pear" / "configs"), version_base=None):
            config = compose(config_name="training", overrides=overrides)

        return OmegaConf.to_container(config, resolve=False)


def test_the_training_s_actor_trains_on_the_veomni_engine():
    actor = TrainerConfig.of([])["actor_rollout_ref"]["actor"]

    assert actor["strategy"] == "veomni"
    assert actor["veomni"]["_target_"] == "pear.trainer.config.PearVeOmniEngineConfig"


def test_the_family_config_is_the_trainer_config_with_the_family_s_overrides():
    assert TrainerConfig.of(FAMILY_CONFIG) == TrainerConfig.of(ENGINE_OVERRIDES + OVERRIDES)


def test_two_overrides_turn_the_training_kernels_off_and_keep_the_fp32_vision_tower():
    config = TrainerConfig.of(
        [
            *FAMILY_CONFIG,
            "actor_rollout_ref.actor.veomni.kernels=null",
            "actor_rollout_ref.actor.veomni.fp32_residual=false",
        ]
    )

    engine_config = config["actor_rollout_ref"]["actor"]["veomni"]
    assert (engine_config["kernels"], engine_config["fp32_residual"]) == (None, False)
    assert engine_config["fp32_modules"] == ["model.visual"]
    assert (
        config["actor_rollout_ref"]["rollout"]["kernels"]
        == "pear.models.qwen3_5.rollout.rollout_kernels.Qwen3_5RolloutKernels"
    )


def test_the_family_config_names_the_familys_classes():
    config = TrainerConfig.of(FAMILY_CONFIG)
    engine_config = config["actor_rollout_ref"]["actor"]["veomni"]
    rollout_config = config["actor_rollout_ref"]["rollout"]

    assert issubclass(load_class_from_fqn(engine_config["kernels"], "kernels"), TrainingKernels)
    assert issubclass(load_class_from_fqn(rollout_config["kernels"], "rollout.kernels"), RolloutKernels)
