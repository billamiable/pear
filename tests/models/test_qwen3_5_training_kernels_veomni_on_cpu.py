from types import SimpleNamespace

import pytest
import torch
import transformers.models.qwen3_5.modeling_qwen3_5 as hf_modeling
from transformers.integrations import flash_attention
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5Config, Qwen3_5TextConfig, Qwen3_5VisionConfig
from veomni.models.configuration_base import as_veomni_config
from veomni.models.transformers.qwen3_5 import modeling_qwen3_5 as veomni_modeling

from pear.models.qwen3_5.trainer.attention import FullAttention
from pear.models.qwen3_5.trainer.blackwell.gpu_backend import BlackwellTrainingGpuBackend
from pear.models.qwen3_5.trainer.gdn import GatedDeltaNet
from pear.models.qwen3_5.trainer.rms_norm import DecoderLayer
from pear.models.qwen3_5.trainer.veomni_model import VeOmniModel
from pear.models.qwen3_5.trainer.vision_attention import BatchedVisionAttention
from verl.models.transformers.qwen3_5 import qwen3_5_base_forward

# the classes the installs patch, in both model codes: the layers', VeOmniModel's, the vision attention's
PATCHED_CLASSES = ("Qwen3_5DecoderLayer", "Qwen3_5GatedDeltaNet", "Qwen3_5Attention")
VEOMNI_MODEL_CLASSES = ("Qwen3_5Model", "Qwen3_5TextModel", "Qwen3_5VisionModel")
VISION_ATTENTION = "Qwen3_5VisionAttention"
GRID_THW = [[1, 4, 4], [2, 4, 8]]  # two images, the second of two frames


class TinyConfigs:
    """Small configs of VeOmni's Qwen3.5 model code with ops the CPU runs."""

    # VeOmni binds a layer's ops when it builds it, and the GPU kernels' rows have no CPU entry
    CPU_OPS = {
        f"{op}_implementation": "eager"
        for op in (
            "cross_entropy_loss",
            "rms_norm",
            "gated_mlp",
            "rotary_pos_emb",
            "rotary_pos_emb_vision",
            "rms_norm_gated",
            "causal_conv1d",
            "chunk_gated_delta_rule",
        )
    }

    @staticmethod
    def text() -> Qwen3_5TextConfig:
        return Qwen3_5TextConfig(
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=1,
            linear_num_key_heads=1,
            linear_num_value_heads=1,
            vocab_size=16,
            layer_types=["linear_attention", "full_attention"],
        )

    @staticmethod
    def vision() -> Qwen3_5VisionConfig:
        return Qwen3_5VisionConfig(depth=1, hidden_size=32, num_heads=2, intermediate_size=64, out_hidden_size=64)

    @classmethod
    def opt_into_veomni(cls, config):
        """Opt the config and its sub-configs into VeOmni, as VeOmni's builder does, on SDPA and the CPU's ops."""
        for part in (config, *(getattr(config, key) for key in config.sub_configs)):
            part.ops_implementation = dict(cls.CPU_OPS)
            part._attn_implementation = "sdpa"

        return as_veomni_config(config)


@pytest.fixture
def restored_classes(monkeypatch):
    """The process-wide patches of the installs, undone after the test."""
    for modeling in (veomni_modeling, hf_modeling):
        for name in (*PATCHED_CLASSES, *VEOMNI_MODEL_CLASSES, VISION_ATTENTION):
            cls = getattr(modeling, name)
            monkeypatch.setattr(cls, "forward", cls.forward)
    monkeypatch.setattr(flash_attention, "_flash_attention_forward", flash_attention._flash_attention_forward)


def test_the_layers_kernels_patch_veomni_s_classes_on_its_model_and_leave_hf_s(restored_classes):
    hf_forward_by_name = {name: getattr(hf_modeling, name).forward for name in PATCHED_CLASSES}
    text_model = veomni_modeling.Qwen3_5TextModel(TinyConfigs.opt_into_veomni(TinyConfigs.text()))
    model = SimpleNamespace(model=SimpleNamespace(language_model=text_model))

    DecoderLayer.install(model, BlackwellTrainingGpuBackend)
    GatedDeltaNet.install(model, BlackwellTrainingGpuBackend)
    FullAttention.install(model, BlackwellTrainingGpuBackend)

    assert veomni_modeling.Qwen3_5DecoderLayer.forward is DecoderLayer.forward
    assert veomni_modeling.Qwen3_5GatedDeltaNet.forward is GatedDeltaNet.forward
    assert veomni_modeling.Qwen3_5Attention.forward is FullAttention.forward
    assert {name: getattr(hf_modeling, name).forward for name in PATCHED_CLASSES} == hf_forward_by_name
    linear_layer, full_layer = text_model.layers
    assert linear_layer.gpu_backend is full_layer.gpu_backend is BlackwellTrainingGpuBackend
    assert linear_layer.linear_attn.gpu_backend is full_layer.self_attn.gpu_backend is BlackwellTrainingGpuBackend


def test_the_whole_image_vision_forward_on_veomni_s_tower_computes_as_hf_s_model_code(restored_classes):
    torch.manual_seed(0)
    hf_config = TinyConfigs.vision()
    hf_config._attn_implementation = "sdpa"
    hf_tower = hf_modeling.Qwen3_5VisionModel._from_config(hf_config).eval()
    veomni_tower = veomni_modeling.Qwen3_5VisionModel(TinyConfigs.opt_into_veomni(TinyConfigs.vision())).eval()
    veomni_tower.load_state_dict(hf_tower.state_dict())
    # the kernels' attention in both towers: what is compared is the model code around it
    for tower in (hf_tower, veomni_tower):
        BatchedVisionAttention.install(type(tower.blocks[0].attn))
    grid_thw = torch.tensor(GRID_THW)
    patch_dim = hf_config.in_channels * hf_config.temporal_patch_size * hf_config.patch_size**2
    pixels = torch.randn(int(grid_thw.prod(-1).sum()), patch_dim)

    with torch.no_grad():
        expected = hf_tower(pixels, grid_thw=grid_thw)
        actual = VeOmniModel.vision_forward(veomni_tower, pixels, grid_thw)

    assert torch.equal(actual.last_hidden_state, expected.last_hidden_state)
    assert torch.equal(actual.pooler_output, expected.pooler_output)


def test_veomni_s_patched_model_takes_verl_s_inputs(restored_classes):
    torch.manual_seed(0)
    config = Qwen3_5Config(
        text_config=TinyConfigs.text().to_dict(),
        vision_config=TinyConfigs.vision().to_dict(),
        tie_word_embeddings=False,
    )
    model = veomni_modeling.Qwen3_5ForConditionalGeneration(TinyConfigs.opt_into_veomni(config)).eval()
    grid_thw = torch.tensor(GRID_THW)
    vision_config = model.config.vision_config
    patch_dim = vision_config.in_channels * vision_config.temporal_patch_size * vision_config.patch_size**2
    pixels = torch.randn(int(grid_thw.prod(-1).sum()), patch_dim)

    VeOmniModel.install(model)

    # verl's merge of the image features; without sequence parallelism the tower is the whole-image forward
    assert veomni_modeling.Qwen3_5Model.forward is qwen3_5_base_forward
    with torch.no_grad():
        tower_output = model.model.visual(pixels, grid_thw=grid_thw)
        expected = VeOmniModel.vision_forward(model.model.visual, pixels, grid_thw)
    assert torch.equal(tower_output.pooler_output, expected.pooler_output)
