import torch
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5VisionConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionAttention

from pear.models.qwen3_5.trainer.blackwell import vision_attention as blackwell_vision_attention
from pear.models.qwen3_5.trainer.blackwell.vision_attention import BlackwellVisionAttention
from pear.models.qwen3_5.trainer.vision_attention import BatchedVisionAttention

HIDDEN, HEADS = 64, 4
SIZES = [16, 16, 8, 16, 16, 4]  # patches per image: four runs of equal sizes
RUNS = [(16, 2), (8, 1), (16, 2), (4, 1)]  # SIZES' runs of equal sizes, in order


class VisionInputs:
    """A small vision attention module with its packed images and rotary embeddings."""

    def __init__(self) -> None:
        torch.manual_seed(0)
        config = Qwen3_5VisionConfig(hidden_size=HIDDEN, num_heads=HEADS)
        config._attn_implementation = "sdpa"
        self.attention = Qwen3_5VisionAttention(config).eval()
        token_n = sum(SIZES)
        self.hidden = torch.randn(token_n, HIDDEN)
        self.cu_seqlens = torch.tensor([0, *torch.tensor(SIZES).cumsum(0).tolist()], dtype=torch.int32)
        angles = torch.randn(token_n, HIDDEN // HEADS // 2)
        self.position_embeddings = (angles.cos().repeat(1, 2), angles.sin().repeat(1, 2))

    def forward(self) -> torch.Tensor:
        return self.attention(self.hidden, self.cu_seqlens, position_embeddings=self.position_embeddings)


def test_batched_vision_attention_matches_the_per_image_loop(monkeypatch):
    inputs = VisionInputs()
    expected = inputs.forward()  # transformers: one call per image

    monkeypatch.setattr(Qwen3_5VisionAttention, "forward", Qwen3_5VisionAttention.forward)
    BatchedVisionAttention.install(Qwen3_5VisionAttention)

    torch.testing.assert_close(inputs.forward(), expected)
    assert BatchedVisionAttention.runs(SIZES) == RUNS


def test_a_subclass_s_attend_computes_every_run_of_images(monkeypatch):
    inputs = VisionInputs()
    expected = inputs.forward()
    calls = []

    class RecordingVisionAttention(BatchedVisionAttention):
        @staticmethod
        def attend(attention, query, key, value, size, count):
            calls.append((size, count))
            return BatchedVisionAttention.attend(attention, query, key, value, size, count)

    monkeypatch.setattr(Qwen3_5VisionAttention, "forward", Qwen3_5VisionAttention.forward)
    RecordingVisionAttention.install(Qwen3_5VisionAttention)

    torch.testing.assert_close(inputs.forward(), expected)
    assert calls == RUNS


def test_blackwell_s_vision_attention_runs_on_fp32_vision_attention(monkeypatch):
    inputs = VisionInputs()
    expected = inputs.forward()
    sizes = []

    def fp32_attention(query, key, value, size, scale):
        sizes.append(size)
        return BatchedVisionAttention.attend(inputs.attention, query, key, value, size, query.shape[0] // size)

    monkeypatch.setattr(Qwen3_5VisionAttention, "forward", Qwen3_5VisionAttention.forward)
    monkeypatch.setattr(blackwell_vision_attention.Fp32VisionAttention, "apply", fp32_attention)
    monkeypatch.setenv("CUBLAS_EMULATE_SINGLE_PRECISION", "1")  # install sets it for cuBLAS; restored after the test
    monkeypatch.setattr(BlackwellVisionAttention, "copies", [])
    BlackwellVisionAttention.install(Qwen3_5VisionAttention)

    torch.testing.assert_close(inputs.forward(), expected)
    assert sizes == [size for size, _ in RUNS]
