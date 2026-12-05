from veomni.models.transformers.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionAttention

from pear.models.kernels import TrainingKernels
from pear.models.qwen3_5.trainer.attention import FullAttention
from pear.models.qwen3_5.trainer.blackwell.gpu_backend import BlackwellTrainingGpuBackend
from pear.models.qwen3_5.trainer.forward_with_torch_backend import ForwardWithTorchBackend
from pear.models.qwen3_5.trainer.gdn import GatedDeltaNet
from pear.models.qwen3_5.trainer.gpu_backend import TrainingGpuBackend
from pear.models.qwen3_5.trainer.head import Fp32Head, FusedHead
from pear.models.qwen3_5.trainer.hopper.gpu_backend import HopperTrainingGpuBackend
from pear.models.qwen3_5.trainer.mlp import Fp32SwiGLUMLP
from pear.models.qwen3_5.trainer.operands import Fp16Operands, RecomputeFlag
from pear.models.qwen3_5.trainer.residual_stream import Fp32ResidualStream
from pear.models.qwen3_5.trainer.rms_norm import DecoderLayer, PreciseRMSNorm
from pear.models.qwen3_5.trainer.veomni_model import VeOmniModel
from pear.models.qwen3_5.trainer.vision_attention import BatchedVisionAttention
from pear.models.qwen3_5.trainer.vision_tower import VisionTower
from verl.utils.device import get_device_capability


class Qwen3_5TrainingKernels(TrainingKernels):
    """The training kernels of a Qwen3.5 actor (actor.veomni.kernels): on any GPU PEAR's patches of VeOmni's model
    code, a batched vision attention, the residual stream and the head's logits in fp32 and precise norms, and with a
    GPU generation's backend the fused training step."""

    MODEL_TYPE = "qwen3_5"  # the dense architecture, whose paths the kernels and their GPU backend replace
    FUSED_KERNELS_BACKEND = "torch"  # the backend of verl's fused kernels whose forward the family replaces
    # the GPU generations' backends, in priority order
    GPU_BACKENDS = (BlackwellTrainingGpuBackend, HopperTrainingGpuBackend)
    VISION_TOWER = "model.visual"  # the module the engine config's fp32 modules must name

    @classmethod
    def check_config(cls, engine_config) -> None:
        """Raise unless the actor has an fp32 residual stream and the vision tower in fp32 on TF32."""
        if not (
            engine_config.fp32_residual
            and cls.VISION_TOWER in engine_config.fp32_modules
            and engine_config.fp32_modules_tf32
        ):
            raise ValueError(
                "the GPU backend of Qwen3_5TrainingKernels requires an fp32 residual stream and the vision tower in "
                "fp32 on TF32"
            )

    @classmethod
    def install(cls, module, fp32_residual: bool, use_fused_kernels: bool, fused_kernels_backend: str | None) -> None:
        if module.config.model_type != cls.MODEL_TYPE:
            raise NotImplementedError(f"{cls.__name__} are for the dense Qwen3.5, not {module.config.model_type}")

        # a fixed order: the GPU backend wraps the vision tower's forward (VeOmniModel's) and the head's and the norms',
        # and replaces the vision attention's
        VeOmniModel.install(module)
        BatchedVisionAttention.install(Qwen3_5VisionAttention)
        if fp32_residual:
            Fp32ResidualStream.install(module)
        if use_fused_kernels:
            Fp32Head.install(module.lm_head)
        PreciseRMSNorm.install(module.model.language_model)
        if use_fused_kernels and fused_kernels_backend == cls.FUSED_KERNELS_BACKEND:
            ForwardWithTorchBackend.install(type(module))

    @classmethod
    def check_model(cls, use_remove_padding: bool, use_fused_kernels: bool, fused_kernels_backend: str | None) -> None:
        """Raise unless the model's settings run the paths the GPU backend replaces: packed, the torch fused head."""
        if not (use_remove_padding and use_fused_kernels and fused_kernels_backend == cls.FUSED_KERNELS_BACKEND):
            raise ValueError(
                "the GPU backend of Qwen3_5TrainingKernels requires use_remove_padding and the torch backend of "
                "use_fused_kernels"
            )

    @classmethod
    def install_gpu_backend(cls, module) -> None:
        """Patch the module's classes and layers with the backend of the process's GPU, before FSDP wraps the
        module."""
        gpu_backend = cls.select_gpu_backend(get_device_capability())
        gpu_backend.install()

        DecoderLayer.install(module, gpu_backend)
        GatedDeltaNet.install(module, gpu_backend)
        FullAttention.install(module, gpu_backend)
        Fp32SwiGLUMLP.install(module)
        FusedHead.install(module)
        VisionTower.install(module)

    @classmethod
    def install_checkpointing(cls, module) -> None:
        RecomputeFlag.install(module)

    @classmethod
    def run_checked(cls, run, before_rerun):
        return Fp16Operands.run_checked(run, before_rerun)

    @classmethod
    def select_gpu_backend(cls, capability: tuple[int, int]) -> type[TrainingGpuBackend]:
        """The first GPU backend that supports the GPU's compute capability."""
        for gpu_backend in cls.GPU_BACKENDS:
            if gpu_backend.supports_compute_capability(capability):
                return gpu_backend

        names = ", ".join(gpu_backend.__name__ for gpu_backend in cls.GPU_BACKENDS)
        raise NotImplementedError(
            f"no GPU backend of Qwen3_5TrainingKernels ({names}) supports compute capability {capability}"
        )
