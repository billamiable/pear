from dataclasses import dataclass, field

from omegaconf import DictConfig, OmegaConf

from pear.trainer.engine import PearVeOmniEngine
from verl.workers.config import VeOmniEngineConfig


@dataclass
class PearVeOmniEngineConfig(VeOmniEngineConfig):
    """verl's VeOmni engine config with the keys of PEAR's engine: a model family's training kernels and their GPU
    backend, what computes in fp32 and where the optimizer states live."""

    # a model family's training kernels, by class path (pear/models/kernels.py), which adapt VeOmni's own model code to
    # the FSDP engine's inputs and patch it with the backend of the machine's GPU generation; None: verl's engine on
    # VeOmni's own model code and inputs
    kernels: str | None = None
    # the layers take the residual stream in fp32, uncast: the kernels' own stream
    fp32_residual: bool = False
    # submodules, by name, that gather their parameters and compute in fp32
    fp32_modules: list[str] = field(default_factory=list)
    # those modules' matmuls on TF32 tensor cores, not in IEEE fp32
    fp32_modules_tf32: bool = False
    # the optimizer states on the host but for the update, which brings them onto the device
    optimizer_offload_step: bool = False

    def __post_init__(self) -> None:
        super().__post_init__()

        # the residual stream is the kernels' own
        if self.fp32_residual and not self.kernels:
            raise ValueError("actor.veomni.fp32_residual requires actor.veomni.kernels, whose stream it is.")
        if self.optimizer_offload_step and not (self.optimizer_offload and not self.forward_only):
            raise ValueError("actor.veomni.optimizer_offload_step requires training with optimizer_offload")
        # importing this class registered PEAR's engine; another device or vendor key may still win the lookup
        if self.kernels or self.fp32_modules:
            PearVeOmniEngine.require_registered(self.strategy)


class RunConfig:
    """A run's composed config as an entry point hands it to verl's launch."""

    def __init__(self, config: DictConfig) -> None:
        self.config = config

    def prepare(self) -> None:
        """Sets what follows from the run's sizes and resolves the workers' environment."""
        self._set_sizes()

        # verl merges the workers' environment into its own outside this config, where a value that interpolates one of
        # the run's keys would stay its text
        OmegaConf.resolve(self.config.ray_kwargs)

    def _set_sizes(self) -> None:
        """Sets verl's keys that follow from run_sizes: a replica's decoding slots, the agent loop's processes and the
        sessions kept generating across all replicas."""
        sizes = self.config.run_sizes
        if sizes.sessions_per_replica is None:  # the run gave none: verl's keys stand as it composed them
            return

        rollout = self.config.actor_rollout_ref.rollout
        replica_n = rollout.nnodes * rollout.n_gpus_per_node // rollout.tensor_model_parallel_size

        rollout.max_num_seqs = sizes.seqs_per_session * sizes.sessions_per_replica
        rollout.agent.num_workers = replica_n * rollout.max_num_seqs // sizes.seqs_per_agent_worker
        self.config.trainer.v1.sampler.max_inflight_sessions = replica_n * sizes.sessions_per_replica
