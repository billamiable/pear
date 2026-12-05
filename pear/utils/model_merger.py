from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from omegaconf import OmegaConf


class PearModelMerger:
    """verl's model merger of a PEAR run's checkpoint: the merger of the run's actor engine, with the weights the run's
    replicas load in fp32 (rollout.fp32_modules in its config) written in fp32, the others in bf16."""

    FP32_MODULES_KEY = "actor_rollout_ref.rollout.fp32_modules"  # in a run's config
    STRATEGY_KEY = "actor_rollout_ref.actor.strategy"  # the run's actor engine
    MODEL_PATH_KEY = "actor_rollout_ref.model.path"  # the model the run started from
    # verl's merger of each actor engine's checkpoints, by the engine's strategy
    BACKEND_BY_STRATEGY = {"fsdp": "fsdp", "fsdp2": "fsdp", "veomni": "veomni"}

    def __init__(self, config_path: Path, verl_arguments: list[str], base_model: str | None = None) -> None:
        self.config_path = config_path  # what Hydra recorded at the run's launch
        self.verl_arguments = verl_arguments  # verl's command line, which names no backend and no fp32 module
        self.base_model = base_model  # the model the run started from, if not at its config's path any more

    @classmethod
    def from_command_line(cls) -> PearModelMerger:
        """The merger of the command line: --config and --base-model, then verl's own arguments
        (scripts/export_checkpoint.sh)."""
        parser = argparse.ArgumentParser(description=cls.__doc__)
        parser.add_argument("--config", type=Path, required=True, help="the config Hydra recorded at the run's launch")
        parser.add_argument("--base-model", help="the model the run started from, for its VeOmni checkpoint's merge")

        args, verl_arguments = parser.parse_known_args()

        return cls(args.config, verl_arguments, args.base_model)

    def run(self) -> None:
        config = OmegaConf.load(self.config_path)
        fp32_modules = OmegaConf.select(config, self.FP32_MODULES_KEY)
        # PEAR's trainer config always holds the key, [] for none: a file without it is not a run's config
        if fp32_modules is None:
            raise ValueError(f"{self.config_path} holds no {self.FP32_MODULES_KEY}: it is not the config of a PEAR run")

        strategy = OmegaConf.select(config, self.STRATEGY_KEY)
        if strategy not in self.BACKEND_BY_STRATEGY:
            raise ValueError(f"{self.config_path}: verl has no merger of an actor with {self.STRATEGY_KEY}={strategy}")
        backend = self.BACKEND_BY_STRATEGY[strategy]

        command = [sys.executable, "-m", "verl.model_merger", *self.verl_arguments, "--backend", backend]
        # VeOmni's merger stores each weight as the base model does, and carries over the weights the actor has not
        # (the MTP layers)
        if backend == "veomni":
            command += ["--base_model_path", self.base_model or OmegaConf.select(config, self.MODEL_PATH_KEY)]
        command += ["--fp32_modules", *fp32_modules]
        os.execv(sys.executable, command)


if __name__ == "__main__":
    PearModelMerger.from_command_line().run()
