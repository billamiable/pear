from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from omegaconf import DictConfig

from repository import REPO

SERVER_RECIPE_DIR = REPO / "examples/models/qwen3_8_27b_pear/deploy"  # the server's recipe and its gpu/ files


class ServerRecipeConfig:
    """The server's config as run_server.sh composes it: the recipe's directory searched for gpu/<GPU>.yaml, which
    overrides the family's deploy config."""

    @staticmethod
    def of(gpu: str) -> DictConfig:
        overrides = [
            f"hydra.searchpath=[pkg://pear.models,file://{SERVER_RECIPE_DIR}]",
            "+qwen3_5=deploy",
            f"+gpu={gpu}",
        ]
        GlobalHydra.instance().clear()
        with initialize_config_dir(config_dir=str(REPO / "pear" / "configs"), version_base=None):
            return compose(config_name="server", overrides=[*overrides, "model=/model"])
