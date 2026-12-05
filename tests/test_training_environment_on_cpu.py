import importlib
import importlib.util
import operator
from importlib.metadata import entry_points

import pytest
from flashinfer.jit.env import FLASHINFER_AOT_PROVIDERS
from vllm.config import KVTransferConfig
from vllm.engine.arg_utils import EngineArgs

from pear.rollout.lmcache import LMCacheSidecar

# what a run imports of the stack scripts/install.sh verl installed, and PEAR's modules that import the most of it
STACK_MODULES = ("numpy", "torch", "triton", "vllm", "ray", "transformers", "verl")
PEAR_MODULES = ("pear.agent_loop.agent_loop", "pear.envs.tool", "pear.envs.libero.env", "pear.rollout.server")
# vLLM's compiled operators, under the name of its build: the stable-ABI wheels ship the second
VLLM_OPS_MODULES = ("vllm._C", "vllm._C_stable_libtorch")
# the entry points vLLM loads in each of its processes: PEAR's (pyproject.toml), installed with the package
VLLM_PLUGIN_GROUP = "vllm.general_plugins"
# what each patch of 3rdparty/LMCache adds to a module of the wheel scripts/install.sh verl builds
LMCACHE_PATCH_ATTRIBUTES = (
    ("lmcache.integration.vllm.lmcache_mp_connector", "_PinnedStoreOperation"),
    ("lmcache.v1.distributed.l1_manager.base", "BaseL1Manager.demote_keys"),
    ("lmcache.integration.vllm.kv_cache_group_edits", "_SubpagedAttentionViewEdit._apply_fused"),
)
# a protobuf module the build of LMCache's wheel generates, which its gRPC transport (the sidecars') is built on
LMCACHE_GRPC_MODULE = "lmcache.v1.transport.grpc._proto_gen.common_pb2"
# LMCache's module that names the fd channel socket of a server's port
LMCACHE_FD_CHANNEL_MODULE = "lmcache.v1.platform.fd_channel"
# FlashInfer's prebuilt JIT modules, which scripts/install.sh verl installs on a GB300 (aarch64) only
NO_JIT_CACHE_REASON = "FlashInfer's prebuilt JIT modules are installed on a GB300 only, without NO_GPU=1"
# LMCache is compiled for a GPU, so an environment installed with NO_GPU=1 has none
NO_LMCACHE_REASON = "LMCache is compiled for a GPU, which an install with NO_GPU=1 leaves out"


@pytest.mark.parametrize("module", STACK_MODULES + PEAR_MODULES)
def test_the_environment_imports_the_stack_and_pear(module):
    importlib.import_module(module)


def test_vllm_ships_its_compiled_operators():
    assert any(importlib.util.find_spec(module) for module in VLLM_OPS_MODULES)


def test_vllm_takes_the_kv_cache_sizing_the_model_family_s_config_sets():
    assert hasattr(EngineArgs, "enable_extensible_kv_cache")


def test_every_vllm_plugin_of_the_environment_loads_and_pear_s_is_among_them():
    plugins = entry_points(group=VLLM_PLUGIN_GROUP)

    for plugin in plugins:
        plugin.load()

    assert any(plugin.value.startswith("pear.") for plugin in plugins)


def test_flashinfer_takes_its_prebuilt_jit_modules_rather_than_ignoring_them():
    # FlashInfer ignores, and compiles at first use instead, the modules of a package whose version is not its own
    pytest.importorskip("flashinfer_jit_cache", reason=NO_JIT_CACHE_REASON)

    assert FLASHINFER_AOT_PROVIDERS


@pytest.mark.parametrize(("module", "attribute"), LMCACHE_PATCH_ATTRIBUTES)
def test_the_environment_s_lmcache_is_the_wheel_of_every_patch(module, attribute):
    pytest.importorskip("lmcache", reason=NO_LMCACHE_REASON)

    operator.attrgetter(attribute)(importlib.import_module(module))


def test_the_environment_s_lmcache_connector_keeps_vllm_s_lookahead_block_hashes():
    # vLLM hashes a block with the token after it only for a connector that supports it; without, an MTP drafter's
    # prefix-cache hit drops its last block
    pytest.importorskip("lmcache", reason=NO_LMCACHE_REASON)
    connector_cls = importlib.import_module(LMCacheSidecar.CONNECTOR_MODULE).LMCacheMPConnector
    transfer_config = KVTransferConfig(
        kv_connector="LMCacheMPConnector", kv_connector_module_path=LMCacheSidecar.CONNECTOR_MODULE, kv_role="kv_both"
    )

    assert connector_cls.supports_lookahead_block_hashes(transfer_config)


def test_the_environment_s_lmcache_has_its_grpc_transport():
    pytest.importorskip("lmcache", reason=NO_LMCACHE_REASON)

    importlib.import_module(LMCACHE_GRPC_MODULE)


def test_the_sidecar_checks_the_fd_channel_socket_the_environment_s_lmcache_binds():
    pytest.importorskip("lmcache", reason=NO_LMCACHE_REASON)
    fd_channel = importlib.import_module(LMCACHE_FD_CHANNEL_MODULE)
    port = LMCacheSidecar.BASE_PORT

    assert LMCacheSidecar.FD_CHANNEL_SOCKET.format(port=port) == fd_channel.fd_channel_path(port)
