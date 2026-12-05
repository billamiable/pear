import os
import subprocess
import sys
from pathlib import Path

import pytest
from omegaconf import OmegaConf

from pear.utils.model_merger import PearModelMerger
from repository import REPO
from verl.model_merger.base_model_merger import generate_config_from_args, parse_args

MODEL_PATH = "/raid/models/Qwen3.8-27B"  # the model a run started from, as its config records it


@pytest.fixture
def run_config(tmp_path):
    # the config Hydra records at a run's launch, with the run's actor engine, model and rollout
    def make(rollout: dict, strategy: str = "fsdp2") -> Path:
        config_path = tmp_path / "config.yaml"
        actor_rollout_ref = {"actor": {"strategy": strategy}, "model": {"path": MODEL_PATH}, "rollout": rollout}
        OmegaConf.save({"actor_rollout_ref": actor_rollout_ref}, config_path)

        return config_path

    return make


@pytest.fixture
def executed_commands(monkeypatch):
    # the commands the merger would turn its process into
    commands = []
    monkeypatch.setattr(os, "execv", lambda path, command: commands.append((path, command)))

    return commands


def test_verl_s_merger_runs_with_the_backend_and_the_fp32_modules_of_the_run_s_config(run_config, executed_commands):
    config_path = run_config({"name": "vllm", "fp32_modules": ["visual", "A_log"]})

    PearModelMerger(config_path, ["merge"]).run()

    verl_command = ["-m", "verl.model_merger", "merge", "--backend", "fsdp", "--fp32_modules", "visual", "A_log"]
    assert executed_commands == [(sys.executable, [sys.executable, *verl_command])]


@pytest.mark.parametrize("base_model", [None, "/raid/scratch/Qwen3.8-27B"])
def test_a_veomni_run_is_merged_by_verl_s_veomni_merger_against_its_base_model(
    base_model, run_config, executed_commands
):
    config_path = run_config({"fp32_modules": ["A_log"]}, strategy="veomni")

    PearModelMerger(config_path, ["merge"], base_model).run()

    verl_command = [
        *("-m", "verl.model_merger", "merge", "--backend", "veomni"),
        *("--base_model_path", base_model or MODEL_PATH),
        *("--fp32_modules", "A_log"),
    ]
    assert executed_commands == [(sys.executable, [sys.executable, *verl_command])]


@pytest.mark.parametrize(("strategy", "backend"), [("fsdp2", "fsdp"), ("veomni", "veomni")])
@pytest.mark.parametrize("fp32_modules", [["visual", "A_log"], []])
def test_verl_reads_the_run_s_backend_and_fp32_modules_from_the_command(
    strategy, backend, fp32_modules, run_config, executed_commands, monkeypatch, tmp_path
):
    actor_dir, model_dir = str(tmp_path / "actor"), str(tmp_path / "model")
    verl_arguments = ["merge", "--local_dir", actor_dir, "--target_dir", model_dir]
    PearModelMerger(run_config({"fp32_modules": fp32_modules}, strategy), verl_arguments).run()

    # verl's own reading of what follows `python -m` in the command, as its __main__ does it
    monkeypatch.setattr(sys, "argv", executed_commands[0][1][2:])
    merger_config = generate_config_from_args(parse_args())

    assert merger_config.fp32_modules == fp32_modules
    assert (merger_config.operation, merger_config.backend) == ("merge", backend)
    assert (merger_config.local_dir, merger_config.target_dir) == (actor_dir, model_dir)
    assert merger_config.base_model_path == (MODEL_PATH if backend == "veomni" else None)


def test_a_file_that_is_not_a_run_s_config_is_not_merged(run_config, executed_commands):
    config_path = run_config({"name": "vllm"})

    with pytest.raises(ValueError, match="holds no actor_rollout_ref.rollout.fp32_modules"):
        PearModelMerger(config_path, ["merge"]).run()

    assert executed_commands == []


def test_an_actor_engine_without_a_merger_is_not_merged(run_config, executed_commands):
    config_path = run_config({"fp32_modules": []}, strategy="megatron")

    with pytest.raises(ValueError, match="no merger of an actor with actor_rollout_ref.actor.strategy=megatron"):
        PearModelMerger(config_path, ["merge"]).run()

    assert executed_commands == []


def test_every_run_s_config_names_its_fp32_modules():
    # the trainer's config, which every recipe composes: a model family's config replaces the list
    trainer_config = OmegaConf.load(REPO / "pear/configs/base.yaml")

    assert OmegaConf.select(trainer_config, PearModelMerger.FP32_MODULES_KEY) is not None


def test_the_command_line_s_config_and_base_model_are_pear_s_and_the_rest_verl_s(monkeypatch):
    verl_arguments = ["merge", "--local_dir", "actor", "--target_dir", "model"]
    pear_arguments = ["--config", "run/config.yaml", "--base-model", "raid/model"]
    monkeypatch.setattr(sys, "argv", ["pear.utils.model_merger", *pear_arguments, *verl_arguments])

    merger = PearModelMerger.from_command_line()

    assert (merger.config_path, merger.base_model) == (Path("run/config.yaml"), "raid/model")
    assert merger.verl_arguments == verl_arguments


def test_the_merger_runs_as_the_module_the_export_script_names():
    process = subprocess.run(
        [sys.executable, "-m", "pear.utils.model_merger", "--help"], capture_output=True, text=True
    )

    assert process.returncode == 0
    assert "--config" in process.stdout
