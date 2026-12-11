"""Serve one PEAR benchmark episode over stdin/stdout, optionally through SSH."""

import argparse
import base64
import io
import json
import os
import sys
import time
import traceback
from contextlib import ExitStack
from pathlib import Path

from pear.agent_loop.episode import Episode
from pear.sim.profile_latency import mark
from pear.agent_loop.protocol import JsonBlockProtocol

REMINDER = "The current camera frames follow. End your response with one json block containing the next action."


def image_bytes(image):
    output = io.BytesIO()
    image.save(output, format="PNG")
    return base64.b64encode(output.getvalue()).decode("ascii")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("family", choices=("libero", "robodojo"))
    p.add_argument("--log", type=Path, required=True)
    p.add_argument("--robodojo-root", default="/workspace/RoboDojo")
    p.add_argument("--kit-exts", default="/kit-exts")
    args = p.parse_args()
    startup = time.monotonic()
    args.log.parent.mkdir(parents=True, exist_ok=True)
    # KitRuntime needs a regular log file. Keep a separate fd for JSON.
    protocol = os.fdopen(os.dup(sys.stdout.fileno()), "w", buffering=1)
    with args.log.open("a") as log, ExitStack() as stack:
        os.dup2(log.fileno(), 1)
        os.dup2(log.fileno(), 2)
        if args.family == "libero":
            from pear.envs.libero.env import LiberoEnv as Env
            from pear.sim.schemas import ServerContext

            [process], _ = Env.setup_env(ServerContext({}, args.log.parent, [], print))
            process.start()
            stack.callback(process.close)
            if not process.wait_ready(120):
                raise RuntimeError("LIBERO subprocess did not become ready")
        else:
            from pear.envs.robodojo.env import RoboDojoEnv as Env

            kit = f" --portable --portable-root {args.log.parent / 'kit'} --ext-folder {args.kit_exts}"
            kit += " --/app/extensions/registryEnabled=false --/renderer/multiGpu/enabled=false"
            kit += " --/renderer/activeGpu=0 --/physics/cudaDevice=0 --/rtx/post/dlss/enabled=false"
            kit += " --enable isaacsim.replicator.behavior --enable isaacsim.sensors.camera"
            stack.enter_context(Env.process_context([
                "--repo-root", args.robodojo_root, "--headless", "--device", "cpu", "--enable_cameras", "--kit_args", kit,
            ]))
        print(json.dumps({"ready": True, "startup_s": time.monotonic() - startup}), file=protocol)
        env = episode = None
        for line in sys.stdin:
            try:
                request = json.loads(line)
                start = time.monotonic()
                initial = request["op"] == "open"
                if initial:
                    if episode is not None:
                        raise ValueError("only one episode per worker")
                    episode = Episode(request["env"])
                action = None if initial else request["action"]
                if action is not None:
                    JsonBlockProtocol.check_action(action, Env.SCHEMA)
                if args.family == "libero":
                    import pickle

                    obs = pickle.loads(process.call({
                        "env_args": episode.env_args, "history": episode.actions, "action": action,
                    }, Env.ROLLOUT_TIMEOUT_S))
                    if "error" in obs:
                        raise RuntimeError(obs["error"])
                elif initial:
                    env = Env(**episode.env_args)
                    stack.callback(env.close)
                    obs = env.open()
                else:
                    obs = env.step(action)
                if not initial:
                    mark("sim_returned", outcome=obs["outcome"], steps=obs["executed"])
                service_s = time.monotonic() - start
                if not initial:
                    episode.update(obs)
                images = obs.pop("images")
                result = {
                    "observation": obs, "episode": episode.record(), "service_s": service_s,
                    "cameras": Env.CAMERAS, "schema": Env.SCHEMA, "images": [image_bytes(im) for im in images] if images else [],
                }
                if initial:
                    template = Path(__file__).resolve().parents[2] / "pear/envs/system_prompt.md"
                    result["system"] = JsonBlockProtocol.system_prompt(
                        template.read_text(), Env.environment_prompt(obs), obs["instruction"],
                    )
                result["encoding_s"] = time.monotonic() - start - service_s
                print(json.dumps(result), file=protocol)
            except Exception as exc:
                traceback.print_exc()
                print(json.dumps({"error": str(exc)}), file=protocol)
                return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
