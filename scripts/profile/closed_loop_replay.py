"""Replay the same PEAR tool actions under two simulator placements."""

import argparse
import base64
import hashlib
import json
import subprocess
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trajectory", type=Path, required=True)
    parser.add_argument("--max-actions", type=int)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("a simulator command after -- is required")
    events = [json.loads(line) for line in (args.trajectory / "events.jsonl").read_text().splitlines()]
    env = next(event["env"] for event in events if event["phase"] == "load")
    actions = [event["action"] for event in events if "action" in event][:args.max_actions]
    if not actions:
        raise RuntimeError("trajectory contains no executed actions")
    process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
    try:
        assert json.loads(process.stdout.readline())["ready"]
        requests = [{"op": "open", "env": env}, *({"op": "step", "action": action} for action in actions)]
        for index, request in enumerate(requests):
            start = time.monotonic()
            process.stdin.write(json.dumps(request) + "\n")
            process.stdin.flush()
            line = process.stdout.readline()
            elapsed = time.monotonic() - start
            response = json.loads(line)
            if "error" in response:
                raise RuntimeError(response["error"])
            obs = response["observation"]
            print(json.dumps({
                "index": index, "phase": request["op"], "round_trip_s": elapsed,
                "response_bytes": len(line.encode()), "service_s": response["service_s"],
                "encoding_s": response["encoding_s"], "native_actions": obs["actions"],
                "state": obs["state"], "done": obs["done"], "success": response["episode"]["success"],
                "encoded_frame_sha256": [hashlib.sha256(base64.b64decode(frame)).hexdigest() for frame in response["images"]],
            }), flush=True)
    finally:
        process.stdin.close()
        try:
            process.wait(timeout=20)
        except subprocess.TimeoutExpired:
            process.terminate()
            process.wait(timeout=15)


if __name__ == "__main__":
    main()
