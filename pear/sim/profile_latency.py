"""Optional same-host monotonic timestamps for the observation-to-pose profile."""
import json
import os
import time


def mark(event, **fields):
    path = os.environ.get("POSE_LATENCY_LOG")
    if path:
        record = {"event": event, "ns": time.monotonic_ns(), **fields}
        with open(path, "a", encoding="utf-8") as log:
            log.write(json.dumps(record, separators=(",", ":")) + "\n")
