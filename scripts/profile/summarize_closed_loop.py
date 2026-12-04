"""Summarize closed-loop JSONL logs without including prompt text or images."""

import argparse
import json
import math
import statistics
from datetime import datetime
from pathlib import Path


def distribution(numbers):
    numbers = sorted(numbers)
    if not numbers:
        return None
    return {"n": len(numbers), "p50": statistics.median(numbers),
            "p95": numbers[math.ceil(.95 * len(numbers))-1], "max": numbers[-1]}


def read(path):
    if not path.is_file():
        return []
    contents = path.read_text()
    # A live worker may be appending its final line while the summary is read.
    return [json.loads(line) for line in contents.split("\n")[:-1]]


def matrix(root, prefix, workers):
    rows = [read(root / (f"{prefix}-{index}" if workers > 1 else prefix) / "events.jsonl")
            for index in range(workers)]
    load = [e for eps in rows for e in eps if e["phase"] == "load"]
    turns = [e for eps in rows for e in eps if e["phase"] == "turn"]
    end = [e for eps in rows for e in eps if e["phase"] == "episode_end"]
    open_events = [e for eps in rows for e in eps if e["phase"] == "open"]
    warmup = [e for eps in rows for e in eps if e["phase"] == "warmup"]
    ok = [e for e in end if e["reason"] not in {"error", "turn_limit"}]
    groups = []
    for events in rows:
        calls = [e for e in events if "action" in e]
        setup = next((e for e in events if e["phase"] == "load"), {})
        ends = [e for e in events if e["phase"] == "episode_end"]
        groups.append({
            "seed": setup.get("seed"), "engine": setup.get("engine"),
            "seconds": ends[0]["seconds"] if ends else None,
            "turns": len(calls), "native_steps": sum(e["executed"] for e in calls), "generated": sum(e["output_tokens"] for e in events if e["phase"] == "turn"),
            "final_tokens": max((e["prompt_tokens"]+e["output_tokens"] for e in events if e["phase"] == "turn"), default=0),
            "end_reason": ends[0]["reason"] if ends else None, "reward": ends[0]["reward"] if ends else None,
        })
    summary = {"requested": workers, "loaded": len(load), "finished": len(ok),
               "terminal_records": len(end), "successes": sum(e["success"] for e in ok), "episodes": groups,
               "load_s": distribution([e["seconds"] for e in load]),
               "sim_open_s": distribution([e["round_trip_s"] for e in open_events]),
               "warmup_s": distribution([e["seconds"] for e in warmup])}
    for key in ("prompt_tokens", "output_tokens", "thinking_tokens", "ttft_s", "action_ready_s", "service_s",
                "round_trip_s", "encoding_s", "peak_reserved_gib", "peak_device_used_gib", "response_bytes"):
        summary[key] = distribution([e[key] for e in turns if e.get(key) is not None])
    summary["round_trip_minus_service_s"] = distribution(
        [e["round_trip_s"]-e["service_s"] for e in turns if "service_s" in e])
    start = root / f"{prefix}.matrix-start"
    finished = root / f"{prefix}.matrix-end"
    if start.is_file() and finished.is_file():
        duration = (datetime.fromisoformat(finished.read_text().strip()) -
                    datetime.fromisoformat(start.read_text().strip())).total_seconds()
        summary["matrix_wall_s"] = duration
        if duration > 0:
            summary["completed_episodes_per_hour"] = len(ok) / duration * 3600
    inference_s = sum(e["action_ready_s"]+e["prepare_s"] for e in turns)
    wait_s = sum(e.get("round_trip_s", 0) for e in turns)
    if inference_s:
        summary["observation_wait_fraction"] = wait_s / (inference_s+wait_s)
    return summary



def compare_libero(root):
    settings = (
        "seed", "env", "model_revision", "engine", "engine_version", "context_limit",
        "warmup_decode_tokens", "temperature", "top_p", "top_k", "reasoning_effort",
    )

    def case(prefix, index):
        log = read(root / f"{prefix}-{index}" / "events.jsonl")
        load = next((row for row in log if row["phase"] == "load"), None)
        end = next((row for row in log if row["phase"] == "episode_end"), None)
        turns = [row for row in log if row["phase"] == "turn"]
        return load, end, turns

    pairs = []
    for index in range(8):
        local, remote = (case(prefix, index) for prefix in ("local8", "remote8"))
        if not all(e[0] is not None for e in (local, remote)):
            continue
        same_settings = all(local[0].get(field) == remote[0].get(field) for field in settings)
        entry = {"index": index, "same_settings": same_settings, "seed": local[0]["seed"]}
        if all(e[1] is not None for e in (local, remote)):
            entry.update(
                rewards=[e[1]["reward"] for e in (local, remote)],
                turns=[len(e[2]) for e in (local, remote)],
                generated=[sum(row["output_tokens"] for row in e[2]) for e in (local, remote)],
                seconds=[e[1]["seconds"] for e in (local, remote)],
                end_reasons=[e[1]["reason"] for e in (local, remote)],
            )
        pairs.append(entry)
    return pairs or None

def replay(root):
    prefix = "replay-vllm" if (root / "replay-vllm.done").is_file() else "replay"
    local = read(root / f"{prefix}-libero-local.jsonl")
    remote = read(root / f"{prefix}-libero-remote.jsonl")
    steps = [[event for event in log if event["phase"] == "step"] for log in (local, remote)]
    if not all(steps):
        return None
    pairs = list(zip(*steps))
    same_length = len(steps[0]) == len(steps[1])
    fields = ("round_trip_s", "service_s", "encoding_s", "response_bytes")
    has_frame_digests = all("encoded_frame_sha256" in row for side in steps for row in side)
    return {
        "source": prefix,
        "steps": {"local": len(steps[0]), "remote": len(steps[1])},
        "matching_native_actions": same_length and all(a["native_actions"] == b["native_actions"] for a, b in pairs),
        "matching_states_and_terminal_flags": same_length and all(
            all(a[key] == b[key] for key in ("state", "done", "success")) for a, b in pairs
        ),
        "matching_encoded_frames": (same_length and all(a["encoded_frame_sha256"] == b["encoded_frame_sha256"]
                                                         for a, b in pairs)) if has_frame_digests else None,
        **{side: {field: distribution([event[field] for event in rows]) for field in fields}
           for side, rows in zip(("local", "remote"), steps, strict=True)},
        "remote_minus_local_s": {
            field: distribution([b[field] - a[field] for a, b in pairs]) for field in fields if field.endswith("_s")
        } if same_length else None,
    }


def train(root, filename="train-actual.log"):
    path = root / filename
    if not path.is_file():
        return None
    rows, started = [], {}
    oom_ranks = []
    out_of_memory = False
    with path.open() as log:
        for line in log:
            if not line.endswith("\n"):
                continue
            if line.startswith("PROFILE "):
                rows.append(json.loads(line.removeprefix("PROFILE ")))
            elif line.startswith("PROFILE_BEGIN "):
                event = json.loads(line.removeprefix("PROFILE_BEGIN "))
                started[event["rank"]] = event["phase"]
            elif line.startswith("PROFILE_OOM "):
                oom_ranks.append(json.loads(line.removeprefix("PROFILE_OOM ")))
                out_of_memory = True
            elif "OutOfMemoryError" in line or "CUDA out of memory" in line:
                out_of_memory = True
    phases = {}
    for name in ("prepare", "load_and_shard", "forward", "backward_and_clip", "adamw_step"):
        samples = [r for r in rows if r["phase"] == name]
        if samples:
            phases[name] = {
                "ranks": sorted(r["rank"] for r in samples),
                "slowest_rank_s": max(r["seconds"] for r in samples),
                "max_allocated_gib": max(r["allocated_gib"] for r in samples),
                "max_reserved_gib": max(r["reserved_gib"] for r in samples),
                "max_rank_rss_gib": max(r["rss_gib"] for r in samples),
            }
    optimizer_ranks = sorted(r["rank"] for r in rows if r.get("optimizer_steps") == 1)
    result = {
        "phases": phases, "last_started_phase_by_rank": started, "out_of_memory": out_of_memory,
        "oom_ranks": oom_ranks, "optimizer_step_ranks": optimizer_ranks,
        "prepared": [r for r in rows if r["phase"] == "prepare"],
        "optimizer": [r for r in rows if r["phase"] == "adamw_step"],
    }
    update_phases = ("forward", "backward_and_clip", "adamw_step")
    if all(phases.get(name, {}).get("ranks") == list(range(8)) for name in update_phases):
        result["update_wall_s"] = sum(phases[name]["slowest_rank_s"] for name in update_phases)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    root = parser.parse_args().directory
    entries = (
        ("libero-pilot-b", 1), ("libero-pilot-vllm-b", 1), ("robo-pilot", 1), ("robo-pilot-vllm", 1),
        ("local8", 8), ("robo8", 8), ("remote8", 8), ("local-resample8", 8),
    )
    result = {name: matrix(root,name,n) for name,n in entries}
    print(json.dumps(
        {**result, "replay": replay(root), "libero_seed_pairs": compare_libero(root),
         "training": train(root), "training_offload": train(root, "train-offload.log")},
        indent=2, allow_nan=False,
    ))


if __name__ == "__main__":
    main()
