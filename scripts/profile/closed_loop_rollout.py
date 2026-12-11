"""Collect one BF16 xhigh PEAR trajectory using a simulator stdio command."""

import argparse
import base64
import io
import itertools
import json
import random
import subprocess
import time
from pathlib import Path
from threading import Event, Thread

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor, GenerationConfig, LogitsProcessor

from pear.agent_loop.protocol import JsonBlockProtocol
from pear.sim.profile_latency import mark

REMINDER = "The current camera frames follow. End your response with one json block containing the next action."


class TokenScores(LogitsProcessor):
    def __init__(self):
        self.ids = []
        self.logprobs = []
        self.distributions = []
        self.chosen = []

    def __call__(self, input_ids, scores):
        if self.distributions:
            previous, norm = self.distributions.pop()
            self.chosen.append(previous.gather(-1, input_ids[:, -1:]).reshape(()) - norm)
        work = scores.detach().float()
        values, ids = work.topk(32, dim=-1)
        self.ids.append(ids.squeeze(0))
        norm = work.logsumexp(dim=-1, keepdim=True)
        self.logprobs.append((values - norm).squeeze(0))
        self.distributions.append((work, norm.reshape(())))
        return scores


class TokenClock:
    def __init__(self, progress):
        self.progress = progress
        self.count = 0
        self.first = None
        self.first_token = None
        self.primed = False

    def put(self, value):
        if self.primed:
            self.count += value.numel()
            if self.first is None:
                self.first = time.monotonic()
                self.first_token = int(value.reshape(-1)[0])
            if self.count == 1 or self.count % 512 == 0:
                self.progress(self.count)
        else:
            self.primed = True

    def end(self):
        pass



class VllmBackend:
    def __init__(self, args, tokenizer):
        import pynvml
        import vllm

        self.nvml = pynvml
        self.nvml.nvmlInit()
        uuid = str(torch.cuda.get_device_properties(0).uuid).removeprefix("GPU-")
        self.device = self.nvml.nvmlDeviceGetHandleByUUID(f"GPU-{uuid}")
        self.image_token = tokenizer.convert_tokens_to_ids("<|image_pad|>")
        self.version = vllm.__version__
        self.params = vllm.SamplingParams
        self.latency_only = args.latency_only
        self.model = vllm.LLM(
            model=str(args.weights), dtype="bfloat16", max_model_len=args.context, max_num_seqs=1,
            gpu_memory_utilization=0.90, enforce_eager=True, max_logprobs=32,
            limit_mm_per_prompt={"image": 3 * args.turn_limit, "video": 0},
            skip_mm_profiling=True, disable_log_stats=False,
        )

    def generate(self, inputs, messages, seed, limit, fixed, warmup=False):
        expected = inputs["input_ids"][0].tolist()
        # vLLM expands each canonical placeholder back to its image's patch sequence.
        prompt = []
        for token, group in itertools.groupby(expected):
            prompt.extend([token] if token == self.image_token else group)
        images = [
            item["image"] for message in messages if isinstance(message["content"], list)
            for item in message["content"] if item["type"] == "image"
        ]
        assert prompt.count(self.image_token) == len(images)
        params = self.params(
            max_tokens=limit, min_tokens=limit if fixed else 0, seed=seed,
            temperature=0.0 if warmup else 1.0, logprobs=None if warmup or self.latency_only else 32,
        )
        data = {"prompt_token_ids": prompt, "multi_modal_data": {"image": images}}
        finished = Event()
        peak = self.nvml.nvmlDeviceGetMemoryInfo(self.device).used

        def track_memory():
            nonlocal peak
            while not finished.wait(0.2):
                peak = max(peak, self.nvml.nvmlDeviceGetMemoryInfo(self.device).used)

        monitor = Thread(target=track_memory, daemon=True)
        monitor.start()
        try:
            start = time.monotonic()
            if not warmup:
                mark("model_submit")
            result = self.model.generate(data, params, use_tqdm=False)[0]
            elapsed = time.monotonic() - start
            if not warmup:
                mark("tool_generated", ttft_s=result.metrics.first_token_latency)
        finally:
            finished.set()
            monitor.join()
        assert list(result.prompt_token_ids) == expected
        if warmup:
            return None
        output = result.outputs[0]
        tokens = torch.tensor(output.token_ids, dtype=torch.long)
        chosen, top_ids, top_probs = [], [], []
        for token, scores in zip(output.token_ids, output.logprobs or [], strict=not self.latency_only):
            ranked = sorted(
                ((index, item) for index, item in scores.items() if item.rank <= 32),
                key=lambda pair: pair[1].rank,
            )
            assert len(ranked) == 32
            chosen.append(scores[token].logprob)
            top_ids.append([index for index, _ in ranked])
            top_probs.append([item.logprob for _, item in ranked])
        assert result.metrics.first_token_latency > 0
        memory = max(peak, self.nvml.nvmlDeviceGetMemoryInfo(self.device).used)
        stats = {"ttft_s": result.metrics.first_token_latency, "action_ready_s": elapsed,
                 "peak_device_used_gib": memory / 2**30, "engine_finish_reason": output.finish_reason}
        return tokens, torch.tensor(chosen), torch.tensor(top_ids), torch.tensor(top_probs), stats


def save_frames(directory, index, observation):
    turn = JsonBlockProtocol.turn_text(observation["observation"]["state"], REMINDER)
    content = [{"type": "text", "text": turn}]
    for camera, encoded in zip(observation["cameras"], observation["images"], strict=True):
        name = f"{index:03d}-{camera}.png"
        data = base64.b64decode(encoded)
        (directory / name).write_bytes(data)
        content.extend([
            {"type": "text", "text": f"[{camera}]"},
            {"type": "image", "image": Image.open(io.BytesIO(data)).convert("RGB"), "profile_path": name},
        ])
    return {"role": "user", "content": content}


def request(process, message=None):
    start = time.monotonic()
    if message is not None:
        process.stdin.write(json.dumps(message) + "\n")
        process.stdin.flush()
    line = process.stdout.readline()
    if not line:
        raise RuntimeError(f"simulator protocol ended, exit status {process.poll()}")
    result = json.loads(line)
    result["round_trip_s"] = time.monotonic() - start
    result["response_bytes"] = len(line.encode())
    if "error" in result:
        raise RuntimeError(result["error"])
    return result


def strip_images(messages):
    output = []
    for message in messages:
        content = message["content"]
        if isinstance(content, list):
            content = [{k: v for k, v in item.items() if k != "image"} for item in content]
        output.append({**message, "content": content})
    return output


def append_exact_history(inputs, previous, response, tokenizer):
    """Keep the sampled prefix verbatim and append the latest user/assistant template tail."""
    im_start = tokenizer.convert_tokens_to_ids("<|im_start|>")
    positions = (inputs["input_ids"][0] == im_start).nonzero().flatten()
    if positions.numel() < 2:
        raise RuntimeError("can't find the latest user and assistant chat markers")
    start = int(positions[-2])
    separator = tokenizer.encode("\n", add_special_tokens=False)
    end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    extra = separator if int(response[-1]) == end else [end, *separator]
    continuation = response.new_tensor(extra)
    tail = inputs["input_ids"][:, start:]
    inputs["input_ids"] = torch.cat((previous["input_ids"], response[None], continuation[None], tail), dim=1)
    for key, fill in (("attention_mask", 1), ("mm_token_type_ids", 0), ("token_type_ids", 0)):
        if key in inputs:
            current = inputs[key]
            spacer = current.new_full((1, response.numel() + continuation.numel()), fill)
            inputs[key] = torch.cat((previous[key], spacer, current[:, start:]), dim=1)
    return inputs


def append_event(path, data):
    with path.open("a") as out:
        out.write(json.dumps(data, allow_nan=False) + "\n")
    print(json.dumps(data, allow_nan=False), flush=True)


def rollout(args):
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    events = out / "events.jsonl"
    torch.manual_seed(args.seed)
    sample_seeds = random.Random(args.seed)
    process = None
    obs = None
    generated_total = 0
    turns = 0
    end_reason = "error"
    success = False
    start = time.monotonic()
    try:
        with (out / "sim-launch.log").open("w") as log:
            process = subprocess.Popen(
                args.sim_command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True, bufsize=1,
            )
        load_start = time.monotonic()
        processor = AutoProcessor.from_pretrained(args.weights, local_files_only=True)
        backend = None
        if args.engine == "vllm":
            backend = VllmBackend(args, processor.tokenizer)
            generation = GenerationConfig.from_pretrained(args.weights, local_files_only=True)
        else:
            model = AutoModelForImageTextToText.from_pretrained(
                args.weights, dtype=torch.bfloat16, device_map={"": 0},
                attn_implementation="sdpa", use_kernels=False, local_files_only=True,
            ).eval()
            generation = model.generation_config
            torch.cuda.synchronize()
        append_event(events, {
            "phase": "load", "seconds": time.monotonic() - load_start, "torch": torch.__version__,
            "cuda_runtime": torch.version.cuda, "engine": args.engine,
            "engine_version": backend.version if backend else None,
            "model_revision": args.weights.name, "gpu": torch.cuda.get_device_name(),
            "reasoning_effort": "xhigh", "enable_thinking": True, "seed": args.seed,
            "env": args.env, "location": args.location, "context_limit": args.context,
            "temperature": 1.0, "top_p": 1.0, "top_k": 0,
            "fixed_decode_tokens": args.fixed_decode_tokens, "warmup_decode_tokens": args.warmup_decode_tokens,
        })
        readiness = request(process)
        assert readiness["ready"]
        append_event(events, {"phase": "sim_ready", "startup_s": readiness.get("startup_s"),
                              "call_wait_s": readiness["round_trip_s"]})
        obs = request(process, {"op": "open", "env": args.env})
        mark("observation_received", turn=0, images=len(obs["images"]))
        append_event(events, {
            "phase": "open", "observation_state": obs["observation"]["state"],
            **{k: obs[k] for k in ("service_s", "encoding_s", "round_trip_s", "response_bytes", "cameras")},
        })
        messages = [
            {"role": "system", "content": obs["system"]}, save_frames(out, 0, obs),
        ]
        template_options = dict(add_generation_prompt=True, enable_thinking=True, reasoning_effort="xhigh")
        stop_ids = generation.eos_token_id
        stop_ids = set(stop_ids if isinstance(stop_ids, list) else [stop_ids])
        previous = previous_response = None
        for turn in range(args.turn_limit):
            begin = time.monotonic()
            rendered = processor.apply_chat_template(messages, tokenize=False, **template_options)
            if turn == 0:
                assert "Reasoning effort is set to xhigh." in rendered and rendered.rstrip().endswith("<think>")
            inputs = processor.apply_chat_template(
                messages, tokenize=True, return_dict=True, return_tensors="pt", **template_options,
            )
            if previous is not None:
                inputs = append_exact_history(inputs, previous, previous_response, processor.tokenizer)
            prompt_size = inputs["input_ids"].shape[1]
            remaining = args.context - prompt_size
            if remaining < 1:
                end_reason = "context_budget"
                break
            if args.fixed_decode_tokens:
                remaining = min(remaining, args.fixed_decode_tokens)
            if args.turn_token_limit:
                remaining = min(remaining, args.turn_token_limit)
            if backend is None:
                device_inputs = {k: v.to("cuda") for k, v in inputs.items()}
            prep = time.monotonic() - begin
            if turn == 0 and args.warmup_decode_tokens:
                warm_count = min(remaining, args.warmup_decode_tokens)
                warm_start = time.monotonic()
                if backend:
                    backend.generate(inputs, messages, args.seed, warm_count, fixed=True, warmup=True)
                else:
                    with torch.inference_mode():
                        model.generate(**device_inputs, do_sample=False, use_cache=True,
                                       max_new_tokens=warm_count, min_new_tokens=warm_count)
                    torch.cuda.synchronize()
                    torch.manual_seed(args.seed)
                append_event(events, {
                    "phase": "warmup", "seconds": time.monotonic()-warm_start, "generated": warm_count,
                })
            sample_seed = None
            if backend:
                sample_seed = sample_seeds.getrandbits(63)
                token_ids, chosen, heads, head_probs, sample_stats = backend.generate(
                    inputs, messages, sample_seed, remaining, fixed=bool(args.fixed_decode_tokens),
                )
            else:
                scores = TokenScores()
                torch.cuda.reset_peak_memory_stats()
                generated_start = time.monotonic()

                def progress(count):
                    append_event(events, {
                        "phase": "decode_progress", "turn": turn, "generated": count,
                        "seconds": time.monotonic() - generated_start,
                    })

                clock = TokenClock(progress)
                with torch.inference_mode():
                    ids = model.generate(
                        **device_inputs, do_sample=True, temperature=1.0, top_p=1.0, top_k=0,
                        max_new_tokens=remaining, min_new_tokens=remaining if args.fixed_decode_tokens else 0,
                        streamer=clock, logits_processor=[scores], use_cache=True,
                    )[0, prompt_size:]
                torch.cuda.synchronize()
                action_ready_s = time.monotonic() - generated_start
                assert ids.numel() == len(scores.ids) == len(scores.logprobs)
                token_ids = ids.cpu()
                heads = torch.stack(scores.ids).cpu()
                head_probs = torch.stack(scores.logprobs).cpu()
                # The chosen token may be outside top-32. Re-read its score from the sampling distribution.
                last_scores, last_norm = scores.distributions.pop()
                scores.chosen.append(last_scores[0, ids[-1]] - last_norm)
                chosen = torch.stack(scores.chosen).cpu()
                assert clock.first_token == int(token_ids[0])
                sample_stats = {
                    "ttft_s": clock.first - generated_start, "action_ready_s": action_ready_s,
                    "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
                    "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
                }
            generated_total += token_ids.numel()
            if not args.latency_only:
                assert chosen.shape == token_ids.shape and torch.isfinite(chosen).all()
                matching = heads == token_ids[:, None]
                assert torch.allclose(head_probs[matching], chosen[matching.any(-1)], atol=1e-5)
            raw = processor.tokenizer.decode(token_ids, skip_special_tokens=False)
            _, sep, answer = raw.rpartition("</think>")
            close_id = processor.tokenizer.convert_tokens_to_ids("</think>")
            reasoning = (token_ids == close_id).nonzero()
            record = {
                "phase": "turn", "turn": turn, "prompt_tokens": prompt_size, "output_tokens": len(token_ids),
                "thinking_tokens": int(reasoning[-1].item()) if reasoning.numel() else None,
                "rendered_xhigh": "Reasoning effort is set to xhigh." in rendered,
                "prepare_s": prep, "sample_seed": sample_seed, **sample_stats,
                "stop_token": int(token_ids[-1]) in stop_ids,
            }
            if not args.latency_only:
                torch.save({
                    "inputs": {key: tensor for key, tensor in inputs.items() if key != "pixel_values"},
                    "image_files": [item["profile_path"] for message in messages
                                    if isinstance(message["content"], list) for item in message["content"]
                                    if item["type"] == "image"],
                    "response": token_ids, "generated_mask": torch.ones_like(token_ids, dtype=torch.bool),
                    "rollout_logprobs": chosen, "rollout_topk_ids": heads, "rollout_topk_logprobs": head_probs,
                }, out / f"turn-{turn:03d}.pt")
            if args.fixed_decode_tokens:
                end_reason = "fixed_decode_probe"
                append_event(events, record)
                break
            blocks = JsonBlockProtocol.JSON_BLOCK_PATTERN.findall(answer if sep else raw)
            try:
                action = json.loads(blocks[-1]) if blocks else None
            except json.JSONDecodeError:
                action = None
            if action is not None and obs.get("schema"):
                try:
                    JsonBlockProtocol.check_action(action, obs["schema"])
                except ValueError:
                    action = None
            if not record["stop_token"] or action is None:
                end_reason = "context_budget" if not record["stop_token"] else "parse"
                append_event(events, record)
                break
            mark("tool_parsed", turn=turn)
            obs = request(process, {"op": "step", "action": action})
            mark("observation_received", turn=turn + 1, images=len(obs["images"]))
            turns += 1
            record.update({k: obs[k] for k in ("service_s", "encoding_s", "round_trip_s", "response_bytes")})
            record.update({
                "action": action, "executed": obs["observation"]["executed"],
                "outcome": obs["observation"]["outcome"], "observation_state": obs["observation"]["state"],
            })
            append_event(events, record)
            if obs["episode"]["done"]:
                success = obs["episode"]["success"]
                end_reason = obs["observation"].get("env_end_reason") or ("success" if success else "environment_limit")
                break
            previous, previous_response = inputs, token_ids
            clean = processor.tokenizer.decode(token_ids, skip_special_tokens=True)
            thought, delim, clean_answer = clean.rpartition("</think>")
            # Skip-special decode can drop the closing think token. Use its split in the raw text for history.
            if not delim and sep:
                thought = raw.rpartition("</think>")[0]
                clean_answer = answer
            elif not delim:
                clean_answer = clean
            messages.extend([
                {"role": "assistant", "content": clean_answer.split("<|im_end|>")[0].strip(),
                 "reasoning_content": thought.strip() if (delim or sep) else ""},
                save_frames(out, turn + 1, obs),
            ])
            (out / "history.json").write_text(json.dumps(strip_images(messages)))
        else:
            end_reason = "turn_limit"
    finally:
        append_event(events, {
            "phase": "episode_end", "seconds": time.monotonic() - start, "reason": end_reason,
            "success": success, "reward": float(success), "executed_turns": turns,
            "output_tokens": generated_total, "episode": obs.get("episode") if obs else None,
        })
        if process is not None:
            process.stdin.close()
            try:
                process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                process.terminate()
                process.wait(timeout=15)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--env", type=json.loads, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--location", required=True)
    p.add_argument("--engine", choices=("transformers", "vllm"), default="transformers")
    p.add_argument("--latency-only", action="store_true", help="Skip training logprobs and trajectory tensor capture.")
    p.add_argument("--context", type=int, default=256000)
    p.add_argument("--turn-limit", type=int, default=220)
    p.add_argument("--turn-token-limit", type=int, default=0)
    p.add_argument("--fixed-decode-tokens", type=int, default=0)
    p.add_argument("--warmup-decode-tokens", type=int, default=0)
    p.add_argument("sim_command", nargs=argparse.REMAINDER)
    args = p.parse_args()
    args.sim_command = args.sim_command[1:] if args.sim_command[:1] == ["--"] else args.sim_command
    if args.latency_only and (args.engine != "vllm" or args.warmup_decode_tokens):
        p.error("--latency-only requires vLLM and no warmup inside the measured episode")
    if not args.sim_command:
        p.error("a simulator command after -- is required")
    rollout(args)


if __name__ == "__main__":
    main()
