"""Run one full-parameter update on eight aligned PEAR trajectories."""

import argparse
import json
import os
import resource
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.distributed as dist
from PIL import Image
from torch import nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
from torch.nn.functional import linear
from torch.utils.checkpoint import checkpoint
from transformers import AutoModelForImageTextToText, AutoProcessor


def episode_metadata(path):
    events = [json.loads(line) for line in (path / "events.jsonl").read_text().splitlines()]
    load = next(e for e in events if e["phase"] == "load")
    end = next(e for e in events if e["phase"] == "episode_end")
    if end["reason"] in {"error", "turn_limit"} or not (path / "turn-000.pt").is_file():
        raise ValueError(f"incomplete episode: {path.name} {end['reason']}")
    return load, end


def compose(path, processor):
    records = [torch.load(f, weights_only=True) for f in sorted(path.glob("turn-*.pt"))]
    if not records:
        raise ValueError(f"no turn files in {path.name}")
    last = records[-1]
    inputs = last["inputs"]
    response = last["response"][None]
    for key, fill in (("attention_mask", 1), ("mm_token_type_ids", 0), ("token_type_ids", 0)):
        if key in inputs:
            inputs[key] = torch.cat((inputs[key], response.new_full(response.shape, fill).to(inputs[key])), dim=1)
    inputs["input_ids"] = torch.cat((inputs["input_ids"], response), dim=1)
    positions, sampled, top_ids, top_probs = [], [], [], []
    for index, turn in enumerate(records):
        prompt = turn["inputs"]["input_ids"][0]
        if index == len(records) - 1:
            prompt = prompt[:-response.numel()]
        answer = turn["response"]
        size = answer.numel()
        offset = prompt.numel()
        assert torch.equal(inputs["input_ids"][0, :offset], prompt), (path.name, index, "prompt prefix")
        assert torch.equal(inputs["input_ids"][0, offset:offset+size], answer), (path.name, index, "response prefix")
        assert turn["generated_mask"].all() and turn["generated_mask"].numel() == size
        assert turn["rollout_logprobs"].shape == (size,)
        assert torch.isfinite(turn["rollout_logprobs"]).all()
        assert turn["rollout_topk_ids"].shape == turn["rollout_topk_logprobs"].shape == (size, 32)
        positions.append(torch.arange(offset-1, offset+size-1))
        sampled.append(answer)
        top_ids.append(turn["rollout_topk_ids"])
        top_probs.append(turn["rollout_topk_logprobs"])
    images = []
    for name in last["image_files"]:
        with Image.open(path / name) as image:
            images.append(image.convert("RGB"))
    pixels = processor.image_processor(images, return_tensors="pt")
    assert torch.equal(pixels["image_grid_thw"], inputs["image_grid_thw"])
    inputs["pixel_values"] = pixels["pixel_values"]
    return inputs, tuple(torch.cat(xs) for xs in (positions, sampled, top_ids, top_probs))


class ScoreHead(nn.Module):
    def __init__(self, weight, chunk_size=96):
        super().__init__()
        self.weight = weight
        self.chunk_size = chunk_size

    def chunk(self, hidden, drawn, top_ids, rollout_top, weight):
        logp = linear(hidden, weight).float().log_softmax(-1)
        current = logp.gather(-1, top_ids)
        with torch.no_grad():
            p, q = current.exp(), rollout_top.exp()
            tail_ratio = (1 - q.sum(-1)).clamp_min(1e-6) / (1 - p.sum(-1)).clamp_min(1e-6)
            residual = q - tail_ratio[:, None] * p
        centering = (residual * current).sum(-1)
        return (centering - logp.gather(-1, drawn[:, None]).squeeze(-1)).sum()

    def forward(self, hidden, drawn, top_ids, rollout_top):
        chunks = [value.split(self.chunk_size) for value in (hidden, drawn, top_ids, rollout_top)]
        return sum(checkpoint(self.chunk, *items, self.weight, use_reentrant=False) for items in zip(*chunks, strict=True))


class TokenChunkedMLP(nn.Module):
    """Bound the recomputation workspace of the token-wise feed-forward network."""

    def __init__(self, dense_mlp, chunk_size):
        super().__init__()
        self.dense_mlp = dense_mlp
        self.chunk_size = chunk_size

    def forward(self, hidden):
        if hidden.shape[-2] <= self.chunk_size:
            return self.dense_mlp(hidden)
        return torch.cat([
            checkpoint(self.dense_mlp, tile, use_reentrant=False)
            for tile in hidden.split(self.chunk_size, dim=-2)
        ], dim=-2)


class Actor(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.body = model.model
        if model.lm_head.weight is self.body.language_model.embed_tokens.weight:
            raise ValueError("the profile expects the original untied PEAR embedding and output head")
        self.head = ScoreHead(model.lm_head.weight)

    def forward(self, inputs, targets, offload_activations=False):
        positions, drawn, top_ids, rollout_top = targets
        saved_tensors = torch.autograd.graph.save_on_cpu(pin_memory=True) if offload_activations else nullcontext()
        with saved_tensors:
            hidden = self.body(**inputs, use_cache=False).last_hidden_state[0]
        # Checkpoint chunks share the same head weight. Only the body uses CPU offload.
        return self.head(hidden.index_select(0, positions), drawn, top_ids, rollout_top)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    activation = parser.add_mutually_exclusive_group()
    activation.add_argument("--offload-activations", dest="offload", action="store_true",
                            help="Save autograd tensors in pinned host memory.")
    activation.add_argument("--keep-activations-on-gpu", dest="offload", action="store_false",
                            help="Keep autograd tensors on the GPU, overriding the memory estimate.")
    parser.set_defaults(offload=None)
    parser.add_argument("--mlp-token-chunk-size", type=int, default=0,
                        help="Checkpoint each token tile in the text MLP, or use 0 for the original MLP.")
    parser.add_argument("trajectories", type=Path, nargs=8)
    args = parser.parse_args()
    if args.mlp_token_chunk_size < 0:
        parser.error("--mlp-token-chunk-size must be nonnegative")
    rank = int(os.environ["LOCAL_RANK"])
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device)
    world = dist.get_world_size()
    assert world == 8

    def mark(phase):
        dist.barrier()
        torch.cuda.reset_peak_memory_stats()
        event = json.dumps({"phase": phase, "rank": rank})
        sys.stdout.write(f"PROFILE_BEGIN {event}\n")
        sys.stdout.flush()
        return time.monotonic()

    def report(phase, start, ended=None, **extra):
        torch.cuda.synchronize()
        end = time.monotonic() if ended is None else ended
        record = dict(phase=phase, rank=rank, seconds=end-start,
                      allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                      reserved_gib=torch.cuda.max_memory_reserved()/2**30,
                      rss_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024**2, **extra)
        sys.stdout.write(f"PROFILE {json.dumps(record)}\n")
        sys.stdout.flush()

    metadata = [episode_metadata(path) for path in args.trajectories]
    env = metadata[0][0]["env"]
    assert all(m["env"] == env and m["model_revision"] == args.weights.name for m, _ in metadata)
    rewards = torch.tensor([episode["reward"] for _, episode in metadata], device=device)
    assert rewards.min().item() == 0 and rewards.max().item() == 1, "reward group must be mixed"
    advantage = ((rewards - rewards.mean()) / (rewards.std() + 1e-6))[rank]

    started = mark("prepare")
    processor = AutoProcessor.from_pretrained(args.weights, local_files_only=True)
    inputs, targets = compose(args.trajectories[rank], processor)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    targets = tuple(t.to(device) for t in targets)
    count = torch.tensor(targets[0].numel(), device=device)
    dist.all_reduce(count)
    report("prepare", started, input_tokens=inputs["input_ids"].numel(),
           output_tokens=targets[0].numel(), reward=rewards[rank].item(), global_generated=count.item())

    started = mark("load_and_shard")
    model = AutoModelForImageTextToText.from_pretrained(
        args.weights, dtype=torch.float32, attn_implementation="sdpa", use_kernels=False, local_files_only=True,
    )
    model.config.use_cache = False
    text_config = model.config.text_config
    checkpoint_bytes = inputs["input_ids"].numel() * text_config.hidden_size * text_config.num_hidden_layers * 2
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    actor = Actor(model)
    del model
    actor.train()
    mesh = init_device_mesh("cuda", (world,))
    # Keep the sharded optimizer weights in FP32 so a 1e-6 update survives rounding.
    precision = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
    shard_options = {"mesh": mesh, "mp_policy": precision}
    for block in actor.body.language_model.layers:
        if args.mlp_token_chunk_size:
            block.mlp = TokenChunkedMLP(block.mlp, args.mlp_token_chunk_size)
        fully_shard(block, **shard_options)
    for block in actor.body.visual.blocks:
        fully_shard(block, **shard_options)
    fully_shard(actor.head, reshard_after_forward=False, **shard_options)
    fully_shard(actor, **shard_options)
    optimizer = torch.optim.AdamW(actor.parameters(), lr=1e-6, foreach=False)
    free_bytes, _ = torch.cuda.mem_get_info()
    activation_budget = free_bytes + torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
    offload = args.offload
    if offload is None:
        # Checkpointing saves a BF16 residual tensor per text block.
        needs_offload = torch.tensor(int(checkpoint_bytes > activation_budget), device=device)
        dist.all_reduce(needs_offload, op=dist.ReduceOp.MAX)
        offload = bool(needs_offload.item())
    report("load_and_shard", started, optimizer_parameter_dtype="float32", compute_dtype="bfloat16",
           offload_activations=offload, mlp_token_chunk_size=args.mlp_token_chunk_size,
           estimated_checkpoint_input_gib=checkpoint_bytes/2**30,
           activation_budget_gib=activation_budget/2**30)

    started = mark("forward")
    loss = actor(inputs, targets, offload_activations=offload) * advantage * world / count
    assert torch.isfinite(loss)
    report("forward", started, loss=loss.item())
    started = mark("backward_and_clip")
    loss.backward()
    parameters = [p for p in actor.parameters() if p.requires_grad]
    active = [p for p in parameters if p.grad is not None]
    grads = [p.grad.to_local() for p in active]
    grad_sq = sum(torch.linalg.vector_norm(g, dtype=torch.float32).square() for g in grads)
    dist.all_reduce(grad_sq)
    norm = grad_sq.sqrt()
    assert torch.isfinite(norm) and norm.item() > 0
    with torch.no_grad():
        scale = (1/(norm+1e-6)).clamp(max=1)
        for g in grads:
            g.mul_(scale)
    report("backward_and_clip", started, grad_norm=norm.item())
    # Sample a small gradient-bearing shard to confirm the update changed a master weight.
    checked = next(p for p in active if p.grad.to_local().numel() and p.grad.to_local().ndim == 1)
    local = checked.to_local().detach()
    sample_index = checked.grad.to_local().abs().argmax()
    before = local[sample_index].clone()
    started = mark("adamw_step")
    optimizer.step()
    torch.cuda.synchronize()
    optimizer_end = time.monotonic()
    assert len(optimizer.state) == len(active)
    assert all(state["step"].item() == 1 for state in optimizer.state.values())
    changed = (local[sample_index] != before).int()
    dist.all_reduce(changed)
    report("adamw_step", started, ended=optimizer_end, optimizer_steps=1, parameter_tensors_with_state=len(optimizer.state),
           trainable_parameter_tensors=len(parameters), ranks_with_changed_sample=changed.item())
    dist.destroy_process_group()


if __name__ == "__main__":
    try:
        main()
    except torch.OutOfMemoryError:
        if torch.cuda.is_initialized():
            failure = {
                "rank": int(os.environ["LOCAL_RANK"]),
                "allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
                "reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
            }
            sys.stdout.write(f"PROFILE_OOM {json.dumps(failure)}\n")
            sys.stdout.flush()
        raise
