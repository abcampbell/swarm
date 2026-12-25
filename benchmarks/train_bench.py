"""Fixed-size GPT training throughput test on random tokens (no downloads).

Numbers are comparable between machines running this file, not to public
benchmarks. Single device: `python train_bench.py`. Multi-GPU:
`torchrun --standalone --nproc_per_node=N train_bench.py`.
"""

import argparse
import contextlib
import json
import os
import time

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn


class Block(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.ln1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.out = nn.Linear(dim, dim)
        self.ln2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))

    def forward(self, x):
        b, t, c = x.shape
        q, k, v = (
            y.view(b, t, self.heads, c // self.heads).transpose(1, 2)
            for y in self.qkv(self.ln1(x)).chunk(3, dim=-1)
        )
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.out(a.transpose(1, 2).reshape(b, t, c))
        return x + self.mlp(self.ln2(x))


class GPT(nn.Module):
    def __init__(self, vocab, seq, dim, layers, heads):
        super().__init__()
        self.tok = nn.Embedding(vocab, dim)
        self.pos = nn.Embedding(seq, dim)
        self.blocks = nn.Sequential(*[Block(dim, heads) for _ in range(layers)])
        self.ln = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, vocab, bias=False)

    def forward(self, idx):
        pos = torch.arange(idx.shape[1], device=idx.device)
        return self.head(self.ln(self.blocks(self.tok(idx) + self.pos(pos))))


def pick_device(name):
    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def sync(device):
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    p.add_argument("--precision", default="auto", choices=["auto", "fp32", "bf16"])
    p.add_argument("--seconds", type=float, default=600)
    p.add_argument("--warmup", type=int, default=10, help="untimed steps")
    p.add_argument("--window", type=int, default=5, help="steps per timing sample")
    p.add_argument("--batch", type=int, default=16, help="per device")
    p.add_argument("--seq", type=int, default=512)
    p.add_argument("--dim", type=int, default=512)
    p.add_argument("--layers", type=int, default=8)
    p.add_argument("--heads", type=int, default=8)
    p.add_argument("--vocab", type=int, default=32768)
    p.add_argument("--threads", type=int, default=0)
    a = p.parse_args()

    device = pick_device(a.device)
    world = int(os.environ.get("WORLD_SIZE", 1))
    rank = int(os.environ.get("RANK", 0))
    local = int(os.environ.get("LOCAL_RANK", 0))
    if a.threads:
        torch.set_num_threads(a.threads)
    if world > 1:
        dist.init_process_group("nccl" if device == "cuda" else "gloo")
    if device == "cuda":
        torch.cuda.set_device(local)

    precision = a.precision
    if precision == "auto":
        precision = "bf16" if device == "cuda" and torch.cuda.is_bf16_supported() else "fp32"
    amp = (
        torch.autocast(device, dtype=torch.bfloat16)
        if precision == "bf16"
        else contextlib.nullcontext()
    )

    torch.manual_seed(1337)
    model = GPT(a.vocab, a.seq, a.dim, a.layers, a.heads).to(device)
    params = sum(x.numel() for x in model.parameters())
    if world > 1:
        model = nn.parallel.DistributedDataParallel(
            model, device_ids=[local] if device == "cuda" else None
        )
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)

    gen = torch.Generator().manual_seed(1337 + rank)
    data = torch.randint(a.vocab, (8, a.batch, a.seq + 1), generator=gen).to(device)

    def step(i):
        batch = data[i % len(data)]
        with amp:
            logits = model(batch[:, :-1])
            loss = F.cross_entropy(logits.flatten(0, 1), batch[:, 1:].flatten())
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)

    for i in range(a.warmup):
        step(i)
    sync(device)

    rates, steps = [], 0
    start = last = time.perf_counter()
    stop = torch.zeros(1, device=device)
    while not stop.item():
        for _ in range(a.window):
            step(steps)
            steps += 1
        sync(device)
        now = time.perf_counter()
        rates.append(a.window * a.batch * a.seq * world / (now - last))
        last = now
        stop[0] = float(now - start >= a.seconds)
        if world > 1:
            dist.broadcast(stop, 0)  # every rank stops on the same step

    if rank == 0:
        edge = max(1, len(rates) // 10)
        print(json.dumps({
            "device": device,
            "device_name": torch.cuda.get_device_name() if device == "cuda" else device,
            "world_size": world,
            "precision": precision,
            "torch": torch.__version__,
            "params": params,
            "batch_per_device": a.batch,
            "seq": a.seq,
            "steps": steps,
            "seconds": round(last - start, 1),
            "tokens_per_sec": round(steps * a.batch * a.seq * world / (last - start), 1),
            "first_tokens_per_sec": round(sum(rates[:edge]) / edge, 1),
            "last_tokens_per_sec": round(sum(rates[-edge:]) / edge, 1),
        }))
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
