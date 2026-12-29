"""Single-device CIFAR-10 training with optional stratified holdout."""
import argparse
import copy
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch.nn import functional as F

from cifar_data import CLASSES, dataset_id, normalize, read_training, split_indices
from fast_model import CompactNet, jitter, scores


def args_for_run():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--split-seed", type=int, default=2026)
    p.add_argument("--lr", type=float, default=0.003)
    p.add_argument("--recipe", choices=["plain", "enhanced"], default="enhanced")
    p.add_argument("--full", action="store_true", help="Refit with all 50000 labels, no validation")
    return p.parse_args()


@torch.inference_mode()
def evaluate(net, x, y, batch, amp):
    net.eval()
    with torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=amp):
        logits = torch.cat([scores(net, b) for b in x.split(batch)])
        flipped = torch.cat([scores(net, b.flip(3)) for b in x.split(batch)])
    return [float((z.argmax(1) == y).float().mean()) for z in (logits, logits + flipped)]


def train(args):
    if args.epochs < 1 or args.batch_size < 2 or args.lr <= 0:
        raise ValueError("Expected positive epochs and learning rate, batch_size >= 2")
    args.out.mkdir(parents=True, exist_ok=True)
    if any((args.out / name).exists() for name in ["history.jsonl", "best.pt", "final.pt"]):
        raise FileExistsError(f"Use an empty output directory: {args.out}")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    x, y = read_training(args.data)
    fingerprint = dataset_id(x, y)
    ti, vi = split_indices(y, args.split_seed, 0 if args.full else 500)
    if args.batch_size > len(ti):
        raise ValueError("Batch larger than training set")
    # Randomize the stem sample, as split_indices groups the images by class.
    ti = ti[torch.randperm(len(ti))]
    if not args.full:
        vx, vy = normalize(x[vi], device), y[vi].to(device)
    x, y = normalize(x[ti], device), y[ti].to(device)
    net = CompactNet().to(device, memory_format=torch.channels_last)
    net.fit_stem(x[:1024])
    enhanced = args.recipe == "enhanced"
    avg = copy.deepcopy(net).requires_grad_(False) if enhanced else net
    groups = [dict(params=[p for p in net.parameters() if p.ndim == n and p.requires_grad],
                   weight_decay=0 if n == 1 else 0.04) for n in (1, 2, 4)]
    opt = torch.optim.AdamW(groups, lr=args.lr, fused=device.type == "cuda")
    config = dict(vars(args), data=str(args.data), out=str(args.out), train_size=len(ti),
                  val_size=len(vi), torch_version=str(torch.__version__), amp=amp,
                  dataset_id=fingerprint, model="CompactNet",
                  params=sum(p.numel() for p in net.parameters()))
    print(json.dumps(config), flush=True)
    (args.out / "config.json").write_text(json.dumps(config, indent=2))
    steps = len(ti) // args.batch_size
    best = -1.
    for epoch in range(1, args.epochs + 1):
        start = time.monotonic()
        net.train()
        loss_sum = torch.zeros((), device=device)
        order = torch.randperm(len(x), device=device)[:steps * args.batch_size]
        for j, ids in enumerate(order.split(args.batch_size)):
            frac = ((epoch - 1) * steps + j + 1) / (steps * args.epochs)
            lr_scale = (0.04 + 0.96 * frac / 0.10 if frac < 0.10
                        else 0.01 + 0.99 * (1 + math.cos(math.pi * (frac - 0.10) / 0.90)) / 2)
            for group in opt.param_groups:
                group["lr"] = args.lr * lr_scale
            bx = jitter(x[ids], 11 if enhanced and frac <= 0.94 else 0)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                logits = net(bx)
                loss = F.cross_entropy(logits, y[ids], label_smoothing=0.15 if enhanced else 0.)
            loss.backward()
            opt.step()
            loss_sum += loss.detach()
            if enhanced and (j % 4 == 0 or j == steps - 1):
                with torch.no_grad():
                    decay = min(0.94, 1 - 1 / ((epoch - 1) * steps + j + 1))
                    for a, b in zip(avg.state_dict().values(), net.state_dict().values()):
                        if a.is_floating_point():
                            a.lerp_(b, 1 - decay)
                        else:
                            a.copy_(b)
        stats = {"epoch": epoch, "loss": float(loss_sum) / steps}
        if not math.isfinite(stats["loss"]):
            raise FloatingPointError(stats)
        save = args.full and epoch == args.epochs
        if not args.full:
            top1, tta = evaluate(avg, vx, vy, args.batch_size, amp)
            stats.update(val_acc=round(top1, 6), flip_acc=round(tta, 6))
            save = tta > best
            best = max(best, tta)
        stats["seconds"] = round(time.monotonic() - start, 2)
        if device.type == "cuda":
            stats["peak_mib"] = round(torch.cuda.max_memory_allocated(device) / 2**20)
        if save:
            tmp = args.out / "checkpoint.tmp"
            torch.save({"state": avg.state_dict(), "classes": CLASSES, "config": config,
                        "epoch": epoch, "metrics": stats}, tmp)
            tmp.replace(args.out / ("final.pt" if args.full else "best.pt"))
        with (args.out / "history.jsonl").open("a") as f:
            print(json.dumps(stats), file=f)
        print(json.dumps(stats), flush=True)


if __name__ == "__main__":
    train(args_for_run())
