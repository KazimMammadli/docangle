"""Train the 4-way page-orientation classifier (GPU); src.export_orientation turns a checkpoint into ONNX.

    python -m src.train_orientation --init models/orient_cls_v4.pt --close-up 0.5 --pairs --out models/orient_cls_v5

Validation: fixed samples from the *val* splits only, each page once as a whole page and once as a close-up. The epoch with the lowest
mean NLL over the --select pools and both views is saved as <out>.pt; <out>_last.pt is saved after every epoch and holds what --resume
needs. Test-set numbers come from `bench.run` afterwards.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import models

from .orient_data import _MEAN, _STD, OrientationDataset, list_pool

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EMA_DECAY = 0.998
CLIP_NORM = 5.0        # typical gradient norms: ~4 from ImageNet weights, ~0.5 when fine-tuning


class OrientNet(nn.Module):
    """A light backbone on a 1-channel page image -> 4 logits (clockwise 0/90/180/270): torchvision's MobileNetV3-Large or a timm model."""

    def __init__(self, backbone: str = "mobilenet_v3_large", pretrained: bool = True):
        super().__init__()
        if backbone == "mobilenet_v3_large":
            self.backbone = models.mobilenet_v3_large(weights=models.MobileNet_V3_Large_Weights.DEFAULT if pretrained else None)
            self.backbone.classifier[-1] = nn.Linear(self.backbone.classifier[-1].in_features, 4)
        else:
            import timm  # only these backbones need it
            self.backbone = timm.create_model(backbone, pretrained=pretrained, num_classes=4)

    def forward(self, x):  # x: (N,1,S,S) normalised
        return self.backbone(x.expand(-1, 3, -1, -1))


def normalise(x):
    """uint8 image batch -> network input, as in docangle/orientation.py."""
    return x.float().div_(255.0).sub_(_MEAN).div_(_STD)


def half_turns(x, y):
    """The batch followed by itself turned by 180 degrees (class c becomes c + 2)."""
    return torch.cat([x, x.flip(2, 3)]), torch.cat([y, (y + 2) % 4])


@torch.no_grad()
def update_ema(ema, model, step):
    decay = min(EMA_DECAY, (step + 1) / (step + 10))    # short memory at first, or the initial weights would linger for epochs
    for e, p in zip(ema.state_dict().values(), model.state_dict().values()):
        e.lerp_(p, 1 - decay) if e.is_floating_point() else e.copy_(p)


def _mem_available_gb() -> float:
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / 1024 / 1024
    return 0.0


def _preflight(min_free_gb: float, workers: int):
    """Refuse to start when RAM is short: an OOM on this 15 GB laptop freezes the whole desktop."""
    free = _mem_available_gb()
    need = max(min_free_gb, 1.5 + 0.35 * workers)
    if free < need:
        raise SystemExit(f"only {free:.1f} GB RAM available, need {need:.1f} GB. Close other jobs or lower --workers.")
    print(f"memory preflight ok: {free:.1f} GB available (need {need:.1f})", flush=True)


@torch.no_grad()
def evaluate(model, val, names, device):
    """{pool: {view: accuracy, half-turn error rate, NLL, n}} on the fixed val samples."""
    model.eval()
    out = {n: {} for n in names}
    for view, (x, y, src) in val.items():
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            lg = torch.cat([model(normalise(b.to(device))).float().cpu() for b in x.split(128)])
        nll, pred = F.cross_entropy(lg, y, reduction="none"), lg.argmax(1)
        for i, n in enumerate(names):
            m = src == i
            out[n][view] = {"acc": float((pred[m] == y[m]).float().mean()), "half": float((pred[m] == (y[m] + 2) % 4).float().mean()),
                            "nll": float(nll[m].mean()), "n": int(m.sum())}
    return out


def _save(obj, path):
    """Never leave a half-written checkpoint behind when a session is stopped while saving."""
    torch.save(obj, path + ".tmp")
    os.replace(path + ".tmp", path)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--samples", type=int, default=12000, help="training samples per epoch")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--size", type=int, default=320)
    ap.add_argument("--backbone", default="mobilenet_v3_large", help="mobilenet_v3_large (torchvision) or a timm model name")
    ap.add_argument("--close-up", type=float, default=0.0, help="share of the training samples that show only a part of the page")
    ap.add_argument("--pairs", action="store_true", help="half of every batch is the other half turned by 180 degrees (half the CPU work)")
    ap.add_argument("--train-pools", default="real_train:0.5,synth_train:0.5", help="name:weight,... (names under data/cache)")
    ap.add_argument("--val-pools", default="real_val:0.6,synth_val:0.4")
    ap.add_argument("--val-samples", type=int, default=4000, help="fixed val samples, half whole pages, half close-ups")
    ap.add_argument("--init", default=None, help="checkpoint to fine-tune from (same backbone)")
    ap.add_argument("--select", default="real_val",
                    help="comma list of val pools; the epoch with the lowest mean NLL (not accuracy) over them and both views is kept")
    ap.add_argument("--resume", action="store_true", help="continue from <out>_last.pt; give the arguments of the stopped run")
    ap.add_argument("--workers", type=int, default=4, help="DataLoader workers (each costs ~250 MB RAM)")
    ap.add_argument("--min-free-gb", type=float, default=6.0, help="refuse to start if less RAM is available")
    ap.add_argument("--out", default="models/orient_cls_v1")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    out = os.path.join(ROOT, a.out)
    stopped = None
    if a.resume:
        stopped = torch.load(out + "_last.pt", map_location="cpu", weights_only=False)
        changed = [k for k, v in vars(a).items() if k not in ("resume", "out", "workers", "min_free_gb") and stopped["args"][k] != v]
        if changed:
            raise SystemExit(f"--resume: {', '.join(changed)} differ from the stopped run")
    _preflight(a.min_free_gb, a.workers)
    torch.manual_seed(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = dev.type == "cuda"
    torch.backends.cudnn.benchmark = True

    tp = [x.split(":") for x in a.train_pools.split(",")]
    vp = [x.split(":") for x in a.val_pools.split(",")]
    tr_pools = [list_pool(n) for n, _ in tp]
    va_pools = [list_pool(n) for n, _ in vp]
    names = [n for n, _ in vp]
    print("device:", dev, "| train pools:", {n: len(p) for (n, _), p in zip(tp, tr_pools)},
          "| val pools:", {n: len(p) for n, p in zip(names, va_pools)}, flush=True)
    select = a.select.split(",")
    if not all(tr_pools + va_pools) or not set(select) <= set(names):
        raise SystemExit("a pool is empty (see above) or --select names a pool that --val-pools lacks")
    n, batch = (a.samples // 2, a.batch // 2) if a.pairs else (a.samples, a.batch)     # drawn by the CPU
    train = OrientationDataset(tr_pools, [float(w) for _, w in tp], n, a.size, seed=a.seed, close_up=a.close_up)
    order = list(range(n))             # the sampler, rewritten before every epoch: persistent workers are only sent indices
    # its own generator: what a DataLoader draws from the global one differs between a fresh and a resumed run
    tl = DataLoader(train, batch, sampler=order, num_workers=a.workers, persistent_workers=a.workers > 0, drop_last=True, pin_memory=amp,
                    generator=torch.Generator())
    val = {}                           # drawn once and kept (0.1 GB per 1000 samples at 320 px); the same pages in both views
    for view, close_up in (("whole", 0.0), ("close", 1.0)):
        ds = OrientationDataset(va_pools, [float(w) for _, w in vp], a.val_samples // 2, a.size, seed=777, close_up=close_up)
        val[view] = [torch.cat(t) for t in zip(*DataLoader(ds, 128, num_workers=a.workers))]

    model = OrientNet(a.backbone, pretrained=not (a.init or a.resume)).to(dev)
    if a.init:
        model.load_state_dict(torch.load(os.path.join(ROOT, a.init), map_location=dev, weights_only=False)["model"])
        print("fine-tuning from", a.init, flush=True)
    ema = copy.deepcopy(model)
    decayed = [p for p in model.parameters() if p.ndim > 1]
    plain = [p for p in model.parameters() if p.ndim <= 1]        # norm scales and biases: no weight decay
    opt = torch.optim.AdamW([{"params": decayed}, {"params": plain, "weight_decay": 0.0}], lr=a.lr, weight_decay=1e-4)
    steps = a.epochs * len(tl)
    warm = max(1, steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(          # linear warm-up over the first tenth, then cosine to zero
        opt, lambda s: min((s + 1) / warm, 0.5 * (1 + math.cos(math.pi * max(0, s - warm) / max(1, steps - warm)))))
    scaler = torch.amp.GradScaler(dev.type, enabled=amp)
    start, best, hist = 1, float("inf"), []
    if stopped:
        r = stopped["resume"]
        model.load_state_dict(r["model"])
        ema.load_state_dict(stopped["model"])
        opt.load_state_dict(r["optimiser"])
        sched.load_state_dict(r["scheduler"])
        scaler.load_state_dict(r["scaler"])
        start, best, hist = stopped["epoch"] + 1, r["best"], r["history"]
    os.makedirs(os.path.dirname(out), exist_ok=True)
    for ep in range(start, a.epochs + 1):
        torch.manual_seed(a.seed * 1000 + ep)           # dropout: a resumed run draws it like an uninterrupted one
        order[:] = range((ep - 1) * n, ep * n)          # a sample depends on (seed, index) only: new every epoch, same in every run
        model.train()
        t0, tot = time.time(), 0.0
        for x, y, _ in tl:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            if a.pairs:
                x, y = half_turns(x, y)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(dev.type, dtype=torch.float16, enabled=amp):
                loss = F.cross_entropy(model(normalise(x)), y, label_smoothing=0.05)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), CLIP_NORM)
            scaler.step(opt)
            scaler.update()
            sched.step()
            update_ema(ema, model, sched.last_epoch)
            tot += float(loss.detach())
        m = evaluate(ema, val, names, dev)
        score = float(np.mean([r["nll"] for p in select for r in m[p].values()]))
        hist.append({"epoch": ep, "train_loss": tot / len(tl), "sec": time.time() - t0, "score": score, "val": m})
        print(f"ep {ep:02d} loss {tot / len(tl):.3f} | nll of {a.select} {score:.4f} | {time.time() - t0:.0f}s", flush=True)
        for p in names:
            print(f"  {p:20s}" + " | ".join(f"{v} acc {r['acc']:.2%} half-turn {r['half']:.2%} nll {r['nll']:.3f}" for v, r in m[p].items()), flush=True)
        state = {"model": ema.state_dict(), "backbone": a.backbone, "size": a.size, "epoch": ep, "val": hist[-1], "args": vars(a)}
        if score < best:
            best = score
            _save(state, out + ".pt")
        state["resume"] = {"model": model.state_dict(), "optimiser": opt.state_dict(), "scheduler": sched.state_dict(),
                           "scaler": scaler.state_dict(), "best": best, "history": hist}
        _save(state, out + "_last.pt")
        with open(out + "_history.json", "w") as f:
            json.dump(hist, f, indent=1)
    print("best selection nll", best)


if __name__ == "__main__":
    main()
