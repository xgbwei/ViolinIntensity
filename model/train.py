"""Train the DDSP model on rendered phrases with swapped dynamic levels.

Each training example takes one phrase rendered at two dynamic levels i and j (i may equal j):
the tone vector comes from level i, pitch and loudness from level j, and the target is
level j's audio. Because the tone vector can come from a different level than the target, it
can't carry intensity, so intensity has to come from the loudness input. That is what makes
the intensity edit (changing the loudness curve) work.

--edit-inputs P: with probability P, an example instead takes pitch, loudness and tone vector all
from level i, with the loudness curve shifted by the median loudness difference between levels j
and i, and the target is still level j's audio. These are the same inputs the intensity edit gives
the model. Without them, the model learned to read each level's tone from the fine shape of its
loudness curve (which differs between sample layers) instead of from how loud it is, so an edit
that only shifts the curve kept the original tone. With P = 1, i equals j in about 1 in 5 examples.

Usage:
    python model/train.py --name A_ni --patches stradivari guarneri
    python model/train.py --name B_ni_spitfire --patches stradivari guarneri spitfire_1st_desk spitfire_1st_desk_legato
    python model/train.py --name B2_edit_inputs --edit-inputs 1.0 --steps 60000 --patches ...
Writes runs/<name>/log.csv, ckpt_latest.pt and ckpt_best.pt (lowest validation loss).
"""
import argparse
import csv
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ddsp import DDSP, HOP, spectral_loss


def load_groups(data, split, patches):
    """{(patch, mode, seed): {level: features}} for non-repeat renders."""
    groups = defaultdict(dict)
    for patch in patches:
        for line in (data / "manifest" / f"{patch}.jsonl").read_text().splitlines():
            r = json.loads(line)
            if r["split"] != split or r["repeat"]:
                continue
            f = np.load(data / "features" / split / patch / (Path(r["wav"]).stem + ".npz"))
            features = {k: f[k] for k in ("audio", "f0", "loudness", "tone")}
            # Frames used for the level difference, as in evaluate.py: clearly pitched and within 35 dB of the peak.
            features["active"] = (f["periodicity"] > 0.5) & (f["loudness"] > f["loudness"].max() - 35)
            groups[(patch, r["mode"], r["seed"])][r["level"]] = features
    return groups


def level_shift(src, tgt):
    """Median loudness of tgt minus src over frames active in both (all frames if none are)."""
    n = min(len(src["loudness"]), len(tgt["loudness"]))
    both = src["active"][:n] & tgt["active"][:n]
    if not both.any():
        both = np.ones(n, dtype=bool)
    return float(np.median(tgt["loudness"][:n][both]) - np.median(src["loudness"][:n][both]))


def make_batch(groups, keys, batch, frames, rng, device, edit_inputs=0.0):
    f0s, lds, tones, targets = [], [], [], []
    for _ in range(batch):
        levels = groups[keys[rng.randrange(len(keys))]]
        j = rng.choice(list(levels))
        i = rng.choice(list(levels))
        tgt = levels[j]
        if edit_inputs and rng.random() < edit_inputs:
            src, shift = levels[i], level_shift(levels[i], tgt)
        else:
            src, shift = tgt, 0.0
        n = min(len(src["f0"]), len(src["loudness"]), len(tgt["audio"]) // HOP)
        s = rng.randrange(max(1, n - frames))
        f0s.append(src["f0"][s:s + frames])
        lds.append(src["loudness"][s:s + frames] + shift)
        targets.append(tgt["audio"][s * HOP:(s + frames) * HOP])
        tones.append(levels[i]["tone"])
    as_t = lambda xs: torch.as_tensor(np.stack(xs), device=device)
    return as_t(f0s), as_t(lds), as_t(tones), as_t(targets)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--patches", nargs="+", required=True)
    parser.add_argument("--data", default="data")
    parser.add_argument("--runs", default="runs")
    parser.add_argument("--steps", type=int, default=300000)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--seconds", type=float, default=3.0)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=1000, help="steps between validation, logging and checkpoints")
    parser.add_argument("--edit-inputs", type=float, default=0.0,
                        help="fraction of examples with the edit's inputs (pitch and shifted loudness from level i)")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    device = torch.device(args.device)
    data, run = Path(args.data), Path(args.runs) / args.name
    run.mkdir(parents=True, exist_ok=True)
    (run / "args.json").write_text(json.dumps(vars(args), indent=1))

    train = load_groups(data, "train", args.patches)
    val = load_groups(data, "val", args.patches)
    keys, val_keys = sorted(train), sorted(val)
    frames = int(args.seconds * 100)
    lds = np.concatenate([lv["loudness"] for g in train.values() for lv in g.values()])
    tones = np.stack([lv["tone"] for g in train.values() for lv in g.values()])
    print(f"{len(keys)} training phrases, {len(val_keys)} validation phrases, "
          f"{len(lds) / 100 / 60:.0f} min of training audio", flush=True)

    model = DDSP(tone_dim=tones.shape[1]).to(device)
    model.set_stats(float(lds.mean()), float(lds.std()), tones.mean(0), tones.std(0) + 1e-6)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: max(0.98 ** (s / 1000), 0.1))
    start = 0
    if (run / "ckpt_latest.pt").exists():
        ck = torch.load(run / "ckpt_latest.pt", map_location=device)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        start = ck["step"]
        print(f"resumed at step {start}", flush=True)

    val_rng = random.Random(1234)
    val_batches = [make_batch(val, val_keys, args.batch, frames, val_rng, device, args.edit_inputs)
                   for _ in range(8)]
    best = float("inf")
    log_path = run / "log.csv"
    new_log = not log_path.exists()
    with open(log_path, "a", newline="") as f:
        log = csv.writer(f)
        if new_log:
            log.writerow(["step", "train_loss", "val_loss", "lr", "sec_per_step"])
        t0, losses = time.time(), []
        for step in range(start + 1, args.steps + 1):
            f0, ld, tone, target = make_batch(train, keys, args.batch, frames, rng, device, args.edit_inputs)
            loss = spectral_loss(model(f0, ld, tone), target)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            opt.step()
            sched.step()
            losses.append(loss.item())
            if step % args.log_every == 0:
                model.eval()
                with torch.no_grad():
                    val_loss = float(np.mean([spectral_loss(model(*b[:3]), b[3]).item() for b in val_batches]))
                model.train()
                sec = (time.time() - t0) / args.log_every
                log.writerow([step, round(float(np.mean(losses)), 4), round(val_loss, 4),
                              f"{sched.get_last_lr()[0]:.2e}", round(sec, 3)])
                f.flush()
                print(f"step {step}: train {np.mean(losses):.3f}  val {val_loss:.3f}  {sec:.3f} s/step", flush=True)
                ck = {"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                      "step": step, "args": vars(args)}
                torch.save(ck, run / "ckpt_latest.pt")
                if val_loss < best:
                    best = val_loss
                    torch.save(ck, run / "ckpt_best.pt")
                t0, losses = time.time(), []


if __name__ == "__main__":
    main()
