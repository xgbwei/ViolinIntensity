"""Check the pitch fed to the model against the written notes, and what the evaluation's frame mask skips.

The synthesizer plays exactly the pitch it is given, so an error here is an error in the output. evaluate.py can't
see it: its pitch score compares the output with the same tracker's reading of the input, on frames where the
tracker is confident.

Frames counted: inside a written note and within 35 dB of the render's loudest frame ("loud frames").
A frame is wrong if its pitch is more than 100 cents (a half step) from every note written near it, allowing
LAG seconds, because Spitfire's legato transitions trail the written note.

Prints, per patch and mode: % of loud frames with wrong pitch, % filled in by interpolation, % the evaluation skips,
% of renders with a wrong stretch of 1 s or longer. Then each model's no-edit distance to the real level-1 render,
on the frames the evaluation scores, on all loud frames, and on loud frames with right and with wrong pitch.

Usage:
    python model/pitch_check.py A=runs/A_ni/eval_upper/ckpt.pt B=runs/B_ni_spitfire/eval_upper/ckpt.pt
"""
import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "kontakt_render"))
sys.path.insert(0, str(ROOT / "model"))
from evaluate import log_mel
from phrases import make_phrase
from resynth import load_model, resynthesize

PATCHES = ["stradivari", "guarneri", "spitfire_1st_desk", "spitfire_1st_desk_legato"]
LAG = 0.4
LONG_RUN = 100  # frames


def note_hz(note):
    return 440 * 2 ** ((note - 69) / 12)


def loud_and_wrong(phrase, f0, loudness):
    t = np.arange(len(f0)) / 100
    in_note = np.zeros(len(f0), bool)
    nearest = np.full(len(f0), np.inf)
    for n in phrase["notes"]:
        in_note |= (t >= n["start"] + 0.05) & (t <= n["end"])
        near = (t >= n["start"] - 0.05) & (t <= n["end"] + LAG)
        nearest[near] = np.minimum(nearest[near], np.abs(1200 * np.log2(f0[near] / note_hz(n["note"]))))
    return in_note & (loudness > loudness.max() - 35), nearest > 100


def active_frames(f):
    return (f["periodicity"] > 0.5) & (f["loudness"] > f["loudness"].max() - 35)


def longest_run(mask):
    best = run = 0
    for v in mask:
        run = run + 1 if v else 0
        best = max(best, run)
    return best


def phrase_of(path):
    parts = path.stem.split("_")
    return parts[0], int(parts[1]), parts[-1] == "repeat"


def tracker_table(data, split):
    table = defaultdict(lambda: defaultdict(list))
    for patch in PATCHES:
        for path in sorted((data / "features" / split / patch).glob("*.npz")):
            mode, seed, repeat = phrase_of(path)
            if repeat:
                continue
            f = np.load(path)
            loud, wrong = loud_and_wrong(make_phrase(seed, mode), f["f0"], f["loudness"])
            if not loud.any():
                continue
            t = table[(patch, mode)]
            t["wrong"].append(wrong[loud].mean())
            t["filled"].append((f["periodicity"][loud] < 0.3).mean())
            t["skipped"].append((~active_frames(f)[loud]).mean())
            t["long"].append(longest_run(loud & wrong) >= LONG_RUN)
    print(f"\n{split}: {'patch':24s} {'mode':9s} {'% wrong':>8s} {'% filled':>9s} {'% skipped':>10s} {'% renders with 1 s+ wrong':>26s}")
    for k in sorted(table, key=lambda k: (PATCHES.index(k[0]), k[1])):
        t = table[k]
        print(f"{'':{len(split) + 2}s}{k[0]:24s} {k[1]:9s} " + " ".join(
            f"{100 * np.mean(t[c]):{w}.1f}" for c, w in [("wrong", 8), ("filled", 9), ("skipped", 10), ("long", 26)]))


def reconstruction_table(data, models):
    rows = defaultdict(lambda: defaultdict(list))
    for patch in PATCHES:
        for path in sorted((data / "features" / "test" / patch).glob("*_L1.npz")):
            mode, seed, _ = phrase_of(path)
            f = dict(np.load(path))
            loud, wrong = loud_and_wrong(make_phrase(seed, mode), f["f0"], f["loudness"])
            active = active_frames(f)
            real = log_mel(f["audio"])
            library = "Spitfire" if "spitfire" in patch else "Stradivari/Guarneri"
            for name, model in models.items():
                diff = np.abs(log_mel(resynthesize(model, f)) - real).mean(1)
                n = min(len(diff), len(loud))
                r = rows[(name, library)]
                r["scored"].append(diff[:n][active[:n]].mean())
                r["all loud"].append(diff[:n][loud[:n]].mean())
                r["loud, right pitch"].append(diff[:n][loud[:n] & ~wrong[:n]].mean())
                if (loud[:n] & wrong[:n]).sum() >= 20:
                    r["loud, wrong pitch"].append(diff[:n][loud[:n] & wrong[:n]].mean())
    print("\nNo-edit distance to the real level-1 render (dB), median over phrases (n)")
    for k in sorted(rows):
        print(f"model {k[0]} on {k[1]}: " + "  ".join(f"{c} {np.median(v):.2f} ({len(v)})" for c, v in rows[k].items()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("models", nargs="+", help="NAME=checkpoint")
    parser.add_argument("--data", default="data")
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(0)
    data = Path(args.data)
    for split in ["test", "train"]:
        tracker_table(data, split)
    reconstruction_table(data, {name: load_model(ckpt)[0] for name, ckpt in (m.split("=") for m in args.models)})


if __name__ == "__main__":
    main()
