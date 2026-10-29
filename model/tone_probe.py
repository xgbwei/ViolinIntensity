"""Tone test: does the model's tone follow loudness, and which input carries it?

real:  how much real renders change in brightness per dynamic level (relative to level 2), and within
       one render as frame loudness moves.
model: start from level-2 inputs, swap in one level-4 part at a time (loudness level, tone vector, pitch
       curve, loudness curve), and measure the brightness change against the model's own level-2 output.

Brightness: spectral centroid (Hz) and "upper" = energy above 2 kHz relative to 50 Hz-2 kHz (dB), the
same measure as evaluate.py. Neither uses the pitch track.

Usage:
    python model/tone_probe.py real [train|val|test]
    python model/tone_probe.py model runs/B_ni_spitfire/eval_upper/ckpt.pt test 18
"""
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import HOP, SAMPLE_RATE, load_groups, upper_db
from resynth import load_model, resynthesize

DATA = Path(__file__).resolve().parent.parent / "data"
PATCHES = ["stradivari", "guarneri", "spitfire_1st_desk", "spitfire_1st_desk_legato"]


def tone_measures(audio, n_fft=1024):
    """Per frame: spectral centroid (Hz) and upper (dB)."""
    spec = torch.stft(torch.as_tensor(audio, dtype=torch.float32), n_fft, HOP,
                      window=torch.hann_window(n_fft), return_complex=True).abs().T.numpy() ** 2
    f = np.fft.rfftfreq(n_fft, 1 / SAMPLE_RATE)
    centroid = (spec * f).sum(1) / (spec.sum(1) + 1e-12)
    return centroid[: len(audio) // HOP], upper_db(audio, n_fft)


def active(f):
    return (f["periodicity"] > 0.5) & (f["loudness"] > f["loudness"].max() - 35)


def med(x, m):
    n = min(len(x), len(m))
    return float(np.median(x[:n][m[:n]]))


def real_part(split):
    print(f"\n== real renders ({split}): change relative to level 2, levels 0-4")
    print("   centroid in Hz; upper in dB; slopes in dB of upper per dB of loudness")
    for patch in PATCHES:
        groups = load_groups(DATA, split, [patch])
        by_mode = defaultdict(lambda: defaultdict(list))
        within = defaultdict(list)
        for (_, mode, _), lv in groups.items():
            if not all(l in lv for l in range(5)):
                continue
            m2 = active(lv[2])
            if not m2.any():
                continue
            meas = {l: tone_measures(lv[l]["audio"]) for l in range(5)}
            for l in range(5):
                mask = m2 & active(lv[l])[: len(m2)] if active(lv[l]).any() else m2
                by_mode[mode]["centroid", l].append(med(meas[l][0], mask) - med(meas[2][0], mask))
                by_mode[mode]["upper", l].append(med(meas[l][1], mask) - med(meas[2][1], mask))
                by_mode[mode]["loud", l].append(med(lv[l]["loudness"], mask) - med(lv[2]["loudness"], mask))
            # Within one render: slope of upper against frame loudness.
            upper = meas[2][1]
            n = min(len(upper), len(m2))
            x, y = lv[2]["loudness"][:n][m2[:n]], upper[:n][m2[:n]]
            if x.std() > 1:
                within[mode].append(np.polyfit(x, y, 1)[0])
        for mode, d in sorted(by_mode.items()):
            loud = [np.median(d["loud", l]) for l in range(5)]
            centroid = [np.median(d["centroid", l]) for l in range(5)]
            upper = [np.median(d["upper", l]) for l in range(5)]
            frac = np.mean(np.array(d["upper", 4]) > np.array(d["upper", 0]))
            across = (upper[4] - upper[0]) / (loud[4] - loud[0])
            print(f"{patch:26s} {mode:9s} n={len(d['upper', 0]):3d}  loud {' '.join(f'{v:+5.1f}' for v in loud)}"
                  f" | centroid {' '.join(f'{v:+4.0f}' for v in centroid)} | upper {' '.join(f'{v:+5.2f}' for v in upper)}"
                  f" | L4 brighter than L0: {frac:.0%} | slope across levels {across:+.3f},"
                  f" within render {np.median(within[mode]) if within[mode] else float('nan'):+.3f}")


def model_part(ckpt, split, max_per_patch):
    model, step = load_model(ckpt)
    print(f"\n== model {ckpt} (step {step}), {split} phrases; change vs its own level-2 output")
    results = defaultdict(lambda: defaultdict(list))
    for patch in PATCHES:
        groups = load_groups(DATA, split, [patch])
        keys = sorted(k for k in groups if all(l in groups[k] for l in range(5)))
        keys = keys[:: max(1, len(keys) // max_per_patch)][:max_per_patch]  # spread over modes
        for key in keys:
            lv = groups[key]
            src, tgt = lv[2], lv[4]
            m = active(src) & active(tgt)[: len(active(src))]
            if not m.any():
                continue
            shift = med(tgt["loudness"], m) - med(src["loudness"], m)
            n = len(src["f0"])
            outs = {
                "loudness only": resynthesize(model, src, shift),  # the intensity edit
                "tone vector only": resynthesize(model, {**src, "tone": tgt["tone"]}, 0.0),
                "both": resynthesize(model, {**src, "tone": tgt["tone"]}, shift),
                "L4 pitch curve": resynthesize(model, {**src, "f0": tgt["f0"][:n], "tone": tgt["tone"]}, shift),
                "L4 loudness curve": resynthesize(model, {**src, "loudness": tgt["loudness"][:n], "tone": tgt["tone"]}, 0.0),
                "recon L4": resynthesize(model, tgt, 0.0),
            }
            base = [med(v, m) for v in tone_measures(resynthesize(model, src, 0.0))]
            real2 = [med(v, m) for v in tone_measures(src["audio"])]
            real4 = [med(v, m) for v in tone_measures(tgt["audio"])]
            group = "spitfire" if "spitfire" in patch else "e-instr"
            results[group]["real L4 - real L2", "centroid"].append(real4[0] - real2[0])
            results[group]["real L4 - real L2", "upper"].append(real4[1] - real2[1])
            for name, out in outs.items():
                centroid, upper = (med(v, m) for v in tone_measures(out))
                results[group][name, "centroid"].append(centroid - base[0])
                results[group][name, "upper"].append(upper - base[1])
    for group, d in results.items():
        print(f"  {group}: median change (n={len(d['both', 'upper'])})")
        for name in ["real L4 - real L2", "loudness only", "tone vector only", "both", "L4 pitch curve",
                     "L4 loudness curve", "recon L4"]:
            centroid, upper = np.array(d[name, "centroid"]), np.array(d[name, "upper"])
            print(f"    {name:18s} centroid {np.median(centroid):+5.0f} Hz   upper {np.median(upper):+5.2f} dB"
                  f"   brighter in {np.mean(upper > 0):.0%}")


if __name__ == "__main__":
    torch.set_num_threads(8)
    if sys.argv[1] == "real":
        real_part(sys.argv[2] if len(sys.argv) > 2 else "train")
    else:
        model_part(sys.argv[2], sys.argv[3], int(sys.argv[4]))
