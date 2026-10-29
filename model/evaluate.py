"""Evaluate intensity edits against real renders, with gain-only and gain+EQ baselines.

Every test phrase was rendered at 5 dynamic levels. For an edit from level i to level j:
- requested change = median loudness difference between the real renders j and i (pitched frames)
- model:   pitch and tone vector from level i, loudness curve of level i shifted by the requested change
- gain:    level i audio scaled by the requested change
- gain_eq: level i audio with the average spectral change between levels i and j in the model's
           training libraries (a fixed EQ per level step), then scaled to the requested change
Each output is compared with the real level-j render. No-edit reconstructions (i = j) are scored too.

Reference points:
- input:  level i unchanged, compared with level j (doing nothing)
- retake: legato test phrases rendered twice at the middle level (how much two takes differ anyway)

Metrics (all on 16 kHz audio after the per-patch gain):
- mel_dist:       mean absolute difference of log mel spectrograms vs the reference, in dB, on active frames
- loud_change:    median loudness(output) - loudness(level i), dB; compare with requested
- upper_change:   change in brightness vs level i, in dB; compare with the real change (target_upper_change).
                  Brightness = energy above 2 kHz relative to 50 Hz-2 kHz. It doesn't use the pitch track, so
                  real audio (tracked pitch, ~9 cents off) and model output (exact pitch) are measured alike.
                  Model edits are measured against the model's own no-edit output for level i, so the number is
                  the edit alone; model no-edit rows give the reconstruction's brightness offset from the real audio.
- pitch_cents:    median |pitch(output) - pitch(level i)| in cents (model outputs only; baselines don't change pitch)
- mel_dist_to_model_target: model edits only; distance to the model's own no-edit output for level j.
                  Separates the edit from reconstruction error (the baselines start from real audio, so
                  they have no reconstruction error).

Usage:
    python model/evaluate.py runs/A_ni/ckpt_best.pt --patches stradivari guarneri spitfire_1st_desk spitfire_1st_desk_legato
Writes <run>/eval_<split>.csv, <run>/sweep_<split>.csv and prints a summary.
"""
import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torchaudio

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import HOP, SAMPLE_RATE, loudness_db, pitch
from resynth import load_model, resynthesize

EDIT_PAIRS = [(0, 2), (2, 0), (2, 4), (4, 2), (0, 4), (4, 0), (1, 3), (3, 1)]
SWEEP_DB = [-9, -6, -3, 0, 3, 6, 9]
N_MELS = 80
_mel = torchaudio.transforms.MelSpectrogram(SAMPLE_RATE, n_fft=1024, hop_length=HOP, n_mels=N_MELS,
                                            f_min=30.0, f_max=8000.0)


def log_mel(audio):
    """(frames, N_MELS) log mel power in dB."""
    m = _mel(torch.as_tensor(audio, dtype=torch.float32)).T.numpy()
    return 10 * np.log10(m + 1e-10)[: len(audio) // HOP]


def upper_db(audio, n_fft=1024):
    """Per frame: energy above 2 kHz relative to 50 Hz-2 kHz, in dB (higher = brighter)."""
    spec = torch.stft(torch.as_tensor(audio, dtype=torch.float32), n_fft, HOP,
                      window=torch.hann_window(n_fft), return_complex=True).abs().T.numpy() ** 2
    f = np.fft.rfftfreq(n_fft, 1 / SAMPLE_RATE)
    high = spec[:, f >= 2000].sum(1)
    low = spec[:, (f > 50) & (f < 2000)].sum(1)
    return (10 * np.log10((high + 1e-12) / (low + 1e-12)))[: len(audio) // HOP]


def frame_loudness(audio):
    return loudness_db(torch.as_tensor(audio, dtype=torch.float32)).numpy()


def mel_dist(a, b, active):
    ma, mb = log_mel(a), log_mel(b)
    n = min(len(ma), len(mb), len(active))
    m = active[:n]
    return float(np.abs(ma[:n][m] - mb[:n][m]).mean())


def med(x, mask):
    n = min(len(x), len(mask))
    return float(np.median(x[:n][mask[:n]]))


def load_groups(data, split, patches):
    """{(patch, mode, seed): {level or 'repeat': features}}"""
    groups = defaultdict(dict)
    for patch in patches:
        for line in (data / "manifest" / f"{patch}.jsonl").read_text().splitlines():
            r = json.loads(line)
            if r["split"] != split:
                continue
            f = dict(np.load(data / "features" / split / patch / (Path(r["wav"]).stem + ".npz")))
            groups[(patch, r["mode"], r["seed"])]["repeat" if r["repeat"] else r["level"]] = f
    return groups


def eq_curves(data, patches, max_groups=150, seed=0):
    """Average log-mel difference (level j minus level i) per level step j - i, from training renders."""
    groups = load_groups(data, "train", patches)
    keys = sorted(groups)
    rng = np.random.default_rng(seed)
    keys = [keys[k] for k in rng.choice(len(keys), size=min(max_groups, len(keys)), replace=False)]
    sums, counts = defaultdict(lambda: np.zeros(N_MELS)), defaultdict(int)
    skipped = 0
    for key in keys:
        levels = groups[key]
        spectra = {}
        for lv, f in levels.items():
            active = (f["periodicity"] > 0.5) & (f["loudness"] > f["loudness"].max() - 35)
            if not active.any():  # the pitch tracker found no pitched frames (a few low Spitfire phrases)
                skipped += 1
                continue
            m = log_mel(f["audio"])
            n = min(len(m), len(active))
            spectra[lv] = 10 * np.log10(np.mean(10 ** (m[:n][active[:n]] / 10), axis=0) + 1e-10)
        for i in spectra:
            for j in spectra:
                sums[j - i] += spectra[j] - spectra[i]
                counts[j - i] += 1
    print(f"EQ curves: {len(keys)} phrases, skipped {skipped} renders with no pitched frames", flush=True)
    return {d: sums[d] / counts[d] for d in sums}


def apply_eq(audio, curve_db, n_fft=1024, hop=256):
    """Zero-phase EQ: scale each STFT bin by the mel-band curve, interpolated to linear frequency."""
    x = torch.as_tensor(audio, dtype=torch.float32)
    w = torch.hann_window(n_fft)
    spec = torch.stft(x, n_fft, hop, window=w, return_complex=True)
    mel_centers = torchaudio.functional.melscale_fbanks(n_fft // 2 + 1, 30.0, 8000.0, N_MELS, SAMPLE_RATE)
    fb = mel_centers.numpy()  # (bins, mels)
    weights = fb / (fb.sum(1, keepdims=True) + 1e-12)
    gain_db = weights @ curve_db
    gain_db[fb.sum(1) == 0] = curve_db[0]
    spec = spec * torch.as_tensor(10 ** (gain_db / 20), dtype=torch.float32)[:, None]
    return torch.istft(spec, n_fft, hop, window=w, length=len(x)).numpy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("ckpt")
    parser.add_argument("--patches", nargs="+", required=True, help="patches whose test phrases to evaluate")
    parser.add_argument("--split", default="test")
    parser.add_argument("--data", default="data")
    parser.add_argument("--limit", type=int, default=0, help="evaluate only this many phrases (for quick checks)")
    args = parser.parse_args()

    torch.set_num_threads(4)
    data, run = Path(args.data), Path(args.ckpt).parent
    model, step = load_model(args.ckpt)
    train_patches = json.loads((run / "args.json").read_text())["patches"]
    print(f"step {step}; EQ baseline from training patches {train_patches}", flush=True)
    curves = eq_curves(data, train_patches)

    groups = load_groups(data, args.split, args.patches)
    keys = sorted(groups)[: args.limit or None]
    rows, sweep_rows = [], []
    for g, key in enumerate(keys):
        patch, mode, seed = key
        lv = groups[key]
        base = {"step": step, "patch": patch, "trained_on_patch": patch in train_patches, "mode": mode, "seed": seed}
        for i, f in lv.items():
            if i == "repeat":
                continue
            f["active"] = (f["periodicity"] > 0.5) & (f["loudness"] > f["loudness"].max() - 35)
            f["upper"] = upper_db(f["audio"])

        def both_active(a, b):
            n = min(len(a["active"]), len(b["active"]))
            return a["active"][:n] & b["active"][:n]

        def score(method, i, j, out, requested, with_pitch, ref=None):
            src, tgt = lv[i], lv[j]
            active = both_active(src, tgt)
            row = {**base, "method": method, "from": i, "to": j, "requested_db": round(requested, 2),
                   "mel_dist": round(mel_dist(out, tgt["audio"], active), 3),
                   "loud_change": round(med(frame_loudness(out), active) - med(src["loudness"], active), 2),
                   "upper_change": round(med(upper_db(out), active)
                                         - med(src["upper"] if ref is None else upper_db(ref), active), 2),
                   "target_upper_change": round(med(tgt["upper"], active) - med(src["upper"], active), 2)}
            if with_pitch:
                f0_out, per_out = pitch(torch.as_tensor(out, dtype=torch.float32))
                f0_out, per_out = f0_out.numpy(), per_out.numpy()
                n = min(len(f0_out), len(src["f0"]))
                m = active[:n] & (per_out[:n] > 0.5)
                cents = 1200 * np.abs(np.log2(f0_out[:n][m] / src["f0"][:n][m]))
                row["pitch_cents"] = round(float(np.median(cents)), 1) if m.any() else ""
            rows.append(row)

        no_edit = {}
        for i in range(5):
            no_edit[i] = resynthesize(model, lv[i])
            score("model", i, i, no_edit[i], 0.0, True)
        for i, j in EDIT_PAIRS:
            src, tgt = lv[i], lv[j]
            both = both_active(src, tgt)
            requested = med(tgt["loudness"], both) - med(src["loudness"], both)
            score("input", i, j, src["audio"], requested, False)
            edited = resynthesize(model, src, requested)
            score("model", i, j, edited, requested, True, ref=no_edit[i])
            # The edit alone, without reconstruction error: compare with the model's own no-edit output for level j.
            rows[-1]["mel_dist_to_model_target"] = round(mel_dist(edited, no_edit[j], both), 3)
            score("gain", i, j, src["audio"] * 10 ** (requested / 20), requested, False)
            eq = apply_eq(src["audio"], curves[j - i])
            eq_change = med(frame_loudness(eq), both) - med(src["loudness"], both)
            score("gain_eq", i, j, eq * 10 ** ((requested - eq_change) / 20), requested, False)
        if "repeat" in lv:
            rep = lv["repeat"]
            active = lv[2]["active"]
            rows.append({**base, "method": "retake", "from": 2, "to": 2, "requested_db": 0.0,
                         "mel_dist": round(mel_dist(rep["audio"], lv[2]["audio"], active), 3)})
        a = lv[2]["active"]
        sweep_out = {shift: resynthesize(model, lv[2], shift) for shift in SWEEP_DB}
        for shift, out in sweep_out.items():
            # loudness vs the real level-2 audio; brightness vs the model's own unshifted output
            sweep_rows.append({**base, "shift_db": shift,
                               "loud_change": round(med(frame_loudness(out), a) - med(lv[2]["loudness"], a), 2),
                               "upper_change": round(med(upper_db(out), a) - med(upper_db(sweep_out[0]), a), 2)})
        print(f"{g + 1}/{len(keys)} {patch} {mode} {seed}", flush=True)

    out_path = run / f"eval_{args.split}.csv"
    fields = ["step", "patch", "trained_on_patch", "mode", "seed", "method", "from", "to", "requested_db",
              "mel_dist", "mel_dist_to_model_target", "loud_change", "upper_change", "target_upper_change",
              "pitch_cents"]
    with open(out_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    with open(run / f"sweep_{args.split}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(sweep_rows[0]))
        w.writeheader()
        w.writerows(sweep_rows)
    summarize(rows)
    print(f"wrote {out_path}")


def summarize(rows):
    """Medians per patch, mode and method, for no-edit and edits separately.

    mel: mel_dist. edit_only: mel_dist_to_model_target. loud_err: |loud_change - requested_db|.
    upper/step and target/step: brightness change per level step up (upper_change / (to - from)), output vs real.
    For the model, upper/step is the edit alone (measured against its own no-edit output).
    """
    table = defaultdict(lambda: defaultdict(list))
    for r in rows:
        kind = "no_edit" if r["from"] == r["to"] and r["method"] == "model" else "edit"
        if r["method"] == "retake":
            kind = "retake"
        t = table[(r["patch"], r["mode"], kind, r["method"])]
        t["mel"].append(r["mel_dist"])
        if r.get("mel_dist_to_model_target", "") != "":
            t["edit_only"].append(r["mel_dist_to_model_target"])
        if kind == "edit":
            steps = r["to"] - r["from"]
            t["loud_err"].append(abs(r["loud_change"] - r["requested_db"]))
            t["upper"].append(r["upper_change"] / steps)
            t["target"].append(r["target_upper_change"] / steps)
    cols = ["mel", "edit_only", "loud_err", "upper", "target"]
    heads = ["mel", "edit_only", "loud_err", "upper/step", "target/step"]
    print(f"\n{'patch':26s} {'mode':9s} {'kind':8s} {'method':8s} " + " ".join(f"{h:>11s}" for h in heads) + "    n")
    for k in sorted(table):
        t = table[k]
        vals = " ".join(f"{np.median(t[c]):11.2f}" if t[c] else f"{'':11s}" for c in cols)
        print(f"{k[0]:26s} {k[1]:9s} {k[2]:8s} {k[3]:8s} {vals} {len(t['mel']):4d}")

if __name__ == "__main__":
    main()
