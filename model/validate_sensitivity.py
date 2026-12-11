"""Input-gain / calibration sensitivity test on existing DDSP checkpoints.

In extract.py, every training and test library is pre-calibrated by a known per-patch gain so its
loudest level lands at -2 dB. On an unseen recording, that calibration offset is unknown.

This script shifts the input audio by offset_db in [-9, -6, -3, 0, +3, +6, +9] dB, recomputes
loudness and MFCC tone vector exactly as extract.py does, and measures how no-edit reconstruction,
loudness control, and edit brightening degrade on test phrases (level 1 -> level 3) for Models A and B.
Linear baselines (gain, gain+EQ) are scale-invariant (0.0 degradation across offsets).

Usage:
    python model/validate_sensitivity.py
Writes runs/validation/gain_sensitivity.csv and gain_sensitivity_summary.csv.
"""
import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "model"))
from evaluate import frame_loudness, load_groups, med, mel_dist, upper_db
from features import loudness_db, mfcc
from resynth import load_model, resynthesize

PATCHES = ["stradivari", "guarneri", "spitfire_1st_desk", "spitfire_1st_desk_legato"]
OFFSETS = [-9, -6, -3, 0, 3, 6, 9]
CKPTS = {
    "A": ROOT / "runs/A_ni/eval_upper/ckpt.pt",
    "B": ROOT / "runs/B_ni_spitfire/eval_upper/ckpt.pt",
    "B2": ROOT / "runs/B2_ni_spitfire_edit/eval_step37000/ckpt.pt",
}
OUT = ROOT / "runs/validation"


def group_of(patch):
    return "Spitfire" if "spitfire" in patch else "Stradivari/Guarneri"


def shifted_features(feat, offset_db):
    """Scale input audio by offset_db and recompute loudness + MFCC tone vector."""
    if offset_db == 0:
        return feat, feat["audio"]
    scale = 10.0 ** (offset_db / 20.0)
    x = torch.as_tensor(feat["audio"] * scale, dtype=torch.float32)
    ld = loudness_db(x).numpy()
    mf = mfcc(x).numpy()
    per = feat["periodicity"]
    n = min(len(mf), len(per), len(ld))
    active = per[:n] >= 0.5
    if active.sum() < 10:
        active = ld[:n] >= ld[:n].max() - 30
    tone = np.concatenate([mf[:n][active].mean(axis=0), mf[:n][active].std(axis=0)]).astype(np.float32)
    out = dict(feat)
    out["audio"] = x.numpy()
    out["loudness"] = ld.astype(np.float32)
    out["tone"] = tone
    return out, x.numpy()


def main():
    torch.set_num_threads(4)
    torch.manual_seed(0)
    OUT.mkdir(parents=True, exist_ok=True)

    groups = load_groups(ROOT / "data", "test", PATCHES)
    keys = sorted(k for k in groups if 1 in groups[k] and 3 in groups[k])
    models = {name: load_model(path, device="cpu")[0] for name, path in CKPTS.items()}

    # Precompute shifted features once per (phrase, offset)
    cache = {}
    for key in keys:
        src = groups[key][1]
        for off in OFFSETS:
            cache[(key, off)] = shifted_features(src, off)

    rows = []
    for name, model in models.items():
        for key in keys:
            patch, mode, seed = key
            src0, tgt0 = groups[key][1], groups[key][3]
            a1 = (src0["periodicity"] > 0.5) & (src0["loudness"] > src0["loudness"].max() - 35)
            a3 = (tgt0["periodicity"] > 0.5) & (tgt0["loudness"] > tgt0["loudness"].max() - 35)
            n_m = min(len(a1), len(a3))
            both = a1[:n_m] & a3[:n_m]
            requested = med(tgt0["loudness"], both) - med(src0["loudness"], both)

            # Reference no-edit brightness at 0 dB offset
            y_no_0 = resynthesize(model, src0, 0.0, device="cpu")
            base_upper_0 = med(upper_db(y_no_0), both)

            for off in OFFSETS:
                src_off, x_off = cache[(key, off)]
                tgt_off = tgt0["audio"] * (10.0 ** (off / 20.0))

                y_no = resynthesize(model, src_off, 0.0, device="cpu")
                y_ed = resynthesize(model, src_off, requested, device="cpu")

                no_mel = mel_dist(y_no, x_off, both)
                ed_mel = mel_dist(y_ed, tgt_off, both)
                no_ld_err = med(frame_loudness(y_no), both) - med(src_off["loudness"], both)
                ed_ld_change = med(frame_loudness(y_ed), both) - med(src_off["loudness"], both)
                ed_ld_err = abs(ed_ld_change - requested)
                no_upper = med(upper_db(y_no), both)
                ed_upper = med(upper_db(y_ed), both)

                rows.append({
                    "model": name,
                    "group": group_of(patch),
                    "patch": patch,
                    "mode": mode,
                    "seed": seed,
                    "offset_db": off,
                    "requested_db": round(requested, 2),
                    "no_edit_mel": round(no_mel, 3),
                    "edit_mel": round(ed_mel, 3),
                    "no_edit_loud_bias": round(no_ld_err, 2),
                    "edit_loud_err": round(ed_ld_err, 2),
                    "no_edit_bright_drift": round(no_upper - base_upper_0, 2),
                    "edit_bright_change": round(ed_upper - no_upper, 2),
                })

    with open(OUT / "gain_sensitivity.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # Summarize medians per (model, group, offset_db)
    agg = defaultdict(lambda: defaultdict(list))
    for r in rows:
        k = (r["model"], r["group"], r["offset_db"])
        for col in ("no_edit_mel", "edit_mel", "no_edit_loud_bias", "edit_loud_err",
                    "no_edit_bright_drift", "edit_bright_change"):
            agg[k][col].append(r[col])

    sum_rows = []
    for k in sorted(agg):
        d = agg[k]
        sum_rows.append({
            "model": k[0],
            "group": k[1],
            "offset_db": k[2],
            "n": len(d["edit_mel"]),
            "no_edit_mel_p50": round(float(np.median(d["no_edit_mel"])), 2),
            "edit_mel_p50": round(float(np.median(d["edit_mel"])), 2),
            "edit_mel_p90": round(float(np.percentile(d["edit_mel"], 90)), 2),
            "no_edit_loud_bias": round(float(np.median(d["no_edit_loud_bias"])), 2),
            "edit_loud_err_p50": round(float(np.median(d["edit_loud_err"])), 2),
            "no_edit_bright_drift": round(float(np.median(d["no_edit_bright_drift"])), 2),
            "edit_bright_change": round(float(np.median(d["edit_bright_change"])), 2),
        })

    with open(OUT / "gain_sensitivity_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(sum_rows[0]))
        w.writeheader()
        w.writerows(sum_rows)

    print(f"{'model':5s} {'group':20s} {'off':>4s} {'no_mel':>7s} {'ed_mel':>7s} {'ed_p90':>7s} "
          f"{'no_bias':>8s} {'ed_lerr':>8s} {'br_drift':>9s} {'ed_br':>7s}")
    for r in sum_rows:
        print(f"{r['model']:5s} {r['group']:20s} {r['offset_db']:+4d} {r['no_edit_mel_p50']:7.2f} "
              f"{r['edit_mel_p50']:7.2f} {r['edit_mel_p90']:7.2f} {r['no_edit_loud_bias']:+8.2f} "
              f"{r['edit_loud_err_p50']:8.2f} {r['no_edit_bright_drift']:+9.2f} {r['edit_bright_change']:+7.2f}")


if __name__ == "__main__":
    main()
