"""Pitch-tracker vs. synthesizer isolation test on all 54 test phrases (level 1 -> level 3).

Compares three pitch inputs fed to the already-trained DDSP models (no retraining):
  1. crepe_tiny: the original pipeline's pitch input (CREPE tiny + linear interpolation)
  2. crepe_full: CREPE full model (run on MPS, cached in runs/validation/crepe_full_test_L1/)
  3. midi_oracle: exact written note frequency from phrases.py (zero tracker error, no vibrato)

Measures:
  - Honest pitch reliability against written MIDI notes on ALL loud frames (no confidence skipping):
    % frames > 100 cents off, % renders with >= 1.0 s continuous wrong pitch, worst wrong stretch (s).
  - Whether cleaner pitch fixes no-edit timbre reconstruction (mel_dist on all loud frames, and on
    frames where crepe_tiny was wrong vs. right) and level 1 -> level 3 edits.

Usage:
    python model/validate_pitch_isolation.py [--device mps]
Writes runs/validation/pitch_tracker_comparison.csv and pitch_isolation_models.csv.
"""
import argparse
import csv
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torchcrepe

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "kontakt_render"))
sys.path.insert(0, str(ROOT / "model"))
from evaluate import load_groups, log_mel, med, mel_dist, upper_db
from extract import fill_unpitched
from features import HOP, SAMPLE_RATE
from phrases import make_phrase
from pitch_check import longest_run, loud_and_wrong, note_hz
from resynth import load_model, resynthesize

PATCHES = ["stradivari", "guarneri", "spitfire_1st_desk", "spitfire_1st_desk_legato"]
CKPTS = {
    "A": ROOT / "runs/A_ni/eval_upper/ckpt.pt",
    "B": ROOT / "runs/B_ni_spitfire/eval_upper/ckpt.pt",
}
OUT = ROOT / "runs/validation"


def group_of(patch):
    return "Spitfire" if "spitfire" in patch else "Stradivari/Guarneri"


def midi_f0_curve(phrase, n_frames):
    """Step-wise written MIDI frequency (Hz) at 100 fps; gaps hold nearest note."""
    t = np.arange(n_frames) / 100.0
    f0 = np.full(n_frames, np.nan, dtype=np.float32)
    for n in phrase["notes"]:
        m = (t >= n["start"]) & (t <= n["end"])
        f0[m] = note_hz(n["note"])
    valid = ~np.isnan(f0)
    if valid.any():
        idx = np.arange(n_frames)
        f0 = np.interp(idx, idx[valid], f0[valid]).astype(np.float32)
    else:
        f0[:] = 440.0
    return f0


def get_crepe_full(audio, cache_path, device):
    if cache_path.exists():
        d = np.load(cache_path)
        return d["f0"], d["periodicity"]
    x = torch.as_tensor(audio, dtype=torch.float32)
    f0, per = torchcrepe.predict(
        x[None], SAMPLE_RATE, hop_length=HOP, fmin=150.0, fmax=2500.0, model="full",
        return_periodicity=True, batch_size=512, device=device,
    )
    n = len(audio) // HOP
    f0_np = f0[0, :n].cpu().numpy().astype(np.float32)
    per_np = per[0, :n].cpu().numpy().astype(np.float32)
    f0_filled = fill_unpitched(f0_np, per_np, threshold=0.3).astype(np.float32)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache_path, f0=f0_filled, f0_raw=f0_np, periodicity=per_np)
    return f0_filled, per_np


def write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    args = parser.parse_args()

    torch.set_num_threads(4)
    torch.manual_seed(0)
    OUT.mkdir(parents=True, exist_ok=True)
    cache_dir = OUT / "crepe_full_test_L1"

    groups = load_groups(ROOT / "data", "test", PATCHES)
    keys = sorted(k for k in groups if 1 in groups[k] and 3 in groups[k])
    models = {name: load_model(path, device="cpu")[0] for name, path in CKPTS.items()}

    tracker_agg = defaultdict(lambda: defaultdict(list))
    iso_rows = []

    t0 = time.time()
    for idx, key in enumerate(keys, 1):
        patch, mode, seed = key
        src, tgt = groups[key][1], groups[key][3]
        phrase = make_phrase(seed, mode)
        cache_path = cache_dir / f"{patch}_{mode}_{seed}_L1.npz"
        f0_full, per_full = get_crepe_full(src["audio"], cache_path, args.device)
        f0_midi = midi_f0_curve(phrase, len(src["f0"]))

        # Pitch audit vs written MIDI on ALL loud frames
        loud_t, wrong_t = loud_and_wrong(phrase, src["f0"], src["loudness"])
        n_f = min(len(f0_full), len(src["loudness"]))
        loud_f, wrong_f = loud_and_wrong(phrase, f0_full[:n_f], src["loudness"][:n_f])

        for tracker_name, loud, wrong, per in [
            ("crepe_tiny", loud_t, wrong_t, src["periodicity"]),
            ("crepe_full", loud_f, wrong_f, per_full[:n_f]),
        ]:
            t = tracker_agg[(patch, mode, tracker_name)]
            t["wrong_pct"].append(100.0 * float(wrong[loud].mean()))
            t["skipped_pct"].append(100.0 * float((per[:len(loud)][loud] <= 0.5).mean()))
            run_s = longest_run(loud & wrong) / 100.0
            t["has_1s_wrong"].append(100.0 if run_s >= 1.0 else 0.0)
            t["max_wrong_s"].append(run_s)

        # Inference isolation on Models A and B
        a1 = (src["periodicity"] > 0.5) & (src["loudness"] > src["loudness"].max() - 35)
        a3 = (tgt["periodicity"] > 0.5) & (tgt["loudness"] > tgt["loudness"].max() - 35)
        n_b = min(len(a1), len(a3))
        both = a1[:n_b] & a3[:n_b]
        requested = med(tgt["loudness"], both) - med(src["loudness"], both)

        real_l1_mel = log_mel(src["audio"])
        real_l3_mel = log_mel(tgt["audio"])

        for m_name, model in models.items():
            for cond, f0_in in [
                ("crepe_tiny", src["f0"]),
                ("crepe_full", f0_full),
                ("midi_oracle", f0_midi),
            ]:
                n_in = min(len(f0_in), len(src["loudness"]))
                feat_in = {**src, "f0": f0_in[:n_in], "loudness": src["loudness"][:n_in]}
                y_no = resynthesize(model, feat_in, 0.0, device="cpu")
                y_ed = resynthesize(model, feat_in, requested, device="cpu")

                diff_no = np.abs(log_mel(y_no) - real_l1_mel[: len(log_mel(y_no))]).mean(1)
                n_d = min(len(diff_no), len(loud_t))
                ld_m = loud_t[:n_d]
                wr_m = wrong_t[:n_d]

                ed_mel_all = mel_dist(y_ed, tgt["audio"], loud_t)
                ed_mel_conf = mel_dist(y_ed, tgt["audio"], both)
                br_change = med(upper_db(y_ed), loud_t) - med(upper_db(y_no), loud_t)

                row = {
                    "model": m_name,
                    "group": group_of(patch),
                    "patch": patch,
                    "mode": mode,
                    "seed": seed,
                    "pitch_source": cond,
                    "no_edit_mel_all_loud": round(float(diff_no[:n_d][ld_m].mean()), 3),
                    "no_edit_mel_tiny_right": round(float(diff_no[:n_d][ld_m & ~wr_m].mean()), 3),
                    "no_edit_mel_tiny_wrong": (
                        round(float(diff_no[:n_d][ld_m & wr_m].mean()), 3)
                        if (ld_m & wr_m).sum() >= 20 else ""
                    ),
                    "edit_mel_all_loud": round(ed_mel_all, 3),
                    "edit_mel_confident": round(ed_mel_conf, 3),
                    "edit_bright_change": round(br_change, 3),
                }
                iso_rows.append(row)

        if idx % 10 == 0 or idx == len(keys):
            print(f"{idx}/{len(keys)} phrases processed ({time.time() - t0:.1f}s)", flush=True)

    # Summarize tracker comparison
    tracker_rows = []
    for (patch, mode, tr), d in sorted(tracker_agg.items(), key=lambda x: (PATCHES.index(x[0][0]), x[0][1], x[0][2])):
        tracker_rows.append({
            "patch": patch,
            "group": group_of(patch),
            "mode": mode,
            "tracker": tr,
            "n_phrases": len(d["wrong_pct"]),
            "wrong_loud_frames_pct": round(float(np.mean(d["wrong_pct"])), 2),
            "skipped_by_conf_pct": round(float(np.mean(d["skipped_pct"])), 2),
            "renders_with_1s_wrong_pct": round(float(np.mean(d["has_1s_wrong"])), 1),
            "worst_wrong_stretch_s": round(float(np.max(d["max_wrong_s"])), 2),
        })

    # Summarize model isolation
    iso_agg = defaultdict(lambda: defaultdict(list))
    for r in iso_rows:
        k = (r["model"], r["group"], r["pitch_source"])
        for col in ("no_edit_mel_all_loud", "no_edit_mel_tiny_right", "edit_mel_all_loud",
                    "edit_mel_confident", "edit_bright_change"):
            iso_agg[k][col].append(r[col])
        if r["no_edit_mel_tiny_wrong"] != "":
            iso_agg[k]["no_edit_mel_tiny_wrong"].append(r["no_edit_mel_tiny_wrong"])

    iso_sum = []
    for k in sorted(iso_agg):
        d = iso_agg[k]
        iso_sum.append({
            "model": k[0],
            "group": k[1],
            "pitch_source": k[2],
            "n_phrases": len(d["no_edit_mel_all_loud"]),
            "no_edit_all_loud_p50": round(float(np.median(d["no_edit_mel_all_loud"])), 2),
            "no_edit_all_loud_p90": round(float(np.percentile(d["no_edit_mel_all_loud"], 90)), 2),
            "no_edit_tiny_right_p50": round(float(np.median(d["no_edit_mel_tiny_right"])), 2),
            "no_edit_tiny_wrong_p50": (
                round(float(np.median(d["no_edit_mel_tiny_wrong"])), 2)
                if d["no_edit_mel_tiny_wrong"] else ""
            ),
            "n_with_wrong_stretch": len(d["no_edit_mel_tiny_wrong"]),
            "edit_all_loud_p50": round(float(np.median(d["edit_mel_all_loud"])), 2),
            "edit_bright_p50": round(float(np.median(d["edit_bright_change"])), 2),
        })

    write_csv(OUT / "pitch_tracker_comparison.csv", tracker_rows)
    write_csv(OUT / "pitch_isolation_raw.csv", iso_rows)
    write_csv(OUT / "pitch_isolation_summary.csv", iso_sum)

    print("\n=== Pitch tracker comparison vs written MIDI (all loud frames, test L1) ===")
    print(f"{'patch':25s} {'mode':9s} {'tracker':11s} {'wrong%':>7s} {'skip%':>6s} {'1s+%':>6s} {'max_s':>6s}")
    for r in tracker_rows:
        print(f"{r['patch']:25s} {r['mode']:9s} {r['tracker']:11s} {r['wrong_loud_frames_pct']:7.2f} "
              f"{r['skipped_by_conf_pct']:6.1f} {r['renders_with_1s_wrong_pct']:6.1f} {r['worst_wrong_stretch_s']:6.2f}")

    print("\n=== Pitch isolation: does cleaner pitch fix timbre error? ===")
    print(f"{'model':5s} {'group':20s} {'pitch_source':12s} {'no_all':>7s} {'no_p90':>7s} "
          f"{'on_right':>8s} {'on_wrong':>8s} {'ed_all':>7s} {'ed_br':>6s}")
    for r in iso_sum:
        w = f"{r['no_edit_tiny_wrong_p50']:8.2f}" if r["no_edit_tiny_wrong_p50"] != "" else f"{'':8s}"
        print(f"{r['model']:5s} {r['group']:20s} {r['pitch_source']:12s} {r['no_edit_all_loud_p50']:7.2f} "
              f"{r['no_edit_all_loud_p90']:7.2f} {r['no_edit_tiny_right_p50']:8.2f} {w} "
              f"{r['edit_all_loud_p50']:7.2f} {r['edit_bright_p50']:+6.2f}")


if __name__ == "__main__":
    main()
