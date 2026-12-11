"""Reliability, tail-risk, playing-mode, bandwidth-ceiling, and envelope diagnostics on test data.

Does not retrain models. Reads the milestone evaluation CSVs in runs/ plus the 48 kHz test audio
and pre-extracted features, and writes summary CSVs and JSON into runs/validation/.

Usage:
    python model/validate_reliability.py
"""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "model"))
from features import HOP, SAMPLE_RATE

RUNS = {
    "A": ROOT / "runs/A_ni/eval_upper",
    "A2": ROOT / "runs/A2_ni_edit/eval_step30000",
    "B": ROOT / "runs/B_ni_spitfire/eval_upper",
    "B2": ROOT / "runs/B2_ni_spitfire_edit/eval_step37000",
}
PATCHES = ["stradivari", "guarneri", "spitfire_1st_desk", "spitfire_1st_desk_legato"]
OUT = ROOT / "runs/validation"


def group_of(patch):
    return "Spitfire" if "spitfire" in patch else "Stradivari/Guarneri"


def read_csv(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def analyze_eval_reliability():
    """Win rates, tail errors (p90/max), direction reliability, and per-mode / up-vs-down breakdowns."""
    ev = {k: read_csv(p / "eval_test.csv") for k, p in RUNS.items()}

    # Build lookup of baseline mel_dist per (patch, mode, seed, from, to) from A's eval_test.csv
    # (gain is identical across runs; gain_eq in each run uses that run's training patches' EQ)
    summary_rows = []
    mode_rows = []
    dir_rows = []

    for model_name, rows in ev.items():
        by_key = defaultdict(dict)
        for r in rows:
            if r["from"] == r["to"]:
                continue
            k = (r["patch"], r["mode"], r["seed"], int(r["from"]), int(r["to"]))
            by_key[k][r["method"]] = r

        # Group edits by (library_group, mode_filter)
        for g_name in ["Stradivari/Guarneri", "Spitfire"]:
            g_keys = [k for k in by_key if group_of(k[0]) == g_name]
            for method in ["model", "gain", "gain_eq", "input"]:
                if model_name != "A" and method in ("gain", "input"):
                    continue
                if model_name not in ("A", "B") and method == "gain_eq":
                    continue
                mels, loud_errs, upper_steps, target_steps = [], [], [], []
                win_gain, win_eq = [], []
                up_correct, down_correct = [], []
                for k in g_keys:
                    r = by_key[k][method]
                    steps = k[4] - k[3]
                    m = float(r["mel_dist"])
                    le = abs(float(r["loud_change"]) - float(r["requested_db"]))
                    uc = float(r["upper_change"])
                    tc = float(r["target_upper_change"])
                    mels.append(m)
                    loud_errs.append(le)
                    upper_steps.append(uc / steps)
                    target_steps.append(tc / steps)
                    win_gain.append(m < float(by_key[k]["gain"]["mel_dist"]))
                    win_eq.append(m < float(by_key[k]["gain_eq"]["mel_dist"]))
                    if steps > 0:
                        up_correct.append(uc > 0)
                    else:
                        down_correct.append(uc < 0)

                label = f"Model {model_name}" if method == "model" else (
                    f"Gain+EQ ({model_name} train)" if method == "gain_eq" else method
                )
                summary_rows.append({
                    "label": label,
                    "group": g_name,
                    "n_edits": len(mels),
                    "mel_p50": round(float(np.median(mels)), 2),
                    "mel_p90": round(float(np.percentile(mels, 90)), 2),
                    "mel_max": round(float(np.max(mels)), 2),
                    "win_vs_gain_pct": round(100.0 * float(np.mean(win_gain)), 1),
                    "win_vs_eq_pct": round(100.0 * float(np.mean(win_eq)), 1),
                    "loud_err_p50": round(float(np.median(loud_errs)), 2),
                    "loud_err_p90": round(float(np.percentile(loud_errs, 90)), 2),
                    "loud_within_1db_pct": round(100.0 * float(np.mean(np.array(loud_errs) <= 1.0)), 1),
                    "loud_within_2db_pct": round(100.0 * float(np.mean(np.array(loud_errs) <= 2.0)), 1),
                    "bright_step_p50": round(float(np.median(upper_steps)), 3),
                    "real_bright_step_p50": round(float(np.median(target_steps)), 3),
                    "up_brightens_pct": round(100.0 * float(np.mean(up_correct)), 1),
                    "down_darkens_pct": round(100.0 * float(np.mean(down_correct)), 1),
                })

            # Per-mode breakdown for model B and A and gain/gain_eq
            if model_name in ("A", "B"):
                for mode in ("separate", "bowed", "fingered"):
                    m_keys = [k for k in g_keys if k[1] == mode]
                    if not m_keys:
                        continue
                    for method in (["model", "gain", "gain_eq"] if model_name == "B" else ["model"]):
                        mels = [float(by_key[k][method]["mel_dist"]) for k in m_keys]
                        les = [abs(float(by_key[k][method]["loud_change"]) - float(by_key[k][method]["requested_db"]))
                               for k in m_keys]
                        usteps = [float(by_key[k][method]["upper_change"]) / (k[4] - k[3]) for k in m_keys]
                        tsteps = [float(by_key[k][method]["target_upper_change"]) / (k[4] - k[3]) for k in m_keys]
                        wins = [float(by_key[k][method]["mel_dist"]) < float(by_key[k]["gain"]["mel_dist"])
                                for k in m_keys]
                        up_ok = [float(by_key[k][method]["upper_change"]) > 0 for k in m_keys if k[4] > k[3]]
                        mode_rows.append({
                            "label": f"Model {model_name}" if method == "model" else method,
                            "group": g_name,
                            "mode": mode,
                            "n_edits": len(mels),
                            "mel_p50": round(float(np.median(mels)), 2),
                            "mel_p90": round(float(np.percentile(mels, 90)), 2),
                            "win_vs_gain_pct": round(100.0 * float(np.mean(wins)), 1),
                            "loud_err_p50": round(float(np.median(les)), 2),
                            "loud_err_p90": round(float(np.percentile(les, 90)), 2),
                            "bright_step_p50": round(float(np.median(usteps)), 3),
                            "real_bright_step_p50": round(float(np.median(tsteps)), 3),
                            "up_brightens_pct": round(100.0 * float(np.mean(up_ok)), 1),
                        })

            # Upward vs downward asymmetry for models A, B, B2
            if model_name in ("A", "B", "B2"):
                for direction, cond in [("up", lambda k: k[4] > k[3]), ("down", lambda k: k[4] < k[3])]:
                    d_keys = [k for k in g_keys if cond(k)]
                    mels = [float(by_key[k]["model"]["mel_dist"]) for k in d_keys]
                    les = [abs(float(by_key[k]["model"]["loud_change"]) - float(by_key[k]["model"]["requested_db"]))
                           for k in d_keys]
                    usteps = [float(by_key[k]["model"]["upper_change"]) / (k[4] - k[3]) for k in d_keys]
                    dir_rows.append({
                        "model": model_name,
                        "group": g_name,
                        "direction": direction,
                        "n_edits": len(d_keys),
                        "mel_p50": round(float(np.median(mels)), 2),
                        "mel_p90": round(float(np.percentile(mels, 90)), 2),
                        "loud_err_p50": round(float(np.median(les)), 2),
                        "bright_step_p50": round(float(np.median(usteps)), 3),
                    })

    return summary_rows, mode_rows, dir_rows


def analyze_bandwidth_and_envelope():
    """Compare 48 kHz vs 16 kHz dynamic tone shifts, and measure amplitude-envelope changes across levels."""
    data = ROOT / "data"
    band_rows = []
    env_rows = []

    for patch in PATCHES:
        groups = defaultdict(dict)
        for line in (data / "manifest" / f"{patch}.jsonl").read_text().splitlines():
            r = json.loads(line)
            if r["split"] != "test" or r["repeat"]:
                continue
            groups[(r["mode"], r["seed"])][r["level"]] = r

        by_mode = defaultdict(lambda: defaultdict(list))
        for (mode, seed), levels in sorted(groups.items()):
            if not all(lv in levels for lv in range(5)):
                continue
            # Load active mask from 16 kHz features (100 fps)
            feats = {}
            for lv in (0, 2, 4):
                stem = Path(levels[lv]["wav"]).stem
                f = np.load(data / "features" / "test" / patch / f"{stem}.npz")
                feats[lv] = f
            active0 = (feats[0]["periodicity"] > 0.5) & (feats[0]["loudness"] > feats[0]["loudness"].max() - 35)
            active4 = (feats[4]["periodicity"] > 0.5) & (feats[4]["loudness"] > feats[4]["loudness"].max() - 35)
            n_m = min(len(active0), len(active4))
            mask = active0[:n_m] & active4[:n_m]
            if mask.sum() < 20:
                continue

            # Measure 48 kHz band ratios for L0 and L4 on the same 10 ms hop (480 samples at 48 kHz)
            band_vals = {}
            for lv in (0, 4):
                stem = Path(levels[lv]["wav"]).stem
                wav_path = data / "audio" / "test" / patch / f"{stem}.wav"
                audio, sr = sf.read(wav_path, always_2d=True, dtype="float32")
                mono = torch.as_tensor(audio.mean(axis=1), dtype=torch.float32)
                hop_48 = sr // 100  # 480 samples = 10 ms, aligned with 100 fps mask
                n_fft = 2048
                spec = torch.stft(mono, n_fft, hop_48, window=torch.hann_window(n_fft),
                                  return_complex=True).abs().T.numpy() ** 2
                freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
                low = spec[:, (freqs > 50) & (freqs < 2000)].sum(1)
                mid_hi = spec[:, (freqs >= 2000) & (freqs < 8000)].sum(1)
                ultra_hi = spec[:, (freqs >= 8000) & (freqs < 20000)].sum(1)
                all_hi = spec[:, (freqs >= 2000) & (freqs < 20000)].sum(1)
                nf = min(len(low), len(mask))
                m = mask[:nf]
                band_vals[lv] = {
                    "b_2_8": float(np.median(10 * np.log10((mid_hi[:nf][m] + 1e-12) / (low[:nf][m] + 1e-12)))),
                    "b_8_20": float(np.median(10 * np.log10((ultra_hi[:nf][m] + 1e-12) / (low[:nf][m] + 1e-12)))),
                    "b_2_20": float(np.median(10 * np.log10((all_hi[:nf][m] + 1e-12) / (low[:nf][m] + 1e-12)))),
                    "ultra_share_of_total": float(np.median(10 * np.log10((ultra_hi[:nf][m] + 1e-12) / (low[:nf][m] + all_hi[:nf][m] + 1e-12)))),
                }

                # Amplitude envelope dynamics: frame-to-frame |dL/dt| and loudness spread (p90 - p10) on active frames
                ld = feats[lv]["loudness"][:nf][m]
                dld = np.abs(np.diff(feats[lv]["loudness"][:nf]))[m[:-1]]
                band_vals[lv]["ld_spread"] = float(np.percentile(ld, 90) - np.percentile(ld, 10))
                band_vals[lv]["ld_slope_p90"] = float(np.percentile(dld, 90))
                band_vals[lv]["ld_med"] = float(np.median(ld))

            by_mode[mode]["d_2_8"].append(band_vals[4]["b_2_8"] - band_vals[0]["b_2_8"])
            by_mode[mode]["d_8_20"].append(band_vals[4]["b_8_20"] - band_vals[0]["b_8_20"])
            by_mode[mode]["d_2_20"].append(band_vals[4]["b_2_20"] - band_vals[0]["b_2_20"])
            by_mode[mode]["ultra_level_db"].append(band_vals[4]["ultra_share_of_total"])
            by_mode[mode]["d_ld"].append(band_vals[4]["ld_med"] - band_vals[0]["ld_med"])
            by_mode[mode]["d_spread"].append(band_vals[4]["ld_spread"] - band_vals[0]["ld_spread"])
            by_mode[mode]["d_slope_p90"].append(band_vals[4]["ld_slope_p90"] - band_vals[0]["ld_slope_p90"])

        for mode, d in sorted(by_mode.items()):
            band_rows.append({
                "patch": patch,
                "group": group_of(patch),
                "mode": mode,
                "n_phrases": len(d["d_2_8"]),
                "loud_L4_minus_L0_db": round(float(np.median(d["d_ld"])), 2),
                "shift_2_8kHz_db": round(float(np.median(d["d_2_8"])), 2),
                "shift_8_20kHz_db": round(float(np.median(d["d_8_20"])), 2),
                "shift_2_20kHz_db": round(float(np.median(d["d_2_20"])), 2),
                "ultra_energy_rel_total_db": round(float(np.median(d["ultra_level_db"])), 1),
            })
            env_rows.append({
                "patch": patch,
                "group": group_of(patch),
                "mode": mode,
                "n_phrases": len(d["d_spread"]),
                "delta_ld_spread_p90_p10_db": round(float(np.median(d["d_spread"])), 2),
                "delta_attack_slope_p90_db_per_10ms": round(float(np.median(d["d_slope_p90"])), 3),
            })

    return band_rows, env_rows


def write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def print_table(title, rows):
    print(f"\n=== {title} ===")
    if not rows:
        return
    cols = list(rows[0].keys())
    widths = {c: max(len(c), max(len(str(r[c])) for r in rows)) for c in cols}
    print("  ".join(f"{c:{widths[c]}s}" for c in cols))
    for r in rows:
        print("  ".join(f"{str(r[c]):{widths[c]}s}" for c in cols))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    summary_rows, mode_rows, dir_rows = analyze_eval_reliability()
    band_rows, env_rows = analyze_bandwidth_and_envelope()

    write_csv(OUT / "reliability_summary.csv", summary_rows)
    write_csv(OUT / "reliability_by_mode.csv", mode_rows)
    write_csv(OUT / "reliability_direction.csv", dir_rows)
    write_csv(OUT / "bandwidth_48k_vs_16k.csv", band_rows)
    write_csv(OUT / "envelope_change.csv", env_rows)

    print_table("Reliability summary (all edits)", summary_rows)
    print_table("Breakdown by playing mode (Models A, B vs baselines)", mode_rows)
    print_table("Upward vs downward edit asymmetry", dir_rows)
    print_table("48 kHz vs 16 kHz dynamic brightness shift (L0 -> L4)", band_rows)
    print_table("Envelope change across levels (L0 -> L4)", env_rows)
    print(f"\nSaved CSVs to {OUT}")


if __name__ == "__main__":
    main()
