"""Generate clean, high-DPI figures tailored for the 16:9 Spotlight slides.

Reads the milestone evaluation CSVs and runs/validation/*.csv and writes PNGs to
report/spotlight/figures/.

Usage:
    .venv/bin/python report/spotlight/make_slide_figures.py
"""
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "figures"
VAL = ROOT / "runs/validation"

INK = "#1F1F1F"
MUTED = "#55524E"
GRID = "#E6E4E0"
WINE = "#6D2E46"
BLUE = "#2A78D6"
ORANGE = "#EB6834"
TEAL = "#2A9D8F"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 10.5,
    "axes.edgecolor": "#B8B4AE",
    "axes.linewidth": 0.9,
    "axes.labelcolor": INK,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


def read_csv(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def fig1_timbre_and_modes():
    """Slide 3 figure: (a) Mel distance to real target with retake floor; (b) Model B win rate vs Gain by mode."""
    sum_rows = read_csv(VAL / "reliability_summary.csv")
    mode_rows = read_csv(VAL / "reliability_by_mode.csv")

    lookup = {(r["label"], r["group"]): r for r in sum_rows}
    methods = [
        ("input", "Doing nothing"),
        ("gain", "Gain only"),
        ("Gain+EQ (B train)", "Gain + EQ"),
        ("Model A", "Model A\n(never saw Spitfire)"),
        ("Model B", "Model B\n(all seen)"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.45), gridspec_kw={"width_ratios": [1.15, 1.0], "wspace": 0.62})

    # Panel A: grouped horizontal bars for Mel distance (median + p90 whisker)
    y = np.arange(len(methods))
    h = 0.34
    for gi, (grp, col, off) in enumerate([("Stradivari/Guarneri", BLUE, -h / 2), ("Spitfire", ORANGE, h / 2)]):
        p50 = [float(lookup[(k, grp)]["mel_p50"]) for k, _ in methods]
        p90 = [float(lookup[(k, grp)]["mel_p90"]) for k, _ in methods]
        ax1.barh(y + off, p50, height=h, color=col, alpha=0.92, label=grp, edgecolor="none")
        for yi, m, hi in zip(y + off, p50, p90):
            ax1.plot([m, hi], [yi, yi], color=INK, lw=1.1, alpha=0.55)
            ax1.plot(hi, yi, marker="|", color=INK, ms=6, mew=1.4, alpha=0.75)
            ax1.text(hi + 0.16, yi, f"{m:.1f}", va="center", ha="left", fontsize=9.2, color=INK, fontweight="bold")

    ax1.axvline(1.1, color=TEAL, ls="--", lw=1.4, zorder=3)
    ax1.text(1.22, -0.58, "Two real takes (1.1 dB floor)", color=TEAL, fontsize=8.8, va="bottom", fontweight="bold")

    ax1.set_yticks(y, [lbl for _, lbl in methods], fontsize=10, color=INK)
    ax1.set_ylim(-0.75, 4.65)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 14.2)
    ax1.set_xlabel("Mel spectral distance to real target (dB, lower is better)", fontsize=10)
    ax1.set_title("(a) Edit error vs. real target (bar = median, | = 90th pct)", loc="left", fontsize=11, fontweight="bold", color=INK, pad=12)
    ax1.grid(axis="x", color=GRID, lw=0.8)
    ax1.set_axisbelow(True)
    ax1.legend(loc="center right", bbox_to_anchor=(1.0, 0.56), frameon=True, facecolor="white", edgecolor=GRID, fontsize=9.2)

    # Panel B: Model B win rate vs plain Gain by playing mode
    mlookup = {(r["label"], r["group"], r["mode"]): float(r["win_vs_gain_pct"]) for r in mode_rows}
    mode_items = [
        ("Stradivari/Guarneri", "separate", "Strad/Guar · Separate", BLUE),
        ("Stradivari/Guarneri", "bowed", "Strad/Guar · Bowed legato", BLUE),
        ("Stradivari/Guarneri", "fingered", "Strad/Guar · Fingered legato", BLUE),
        ("Spitfire", "separate", "Spitfire · Separate", ORANGE),
        ("Spitfire", "bowed", "Spitfire · Bowed legato", ORANGE),
        ("Spitfire", "fingered", "Spitfire · Fingered legato", ORANGE),
    ]
    ym = np.arange(len(mode_items))
    vals = [mlookup[("Model B", g, m)] for g, m, _, _ in mode_items]
    cols = [c for _, _, _, c in mode_items]
    ax2.barh(ym, [max(v, 0.5) for v in vals], height=0.58, color=cols, alpha=0.9)
    for yi, v in zip(ym, vals):
        txt = f"{v:.1f}%" if v > 0 else "0%  (never beats Gain)"
        ax2.text(max(v, 0.5) + 1.5, yi, txt, va="center", ha="left", fontsize=9.5,
                 color=(WINE if v == 0 else INK), fontweight=("bold" if v == 0 else "normal"))

    ax2.axvline(50, color=MUTED, ls=":", lw=1.2)
    ax2.text(51, 5.42, "50% parity", color=MUTED, fontsize=8.8, va="bottom")
    ax2.set_yticks(ym, [lbl for _, _, lbl, _ in mode_items], fontsize=9.8, color=INK)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 66)
    ax2.set_xlabel("% of test edits where Model B beats plain Gain", fontsize=10)
    ax2.set_title("(b) Model B win rate vs. Gain by playing mode", loc="left", fontsize=11, fontweight="bold", color=INK, pad=10)
    ax2.grid(axis="x", color=GRID, lw=0.8)
    ax2.set_axisbelow(True)

    fig.savefig(OUT / "fig1_timbre_and_modes.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig2_tone_and_sensitivity():
    """Slide 4 figure: (a) Tone probe (input swap, Model B L2->L4); (b) Gain-offset calibration sensitivity."""
    sens_rows = read_csv(VAL / "gain_sensitivity_summary.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.25), gridspec_kw={"width_ratios": [1.0, 1.12], "wspace": 0.30})

    # Panel A: Input-swap tone probe (from milestone Table 1 / tone_probe.py)
    probe_labels = [
        "Real audio\n(L2 → L4)",
        "The edit\n(shifted L2 curve)",
        "L4 loudness curve\n(same mean level)",
        "L4 tone vector\nonly",
    ]
    sg_vals = [0.81, -0.04, 0.28, -0.01]
    sp_vals = [0.78, 0.45, 0.70, 0.00]
    y = np.arange(len(probe_labels))
    h = 0.34
    ax1.barh(y - h / 2, sg_vals, height=h, color=BLUE, alpha=0.92, label="Stradivari / Guarneri")
    ax1.barh(y + h / 2, sp_vals, height=h, color=ORANGE, alpha=0.92, label="Spitfire")
    ax1.axvline(0, color=INK, lw=0.9)

    for yi, v in zip(y - h / 2, sg_vals):
        ax1.text(v + (0.03 if v >= 0 else -0.03), yi, f"{v:+.2f}", va="center",
                 ha=("left" if v >= 0 else "right"), fontsize=9.2, color=INK, fontweight="bold")
    for yi, v in zip(y + h / 2, sp_vals):
        ax1.text(v + (0.03 if v >= 0 else -0.03), yi, f"{v:+.2f}", va="center",
                 ha=("left" if v >= 0 else "right"), fontsize=9.2, color=INK, fontweight="bold")

    ax1.set_yticks(y, probe_labels, fontsize=9.8, color=INK)
    ax1.invert_yaxis()
    ax1.set_xlim(-0.28, 1.08)
    ax1.set_xlabel("Brightness change vs. Model B L2 output (dB)", fontsize=10)
    ax1.set_title("(a) Input-swap probe: curve shape drives tone", loc="left", fontsize=11, fontweight="bold", color=INK, pad=10)
    ax1.grid(axis="x", color=GRID, lw=0.8)
    ax1.set_axisbelow(True)
    ax1.legend(loc="lower right", frameon=True, facecolor="white", edgecolor=GRID, fontsize=9.2)

    # Panel B: Calibration sensitivity sweep (Model B edit brightness vs unknown input gain offset)
    offs = [-9, -6, -3, 0, 3, 6, 9]
    by = {(r["model"], r["group"], int(r["offset_db"])): float(r["edit_bright_change"]) for r in sens_rows}
    sp = [by[("B", "Spitfire", o)] for o in offs]
    sg = [by[("B", "Stradivari/Guarneri", o)] for o in offs]

    ax2.axhline(0, color=MUTED, lw=0.9)
    ax2.axvline(0, color=GRID, lw=1.2, ls="--")
    ax2.axhline(0.54, color=TEAL, ls="--", lw=1.6, label="Gain + EQ · Spitfire")
    ax2.plot(offs, sp, color=ORANGE, lw=2.3, marker="s", ms=6, mec="white", mew=0.8, label="Model B · Spitfire")
    ax2.plot(offs, sg, color=BLUE, lw=2.3, marker="o", ms=6, mec="white", mew=0.8, label="Model B · Strad/Guarneri")

    ax2.annotate("+0.99 dB\n(calibrated)", xy=(0, 0.99), xytext=(1.2, 1.05), fontsize=8.8,
                 color=ORANGE, fontweight="bold")
    ax2.annotate("−2.87 dB\n(collapses)", xy=(9, -2.87), xytext=(4.2, -2.75), fontsize=8.8,
                 color=BLUE, fontweight="bold", arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.0))

    ax2.set_xticks(offs, [f"{o:+d}" if o != 0 else "0" for o in offs])
    ax2.set_ylim(-3.3, 1.55)
    ax2.set_xlabel("Unknown input recording gain offset (dB)", fontsize=10)
    ax2.set_ylabel("Edit brightness change, L1 → L3 (dB)", fontsize=10)
    ax2.set_title("(b) Brittleness when recording level is uncalibrated", loc="left", fontsize=11, fontweight="bold", color=INK, pad=10)
    ax2.grid(color=GRID, lw=0.8)
    ax2.set_axisbelow(True)
    ax2.legend(loc="lower left", frameon=True, facecolor="white", edgecolor=GRID, fontsize=9.0)

    fig.savefig(OUT / "fig2_tone_and_sensitivity.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig3_bandwidth_ceiling():
    """Slide 5 figure: 48 kHz vs 16 kHz real dynamic brightness shift (L0 -> L4)."""
    rows = read_csv(VAL / "bandwidth_48k_vs_16k.csv")
    nice = {
        ("stradivari", "separate"): "Stradivari · separate",
        ("stradivari", "fingered"): "Stradivari · fingered",
        ("stradivari", "bowed"): "Stradivari · bowed",
        ("guarneri", "separate"): "Guarneri · separate",
        ("guarneri", "fingered"): "Guarneri · fingered",
        ("guarneri", "bowed"): "Guarneri · bowed",
        ("spitfire_1st_desk", "separate"): "Spitfire · separate",
        ("spitfire_1st_desk_legato", "bowed"): "Spitfire · bowed",
        ("spitfire_1st_desk_legato", "fingered"): "Spitfire · fingered",
    }
    order = list(nice.keys())
    rmap = {(r["patch"], r["mode"]): r for r in rows}

    labels = [nice[k] for k in order]
    v_2_8 = [float(rmap[k]["shift_2_8kHz_db"]) for k in order]
    v_8_20 = [float(rmap[k]["shift_8_20kHz_db"]) for k in order]

    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    y = np.arange(len(labels))
    h = 0.36
    ax.barh(y - h / 2, v_2_8, height=h, color=BLUE, alpha=0.92, label="2–8 kHz (kept by 16 kHz model)")
    ax.barh(y + h / 2, v_8_20, height=h, color=WINE, alpha=0.92, label="8–20 kHz (dropped by 16 kHz model)")
    ax.axvline(0, color=INK, lw=0.9)

    for yi, v in zip(y + h / 2, v_8_20):
        ax.text(v + 0.08, yi, f"+{v:.1f}", va="center", ha="left", fontsize=8.8, color=WINE, fontweight="bold")
    for yi, v in zip(y - h / 2, v_2_8):
        ax.text(v + (0.08 if v >= 0 else -0.08), yi, f"{v:+.1f}", va="center",
                ha=("left" if v >= 0 else "right"), fontsize=8.5, color=MUTED)

    ax.set_yticks(y, labels, fontsize=9.8, color=INK)
    ax.invert_yaxis()
    ax.set_xlim(-0.7, 5.7)
    ax.set_xlabel("Relative overtone energy gain, softest → loudest (dB)", fontsize=10)
    ax.set_title("16 kHz audio drops the largest dynamic overtone shift", loc="left", fontsize=11, fontweight="bold", color=INK, pad=26)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.005), ncol=2, frameon=False, fontsize=8.8, handlelength=1.4, columnspacing=1.2)

    fig.savefig(OUT / "fig3_bandwidth_ceiling.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    fig1_timbre_and_modes()
    fig2_tone_and_sensitivity()
    fig3_bandwidth_ceiling()
    print(f"Wrote figures to {OUT}")


if __name__ == "__main__":
    main()
