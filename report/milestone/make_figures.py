"""Figures and tables for the milestone report, from the evaluation CSVs in runs/ (not in git).

Usage: python report/milestone/make_figures.py
Writes figures/results.pdf and prints LaTeX rows for the per-mode table.
"""
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "figures"
RUNS = {
    "A": ROOT / "runs/A_ni/eval_upper",
    "A2": ROOT / "runs/A2_ni_edit/eval_step30000",
    "B": ROOT / "runs/B_ni_spitfire/eval_upper",
    "B2": ROOT / "runs/B2_ni_spitfire_edit/eval_step37000",
}
GROUPS = ["e-instruments", "Spitfire"]
GROUP_LABEL = {"e-instruments": "Stradivari / Guarneri", "Spitfire": "Spitfire"}
COLOR = {"e-instruments": "#2a78d6", "Spitfire": "#eb6834"}
MARKER = {"e-instruments": "o", "Spitfire": "s"}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
rng = np.random.default_rng(0)

matplotlib.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times"], "font.size": 8,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
})


def group_of(patch):
    return "Spitfire" if "spitfire" in patch else "e-instruments"


def read(path):
    return list(csv.DictReader(open(path)))


def per_phrase(rows, method, value):
    """{group: [per-phrase mean of value(row)]} over that phrase's edits."""
    phrases = defaultdict(list)
    for r in rows:
        if r["method"] == method and r["from"] != r["to"]:
            phrases[(group_of(r["patch"]), r["patch"], r["mode"], r["seed"])].append(value(r))
    out = defaultdict(list)
    for k, v in phrases.items():
        out[k[0]].append(np.mean(v))
    return out


def boot_median(v, n=2000):
    v = np.asarray(v)
    b = [np.median(rng.choice(v, len(v))) for _ in range(n)]
    return np.percentile(b, 5), np.percentile(b, 95)


def mel(r):
    return float(r["mel_dist"])


def upper_per_step(r):
    return float(r["upper_change"]) / (int(r["to"]) - int(r["from"]))


def real_per_step(r):
    return float(r["target_upper_change"]) / (int(r["to"]) - int(r["from"]))


def dot_rows(ax, rows, xlabel, interval):
    """Horizontal dot plot: one row per label, one marker per library group with its interval."""
    labels = [label for label, _ in rows]
    print(f"\n{xlabel}")
    for y, (label, data) in enumerate(rows):
        print(f"  {label:16s} " + "  ".join(
            f"{g}: {np.median(data[g]):+.2f} [{interval(data[g])[0]:+.2f}, {interval(data[g])[1]:+.2f}] n={len(data[g])}"
            for g in GROUPS if data.get(g)))
        for g_i, g in enumerate(GROUPS):
            v = data.get(g)
            if not v:
                continue
            yy = y + (g_i - 0.5) * 0.28
            lo, hi = interval(v)
            ax.plot([lo, hi], [yy, yy], color=COLOR[g], lw=1.2, solid_capstyle="round")
            ax.plot(np.median(v), yy, MARKER[g], color=COLOR[g], ms=4.5, mec="white", mew=0.6)
    ax.set_yticks(range(len(labels)), labels)
    ax.invert_yaxis()
    ax.set_xlabel(xlabel)
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0, labelcolor=INK)


def main():
    OUT.mkdir(exist_ok=True)
    ev = {k: read(p / "eval_test.csv") for k, p in RUNS.items()}
    sw = {k: read(p / "sweep_test.csv") for k, p in RUNS.items()}
    base = ev["A"]  # gain, gain+EQ (EQ from Stradivari/Guarneri) and input rows

    fig, axes = plt.subplots(2, 2, figsize=(5.5, 3.25), gridspec_kw={"hspace": 0.75, "wspace": 0.55})
    iqr = lambda v: (np.percentile(v, 25), np.percentile(v, 75))

    # (a) distance to the real target render
    rows = [("Doing nothing", per_phrase(base, "input", mel)), ("Gain", per_phrase(base, "gain", mel)),
            ("Gain + EQ", per_phrase(base, "gain_eq", mel))]
    rows += [(f"Model {k}", per_phrase(ev[k], "model", mel)) for k in ("A", "A2", "B", "B2")]
    dot_rows(axes[0, 0], rows, "Mel distance to real target (dB)", iqr)
    axes[0, 0].set_title("(a) Distance after edit (lower is better)", loc="left", fontsize=8, color=INK)

    # (b) brightness change per level step
    rows = [("Real recordings", per_phrase(base, "gain", real_per_step)),
            ("Gain + EQ", per_phrase(base, "gain_eq", upper_per_step))]
    rows += [(f"Model {k}", per_phrase(ev[k], "model", upper_per_step)) for k in ("A", "A2", "B", "B2")]
    dot_rows(axes[0, 1], rows, "Brightness change per level step (dB)", boot_median)
    axes[0, 1].axvline(0, color=MUTED, lw=0.6)
    axes[0, 1].set_title("(b) Brightness change of the edit", loc="left", fontsize=8, color=INK)

    # (c), (d) intensity sweep for model B, relative to its unshifted output
    real_per_db = {g: np.median(v) for g, v in per_phrase(
        base, "gain", lambda r: float(r["target_upper_change"]) / float(r["requested_db"])).items()}
    for ax, col, ylabel, title in [
        (axes[1, 0], "loud_change", "Loudness change (dB)", "(c) Model B sweep: loudness"),
        (axes[1, 1], "upper_change", "Brightness change (dB)", "(d) Model B sweep: brightness (dashed: real)"),
    ]:
        for g in GROUPS:
            by = defaultdict(dict)
            for r in sw["B"]:
                if group_of(r["patch"]) == g:
                    by[(r["patch"], r["mode"], r["seed"])][int(r["shift_db"])] = float(r[col])
            shifts = sorted(next(iter(by.values())))
            vals = np.array([[d[s] - d[0] for s in shifts] for d in by.values()])
            med, lo, hi = np.median(vals, 0), np.percentile(vals, 25, 0), np.percentile(vals, 75, 0)
            ax.fill_between(shifts, lo, hi, color=COLOR[g], alpha=0.15, lw=0)
            ax.plot(shifts, med, color=COLOR[g], lw=1.5, marker=MARKER[g], ms=3.5, mec="white", mew=0.5,
                    label=GROUP_LABEL[g])
            if col == "upper_change":
                ax.plot(shifts, [real_per_db[g] * s for s in shifts], color=COLOR[g], lw=1, ls="--")
        if col == "loud_change":
            ax.plot([-9, 9], [-9, 9], color=MUTED, lw=0.8, ls=":")
            ax.text(-8.5, 5, "dotted: requested", color=MUTED, fontsize=7)
        ax.set_xticks([-9, -6, -3, 0, 3, 6, 9])
        ax.set_xlabel("Requested loudness shift (dB)")
        ax.set_ylabel(ylabel)
        ax.grid(color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.set_title(title, loc="left", fontsize=8, color=INK)
    handles, labels = axes[1, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.savefig(OUT / "results.pdf", bbox_inches="tight")
    fig.savefig(OUT / "results.png", dpi=400, bbox_inches="tight")

    # Other numbers quoted in the text, per phrase (median [IQR] over phrases).
    def phrase_stat(rows, keep, value):
        phrases = defaultdict(list)
        for r in rows:
            if keep(r) and value(r) is not None:
                phrases[(group_of(r["patch"]), r["patch"], r["mode"], r["seed"])].append(value(r))
        out = defaultdict(list)
        for k, v in phrases.items():
            out[k[0]].append(np.mean(v))
        return {g: f"{np.median(v):.2f} [{np.percentile(v, 25):.2f}, {np.percentile(v, 75):.2f}] n={len(v)}"
                for g, v in out.items()}
    is_edit = lambda r: r["method"] == "model" and r["from"] != r["to"]
    print("\nOther numbers (median [IQR] over phrases)")
    for k in RUNS:
        print(f"  {k} no-edit mel:", phrase_stat(ev[k], lambda r: r["method"] == "model" and r["from"] == r["to"], mel))
        print(f"  {k} edit-only mel:", phrase_stat(ev[k], is_edit, lambda r: float(r["mel_dist_to_model_target"])))
        print(f"  {k} loudness error:", phrase_stat(
            ev[k], is_edit, lambda r: abs(float(r["loud_change"]) - float(r["requested_db"]))))
        print(f"  {k} pitch cents:", phrase_stat(
            ev[k], is_edit, lambda r: float(r["pitch_cents"]) if r["pitch_cents"] else None))
    print("  retake mel:", phrase_stat(base, lambda r: r["method"] == "retake", mel))

    # Per-mode table: median over phrases of each phrase's mean over its edits.
    print("% patch group & mode & gain & gain+EQ & A & B & B2 & real bright/step & B bright/step")
    for g in GROUPS:
        for mode in ("separate", "bowed", "fingered"):
            def m(rows, method, f):
                phrases = defaultdict(list)
                for r in rows:
                    if (r["method"] == method and r["from"] != r["to"] and group_of(r["patch"]) == g
                            and r["mode"] == mode):
                        phrases[(r["patch"], r["seed"])].append(f(r))
                return np.median([np.mean(v) for v in phrases.values()]) if phrases else float("nan")
            cells = [m(base, "gain", mel), m(base, "gain_eq", mel), m(ev["A"], "model", mel),
                     m(ev["B"], "model", mel), m(ev["B2"], "model", mel),
                     m(base, "gain", real_per_step), m(ev["B"], "model", upper_per_step)]
            print(f"{GROUP_LABEL[g]} & {mode} & " + " & ".join(f"{c:.2f}" for c in cells) + r" \\")


if __name__ == "__main__":
    main()
