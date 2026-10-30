"""Write a listening set: one test phrase per patch and playing mode, edited from level 1 to level 3.

Every version is the 16 kHz audio the evaluation scores, so the real renders have no more bandwidth here than
the model's output. The phrase is the lowest seed for each patch and mode, not picked by how it sounds.

Versions, computed as in evaluate.py:
- input, target: the real level-1 and level-3 renders
- gain, gain_eq: the baselines, with the EQ from the first model's training patches
- model_X_no_edit: model X's reconstruction of level 1 (the "before" for its edit)
- model_X_edit:    model X with level 1's loudness curve shifted by the requested change

All versions of a phrase share one scale (loudest peak at 0.9), so the loudness differences between them stay.

Usage:
    python model/listening_set.py A=runs/A_ni/eval_upper/ckpt.pt B=runs/B_ni_spitfire/eval_upper/ckpt.pt
Writes renders/listening_model/<patch>_<mode>_<seed>/*.wav, scores.csv and index.html.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import apply_eq, eq_curves, frame_loudness, load_groups, med, mel_dist, upper_db
from features import SAMPLE_RATE
from resynth import load_model, resynthesize

PATCHES = ["stradivari", "guarneri", "spitfire_1st_desk", "spitfire_1st_desk_legato"]
PATCH_LABEL = {"stradivari": "Stradivari", "guarneri": "Guarneri", "spitfire_1st_desk": "Spitfire",
               "spitfire_1st_desk_legato": "Spitfire"}
MODES = ["separate", "bowed", "fingered"]
FROM, TO = 1, 3

PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Listening Set</title>
<style>
:root { --bg: #fff; --ink: #1f1f1f; --muted: #55524e; --line: #d9d2d5; --on: #6d2e46; --on-ink: #fff; }
@media (prefers-color-scheme: dark) {
  :root { --bg: #1b1a1a; --ink: #eee; --muted: #a9a5a2; --line: #3d3a3b; --on: #c2789a; --on-ink: #1b1a1a; }
}
body { margin: 0; padding: 0 16px 32px; background: var(--bg); color: var(--ink); font: 15px/1.4 system-ui, sans-serif; }
header { position: sticky; top: 0; background: var(--bg); padding: 16px 0 12px; border-bottom: 1px solid var(--line); }
h1 { margin: 0 0 4px; font-size: 20px; }
p { margin: 0 0 10px; color: var(--muted); }
audio { width: 100%; }
#now { margin: 6px 0 0; color: var(--ink); min-height: 1.4em; }
.scroll { overflow-x: auto; margin-top: 16px; }
table { border-collapse: collapse; }
th, td { padding: 6px 8px; border-bottom: 1px solid var(--line); text-align: left; }
thead th { font-weight: 600; vertical-align: bottom; }
tbody th { font-weight: 500; white-space: nowrap; }
button { font: inherit; min-width: 68px; padding: 5px 8px; color: var(--ink); background: none;
         border: 1px solid var(--line); border-radius: 6px; cursor: pointer; }
button[aria-pressed="true"] { color: var(--on-ink); background: var(--on); border-color: var(--on); }
</style>
</head>
<body>
<header>
<h1>Listening Set</h1>
<p>Test phrases, level 1 to level 3, all at 16 kHz. Model A was not trained on Spitfire; model B was.
Switching versions within a row keeps the playback position.</p>
<audio id="player" controls></audio>
<div id="now"></div>
</header>
<div class="scroll"><table>
<thead><tr><th>Phrase</th>HEAD</tr></thead>
<tbody>
ROWS
</tbody>
</table></div>
<script>
const player = document.getElementById("player");
const now = document.getElementById("now");
const urls = new Map();
let current = null;
let position = 0;
// Seeking needs the whole file when the server has no range requests. A file:// page can't fetch, and doesn't need to.
async function source(src) {
  if (!urls.has(src)) {
    try {
      urls.set(src, URL.createObjectURL(await (await fetch(src)).blob()));
    } catch {
      urls.set(src, src);
    }
  }
  return urls.get(src);
}
player.addEventListener("loadedmetadata", () => {
  player.currentTime = position;
  player.play().catch(() => {});
});
document.querySelectorAll("button[data-src]").forEach((button) => {
  button.addEventListener("click", async () => {
    if (button === current) {
      player.paused ? player.play() : player.pause();
      return;
    }
    position = current && current.closest("tr") === button.closest("tr") ? player.currentTime : 0;
    if (current) current.setAttribute("aria-pressed", "false");
    button.setAttribute("aria-pressed", "true");
    current = button;
    now.textContent = button.getAttribute("aria-label");
    const url = await source(button.dataset.src);
    if (button === current) player.src = url;
  });
});
</script>
</body>
</html>
"""


def active_frames(f):
    return (f["periodicity"] > 0.5) & (f["loudness"] > f["loudness"].max() - 35)


def label(version):
    fixed = {"input": "Input (level 1)", "target": "Target (level 3)", "gain": "Gain", "gain_eq": "Gain + EQ"}
    if version in fixed:
        return fixed[version]
    _, name, *kind = version.split("_")
    return f"Model {name} {' '.join(kind)}"


def write_page(path, phrases, versions):
    head = "".join(f"<th>{label(v)}</th>" for v in versions)
    rows = []
    for patch, mode, seed in phrases:
        title = f"{PATCH_LABEL[patch]}, {mode}"
        cells = "".join(
            f'<td><button aria-pressed="false" aria-label="{title}: {label(v)}" '
            f'data-src="{patch}_{mode}_{seed}/{k}_{v}.wav">Play</button></td>'
            for k, v in enumerate(versions, 1))
        rows.append(f"<tr><th>{title}</th>{cells}</tr>")
    path.write_text(PAGE.replace("HEAD", head).replace("ROWS", "\n".join(rows)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("models", nargs="+", help="NAME=checkpoint; the first model's training patches set the EQ")
    parser.add_argument("--data", default="data")
    parser.add_argument("--out", default="renders/listening_model")
    args = parser.parse_args()

    torch.set_num_threads(4)
    data, out = Path(args.data), Path(args.out)
    models = {}
    for item in args.models:
        name, ckpt = item.split("=")
        models[name], step = load_model(ckpt)
        print(f"model {name}: {ckpt}, step {step}", flush=True)
    first_ckpt = Path(args.models[0].split("=")[1])
    curves = eq_curves(data, json.loads((first_ckpt.parent / "args.json").read_text())["patches"])

    groups = load_groups(data, "test", PATCHES)
    first = {}
    for key in sorted(groups):
        first.setdefault(key[:2], key)
    phrases = [first[(p, m)] for p in PATCHES for m in MODES if (p, m) in first]

    rows = []
    for key in phrases:
        patch, mode, seed = key
        src, tgt = groups[key][FROM], groups[key][TO]
        a, b = active_frames(src), active_frames(tgt)
        n = min(len(a), len(b))
        both = a[:n] & b[:n]
        requested = med(tgt["loudness"], both) - med(src["loudness"], both)
        eq = apply_eq(src["audio"], curves[TO - FROM])
        eq_change = med(frame_loudness(eq), both) - med(src["loudness"], both)
        versions = {"input": src["audio"], "target": tgt["audio"], "gain": src["audio"] * 10 ** (requested / 20),
                    "gain_eq": eq * 10 ** ((requested - eq_change) / 20)}
        for name, model in models.items():
            versions[f"model_{name}_no_edit"] = resynthesize(model, src)
            versions[f"model_{name}_edit"] = resynthesize(model, src, requested)

        peak = max(np.abs(audio).max() for audio in versions.values())
        folder = out / f"{patch}_{mode}_{seed}"
        folder.mkdir(parents=True, exist_ok=True)
        for k, (version, audio) in enumerate(versions.items(), 1):
            sf.write(folder / f"{k}_{version}.wav", audio * 0.9 / peak, SAMPLE_RATE, subtype="PCM_16")
            # A model edit's brightness change is against its own no-edit output, as in evaluate.py.
            is_edit = version.startswith("model_") and not version.endswith("_no_edit")
            ref = versions[version.replace("_edit", "_no_edit")] if is_edit else src["audio"]
            rows.append({"patch": patch, "mode": mode, "seed": seed, "version": version,
                         "requested_db": round(requested, 2),
                         "mel_dist": round(mel_dist(audio, tgt["audio"], both), 3),
                         "loud_change": round(med(frame_loudness(audio), both) - med(src["loudness"], both), 2),
                         "upper_change": round(med(upper_db(audio), both) - med(upper_db(ref), both), 2),
                         "peak": round(float(np.abs(audio).max()), 3)})
        print(f"{patch} {mode} {seed}: requested {requested:+.1f} dB, loudest peak {peak:.2f}, "
              f"{len(src['audio']) / SAMPLE_RATE:.1f} s", flush=True)

    with open(out / "scores.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    write_page(out / "index.html", phrases, list(versions))
    print(f"wrote {len(rows)} files for {len(phrases)} phrases to {out}")


if __name__ == "__main__":
    main()
