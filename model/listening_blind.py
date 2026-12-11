"""Build a loudness-matched, blinded listening set for evaluating intensity edits by ear.

Why loudness-matched: in listening_set.py, louder edits sound louder, so a listener cannot tell
whether perceived intensity comes from tone/timbre change or just volume. Here, every edited
candidate (Real Target L3, Gain, Gain+EQ, Model B Edit) is scaled to the exact same median
A-weighted loudness as the real Level 3 target on active frames.

The original soft input (Level 1) is provided unblinded as the reference. The four loudness-matched
candidates are shuffled deterministically per phrase as A, B, C, D. The HTML page lets a listener
rate each candidate on two 1-5 scales before revealing the answer key and comparing human ratings
with objective mel distance and brightness metrics.

Usage:
    python model/listening_blind.py
Writes renders/listening_blind/ (WAVs, answer_key.json, index.html).
"""
import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "model"))
from evaluate import apply_eq, eq_curves, frame_loudness, load_groups, med, mel_dist, upper_db
from features import SAMPLE_RATE
from resynth import load_model, resynthesize

PATCHES = ["stradivari", "guarneri", "spitfire_1st_desk", "spitfire_1st_desk_legato"]
PATCH_LABEL = {
    "stradivari": "Stradivari",
    "guarneri": "Guarneri",
    "spitfire_1st_desk": "Spitfire (1st Desk)",
    "spitfire_1st_desk_legato": "Spitfire (Legato)",
}
MODES = ["separate", "bowed", "fingered"]
FROM, TO = 1, 3

HTML_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Blind Loudness-Matched Listening Evaluation</title>
<style>
:root { --bg: #fff; --card: #f7f7f5; --ink: #1a1a1a; --muted: #5a5a56; --line: #dcdcd6; --acc: #2a5d9f; --acc-ink: #fff; }
@media (prefers-color-scheme: dark) {
  :root { --bg: #171717; --card: #222220; --ink: #eeeeee; --muted: #a6a6a0; --line: #3a3a36; --acc: #6aa1e8; --acc-ink: #111; }
}
* { box-sizing: border-box; }
body { margin: 0; padding: 0 20px 48px; background: var(--bg); color: var(--ink); font: 14px/1.45 system-ui, sans-serif; max-width: 980px; }
header { position: sticky; top: 0; background: var(--bg); padding: 16px 0 12px; border-bottom: 1px solid var(--line); z-index: 10; }
h1 { margin: 0 0 6px; font-size: 19px; }
p.sub { margin: 0 0 10px; color: var(--muted); }
audio { width: 100%; }
#now { margin: 6px 0 0; font-weight: 600; min-height: 1.3em; }
.phrase { margin-top: 18px; padding: 14px; background: var(--card); border: 1px solid var(--line); border-radius: 8px; }
.phrase-head { display: flex; align-items: center; justify-content: space-between; gap: 12px; margin-bottom: 10px; }
.phrase-title { font-weight: 600; font-size: 15px; }
.grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; }
@media (max-width: 720px) { .grid { grid-template-columns: repeat(2, 1fr); } }
.cand { padding: 10px; border: 1px solid var(--line); border-radius: 6px; background: var(--bg); }
.cand-head { display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px; }
button { font: inherit; padding: 5px 10px; color: var(--ink); background: none; border: 1px solid var(--line); border-radius: 5px; cursor: pointer; }
button[aria-pressed="true"] { background: var(--acc); color: var(--acc-ink); border-color: var(--acc); }
label { display: flex; justify-content: space-between; align-items: center; font-size: 12px; color: var(--muted); margin-top: 6px; }
select { font: inherit; padding: 2px 4px; background: var(--card); color: var(--ink); border: 1px solid var(--line); border-radius: 4px; }
.reveal-tag { margin-top: 8px; padding-top: 6px; border-top: 1px dashed var(--line); font-size: 12px; display: none; }
.revealed .reveal-tag { display: block; }
.actions { margin-top: 22px; display: flex; gap: 10px; flex-wrap: wrap; }
#summary { margin-top: 18px; display: none; }
table { width: 100%; border-collapse: collapse; margin-top: 8px; }
th, td { padding: 6px 8px; border-bottom: 1px solid var(--line); text-align: left; }
</style>
</head>
<body>
<header>
  <h1>Blind Loudness-Matched Listening Evaluation</h1>
  <p class="sub">All four candidates (A–D) in each row are matched to the exact same median loudness as the real Level 3 recording (16 kHz). Switching between A–D within a phrase keeps playback position. Rate each on (1) <b>Naturalness</b> (sounds like the original violin, 1–5) and (2) <b>Intensity</b> (sounds more forcefully played, not just louder, 1–5).</p>
  <audio id="player" controls></audio>
  <div id="now">Select a clip to play.</div>
</header>

<div id="list"></div>

<div class="actions">
  <button id="btn-reveal">Reveal Answer Key &amp; Summary</button>
  <button id="btn-export">Download Ratings JSON</button>
</div>
<div id="summary"></div>

<script>
const DATA = __DATA_JSON__;
const player = document.getElementById("player");
const now = document.getElementById("now");
const list = document.getElementById("list");
const urls = new Map();
let currentBtn = null;
let currentPhrase = null;
let position = 0;

async function getUrl(src) {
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

async function playButton(btn, phraseId, labelText) {
  if (btn === currentBtn) {
    player.paused ? player.play() : player.pause();
    return;
  }
  position = (currentPhrase === phraseId) ? player.currentTime : 0;
  if (currentBtn) currentBtn.setAttribute("aria-pressed", "false");
  btn.setAttribute("aria-pressed", "true");
  currentBtn = btn;
  currentPhrase = phraseId;
  now.textContent = labelText;
  const u = await getUrl(btn.dataset.src);
  if (btn === currentBtn) player.src = u;
}

function makeSelect(phraseId, slot, field) {
  const s = document.createElement("select");
  s.dataset.phrase = phraseId;
  s.dataset.slot = slot;
  s.dataset.field = field;
  const blank = document.createElement("option");
  blank.value = "";
  blank.textContent = "—";
  s.appendChild(blank);
  for (let i = 1; i <= 5; i++) {
    const o = document.createElement("option");
    o.value = String(i);
    o.textContent = String(i);
    s.appendChild(o);
  }
  return s;
}

DATA.phrases.forEach((p, idx) => {
  const card = document.createElement("section");
  card.className = "phrase";
  const head = document.createElement("div");
  head.className = "phrase-head";
  head.innerHTML = `<div class="phrase-title">${idx + 1}. ${p.title} (${p.requested_db >= 0 ? "+" : ""}${p.requested_db} dB target shift)</div>`;
  const origBtn = document.createElement("button");
  origBtn.textContent = "Play Original (Soft L1)";
  origBtn.dataset.src = p.input_wav;
  origBtn.setAttribute("aria-pressed", "false");
  origBtn.onclick = () => playButton(origBtn, p.id, `${p.title} — Original soft input (L1)`);
  head.appendChild(origBtn);
  card.appendChild(head);

  const grid = document.createElement("div");
  grid.className = "grid";
  p.candidates.forEach((c) => {
    const box = document.createElement("div");
    box.className = "cand";
    const chead = document.createElement("div");
    chead.className = "cand-head";
    chead.innerHTML = `<b>Candidate ${c.slot}</b>`;
    const btn = document.createElement("button");
    btn.textContent = "Play";
    btn.dataset.src = c.wav;
    btn.setAttribute("aria-pressed", "false");
    btn.onclick = () => playButton(btn, p.id, `${p.title} — Candidate ${c.slot}`);
    chead.appendChild(btn);
    box.appendChild(chead);

    const l1 = document.createElement("label");
    l1.textContent = "Naturalness (1–5)";
    l1.appendChild(makeSelect(p.id, c.slot, "naturalness"));
    box.appendChild(l1);

    const l2 = document.createElement("label");
    l2.textContent = "Intensity (1–5)";
    l2.appendChild(makeSelect(p.id, c.slot, "intensity"));
    box.appendChild(l2);

    const rev = document.createElement("div");
    rev.className = "reveal-tag";
    rev.innerHTML = `<b>${c.method_label}</b><br>Mel dist: ${c.mel_dist} dB · Bright: ${c.upper_change >= 0 ? "+" : ""}${c.upper_change} dB`;
    box.appendChild(rev);
    grid.appendChild(box);
  });
  card.appendChild(grid);
  list.appendChild(card);
});

function collectRatings() {
  const out = [];
  DATA.phrases.forEach((p) => {
    p.candidates.forEach((c) => {
      const nat = document.querySelector(`select[data-phrase="${p.id}"][data-slot="${c.slot}"][data-field="naturalness"]`).value;
      const inten = document.querySelector(`select[data-phrase="${p.id}"][data-slot="${c.slot}"][data-field="intensity"]`).value;
      out.push({
        phrase: p.id, patch: p.patch, mode: p.mode, slot: c.slot,
        method: c.method, method_label: c.method_label,
        mel_dist: c.mel_dist, upper_change: c.upper_change,
        naturalness: nat ? Number(nat) : null,
        intensity: inten ? Number(inten) : null,
      });
    });
  });
  return out;
}

document.getElementById("btn-reveal").onclick = () => {
  document.body.classList.add("revealed");
  const ratings = collectRatings();
  const byMethod = {};
  ratings.forEach((r) => {
    if (!byMethod[r.method_label]) byMethod[r.method_label] = { nat: [], inten: [], mel: [], br: [] };
    if (r.naturalness !== null) byMethod[r.method_label].nat.push(r.naturalness);
    if (r.intensity !== null) byMethod[r.method_label].inten.push(r.intensity);
    byMethod[r.method_label].mel.push(r.mel_dist);
    byMethod[r.method_label].br.push(r.upper_change);
  });
  const avg = (a) => a.length ? (a.reduce((x, y) => x + y, 0) / a.length).toFixed(2) : "—";
  let html = "<h2>Unblinded Summary</h2><table><thead><tr><th>Method</th><th>Mean Naturalness</th><th>Mean Intensity</th><th>Mean Mel Dist (dB)</th><th>Mean Bright Change (dB)</th></tr></thead><tbody>";
  Object.entries(byMethod).forEach(([k, v]) => {
    html += `<tr><td>${k}</td><td>${avg(v.nat)} (${v.nat.length})</td><td>${avg(v.inten)} (${v.inten.length})</td><td>${avg(v.mel)}</td><td>${avg(v.br)}</td></tr>`;
  });
  html += "</tbody></table>";
  const box = document.getElementById("summary");
  box.innerHTML = html;
  box.style.display = "block";
};

document.getElementById("btn-export").onclick = () => {
  const blob = new Blob([JSON.stringify(collectRatings(), null, 2)], { type: "application/json" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "blind_listening_ratings.json";
  a.click();
};
</script>
</body>
</html>
"""


def active_frames(f):
    return (f["periodicity"] > 0.5) & (f["loudness"] > f["loudness"].max() - 35)


def match_loudness(audio, target_ld, mask):
    """Scale audio so its median A-weighted loudness on mask matches target_ld."""
    cur = med(frame_loudness(audio), mask)
    return audio * (10.0 ** ((target_ld - cur) / 20.0))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", default="runs/B_ni_spitfire/eval_upper/ckpt.pt")
    parser.add_argument("--out", default="renders/listening_blind")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.set_num_threads(4)
    torch.manual_seed(0)
    rng = random.Random(args.seed)

    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    ckpt = ROOT / args.ckpt
    model, step = load_model(ckpt, device="cpu")
    train_patches = json.loads((ckpt.parent / "args.json").read_text())["patches"]
    curves = eq_curves(ROOT / "data", train_patches)

    groups = load_groups(ROOT / "data", "test", PATCHES)
    first = {}
    for key in sorted(groups):
        first.setdefault(key[:2], key)
    phrases = [first[(p, m)] for p in PATCHES for m in MODES if (p, m) in first]

    method_labels = {
        "target": "Real Target (L3)",
        "gain": "Gain Only",
        "gain_eq": "Gain + Fixed EQ",
        "model_B_edit": f"Model B Edit (step {step})",
    }

    manifest = {"ckpt": str(ckpt), "step": step, "seed": args.seed, "phrases": []}
    for key in phrases:
        patch, mode, seed = key
        src, tgt = groups[key][FROM], groups[key][TO]
        a, b = active_frames(src), active_frames(tgt)
        n = min(len(a), len(b))
        both = a[:n] & b[:n]
        tgt_ld = med(tgt["loudness"], both)
        src_ld = med(src["loudness"], both)
        requested = tgt_ld - src_ld

        eq = apply_eq(src["audio"], curves[TO - FROM])
        model_no = resynthesize(model, src, 0.0, device="cpu")
        model_ed = resynthesize(model, src, requested, device="cpu")

        # Loudness-match all four candidates to exact target_ld on active frames
        cands_raw = {
            "target": tgt["audio"],
            "gain": match_loudness(src["audio"], tgt_ld, both),
            "gain_eq": match_loudness(eq, tgt_ld, both),
            "model_B_edit": match_loudness(model_ed, tgt_ld, both),
        }

        # Normalize peak across input + all 4 candidates with one shared scale (keeps L1 softer than L3,
        # while all 4 L3 candidates remain identically loudness-matched to each other)
        peak = max([float(np.abs(src["audio"]).max())] + [float(np.abs(v).max()) for v in cands_raw.values()])
        scale = 0.9 / max(peak, 1e-6)

        pid = f"{patch}_{mode}_{seed}"
        folder = out / pid
        folder.mkdir(parents=True, exist_ok=True)
        sf.write(folder / "input_L1.wav", src["audio"] * scale, SAMPLE_RATE, subtype="PCM_16")

        order = list(cands_raw.keys())
        rng.shuffle(order)
        slots = ["A", "B", "C", "D"]
        cand_entries = []
        for slot, m_key in zip(slots, order):
            wav_rel = f"{pid}/cand_{slot}.wav"
            audio = cands_raw[m_key]
            sf.write(out / wav_rel, audio * scale, SAMPLE_RATE, subtype="PCM_16")
            ref_upper = med(upper_db(model_no), both) if m_key == "model_B_edit" else med(upper_db(src["audio"]), both)
            cand_entries.append({
                "slot": slot,
                "wav": wav_rel,
                "method": m_key,
                "method_label": method_labels[m_key],
                "mel_dist": round(mel_dist(audio, tgt["audio"], both), 2),
                "loud_matched_err": round(med(frame_loudness(audio), both) - tgt_ld, 2),
                "upper_change": round(med(upper_db(audio), both) - ref_upper, 2),
            })

        manifest["phrases"].append({
            "id": pid,
            "patch": patch,
            "mode": mode,
            "seed": seed,
            "title": f"{PATCH_LABEL[patch]}, {mode}",
            "requested_db": round(requested, 1),
            "input_wav": f"{pid}/input_L1.wav",
            "candidates": cand_entries,
        })

    (out / "answer_key.json").write_text(json.dumps(manifest, indent=2))
    (out / "index.html").write_text(HTML_TEMPLATE.replace("__DATA_JSON__", json.dumps(manifest)))
    print(f"Wrote {len(manifest['phrases'])} blinded phrases to {out}")


if __name__ == "__main__":
    main()
