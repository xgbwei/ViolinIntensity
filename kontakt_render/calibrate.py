"""Measure loudness against CC1 for each patch and playing mode, and save calibration.json.

Renders a G major scale (G3-G5) at fixed CC1 values and records the median A-weighted
loudness in the middle of each note. phrases.py uses the result to turn dynamic-level
positions into CC1 values, so a level means the same position in every library's range.

Usage:
    python kontakt_render/calibrate.py stradivari guarneri spitfire_1st_desk spitfire_1st_desk_legato
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from kontakt import SAMPLE_RATE, load_kontakt, render, restore, wait_until_loaded
from model.features import FRAME_RATE, loudness_db, to_model_audio
from patches import PATCHES
from phrases import CALIBRATION, LEGATO_OVERLAP, events

SWEEP = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 127]
SPAN_DB = 18.0  # each patch's usable range: from top_db down to top_db - SPAN_DB
SCALE = [55, 57, 59, 60, 62, 64, 66, 67, 69, 71, 72, 74, 76, 78, 79]
STATES = Path(__file__).with_name("states")


def scale_phrase(mode, note_seconds=0.8):
    step = note_seconds + 0.2 if mode == "separate" else note_seconds - LEGATO_OVERLAP
    notes = [{"note": n, "start": 0.5 + i * step, "end": 0.5 + i * step + note_seconds} for i, n in enumerate(SCALE)]
    return {"mode": mode, "notes": notes, "end": notes[-1]["end"]}


def note_loudness(audio, phrase):
    ld = loudness_db(to_model_audio(audio, SAMPLE_RATE)).numpy()
    vals = []
    for n in phrase["notes"]:
        d = n["end"] - n["start"]
        a, b = int((n["start"] + 0.25 * d) * FRAME_RATE), int((n["start"] + 0.75 * d) * FRAME_RATE)
        vals.append(np.median(ld[a:b]))
    return float(np.median(vals))


calibration = json.loads(CALIBRATION.read_text()) if CALIBRATION.exists() else {}
for patch in sys.argv[1:]:
    state = (STATES / f"{patch}.bin").read_bytes()
    t = time.time()
    plugin = load_kontakt(STATES / f"{patch}.bin")
    wait_until_loaded(plugin)
    print(f"{patch}: Kontakt ready after {time.time() - t:.0f} s", flush=True)
    calibration[patch] = {}
    for mode in PATCHES[patch]["modes"]:
        phrase = scale_phrase(mode)
        loud = []
        t = time.time()
        for cc1 in SWEEP:
            restore(plugin, state)
            audio = render(plugin, events(phrase, patch, lambda tt, v=cc1: np.full(len(tt), v)), phrase["end"])
            loud.append(round(note_loudness(audio, phrase), 2))
        top = max(loud)
        calibration[patch][mode] = {"cc1": SWEEP, "loudness_db": loud, "top_db": top, "span_db": SPAN_DB}
        rendered = len(SWEEP) * (phrase["end"] + 2)
        print(f"  {mode:9s} loudness by CC1: {loud}  (rendered {rendered:.0f} s of audio in {time.time() - t:.0f} s)",
              flush=True)
    del plugin
    CALIBRATION.write_text(json.dumps(calibration, indent=1))
print(f"wrote {CALIBRATION}")
