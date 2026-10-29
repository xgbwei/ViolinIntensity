"""Random violin phrases with dynamics curves, turned into MIDI.

Each phrase is rendered at several dynamic levels. Every level uses the same notes, timing,
velocity and dynamics-curve shape; only the curve's overall height changes. Curve values are
positions in a patch's calibrated loudness range (0 = soft end, 1 = loud end), and
calibration.json maps them to CC1 values per patch and mode.
"""
import json
from pathlib import Path

import mido
import numpy as np

from patches import PATCHES

LEVELS = [0.15, 0.325, 0.5, 0.675, 0.85]  # curve offsets; the curve swings at most MAX_SWING around each
MAX_SWING = 0.15
LOWEST, HIGHEST = 55, 88  # G3 to E6
CC_STEP = 0.02  # seconds between CC1 updates
LEGATO_OVERLAP = 0.05
DURATIONS = [0.2, 0.3, 0.45, 0.7, 1.0, 1.5, 2.2]
DURATION_WEIGHTS = [0.12, 0.18, 0.2, 0.2, 0.15, 0.1, 0.05]
SHAPES = ["flat", "crescendo", "diminuendo", "swell", "note_swells", "wander"]
SHAPE_WEIGHTS = [0.25, 0.15, 0.15, 0.15, 0.15, 0.15]
CALIBRATION = Path(__file__).with_name("calibration.json")

TICKS_PER_BEAT = 480
TEMPO = 500000  # 1 beat = 0.5 s, so 1 tick is about 1 ms


def make_phrase(seed, mode):
    """A random melody in a random key, mostly steps and small leaps, 10-18 s long, plus a dynamics curve."""
    rng = np.random.default_rng(seed)
    root = int(rng.integers(12))
    steps = [0, 2, 3, 5, 7, 8, 10] if rng.random() < 0.4 else [0, 2, 4, 5, 7, 9, 11]
    scale = [n for n in range(LOWEST, HIGHEST + 1) if (n - root) % 12 in steps]
    idx = int(rng.integers(len(scale) // 4, 3 * len(scale) // 4))
    length = rng.uniform(10, 18)

    notes, t = [], 0.5
    while t < length:
        dur = float(rng.choice(DURATIONS, p=DURATION_WEIGHTS))
        notes.append({"note": scale[idx], "start": round(t, 3), "end": round(t + dur, 3)})
        t += dur + (rng.uniform(0.1, 0.35) if mode == "separate" else -LEGATO_OVERLAP)
        idx += int(rng.choice([1, 2, 3, 4, 5], p=[0.55, 0.25, 0.1, 0.06, 0.04])) * int(rng.choice([-1, 1]))
        if idx < 0 or idx >= len(scale):
            idx = min(max(-idx, 0), len(scale) - 1) if idx < 0 else max(2 * (len(scale) - 1) - idx, 0)

    end = notes[-1]["end"]
    shape = str(rng.choice(SHAPES, p=SHAPE_WEIGHTS))
    curve = {"shape": shape, "amp": float(rng.uniform(0.06, MAX_SWING))}
    if shape == "swell":
        curve["peak"] = float(rng.uniform(0.3, 0.7))
    elif shape == "wander":
        curve["points"] = [float(x) for x in rng.uniform(-1, 1, size=int(end // 2) + 2)]
    return {"seed": seed, "mode": mode, "notes": notes, "end": end, "curve": curve}


def curve_value(phrase, t):
    """Curve height (in calibrated-range units, within +-amp) at times t (seconds, array)."""
    c, end = phrase["curve"], phrase["end"]
    x = np.clip(np.asarray(t, dtype=float) / end, 0, 1)
    a = c["amp"]
    if c["shape"] == "flat":
        return np.zeros_like(x)
    if c["shape"] == "crescendo":
        return a * (2 * x - 1)
    if c["shape"] == "diminuendo":
        return a * (1 - 2 * x)
    if c["shape"] == "swell":
        p = c["peak"]
        return a * np.where(x < p, 2 * x / p - 1, 1 - 2 * (x - p) / (1 - p))
    if c["shape"] == "note_swells":
        # Long notes swell up and back down; short notes sit at the bottom.
        out = np.full_like(x, -a)
        t = np.asarray(t, dtype=float)
        for n in phrase["notes"]:
            d = n["end"] - n["start"]
            if d >= 0.7:
                inside = (t >= n["start"]) & (t < n["end"])
                out[inside] = -a + 2 * a * np.sin(np.pi * (t[inside] - n["start"]) / d)
        return out
    if c["shape"] == "wander":
        pts = np.asarray(c["points"])
        return a * np.interp(x * (len(pts) - 1), np.arange(len(pts)), pts)
    raise ValueError(c["shape"])


def load_calibration():
    return json.loads(CALIBRATION.read_text())


def cc1_for(calibration, patch, mode, v):
    """CC1 values that give calibrated-range positions v (0 = soft end, 1 = loud end)."""
    cal = calibration[patch][mode]
    target_db = cal["top_db"] - cal["span_db"] + cal["span_db"] * np.asarray(v)
    loud = np.maximum.accumulate(np.asarray(cal["loudness_db"]))  # force increasing for interpolation
    cc1 = np.interp(target_db, loud, cal["cc1"])
    return np.clip(np.round(cc1), 0, 127).astype(int)


def events(phrase, patch, cc1_curve):
    """Absolute-time MIDI messages for one render. cc1_curve(t_array) -> CC1 values."""
    settings = PATCHES[patch]["modes"][phrase["mode"]]
    msgs = [mido.Message("control_change", control=cc, value=v, time=0.0)
            for cc, v in PATCHES[patch]["constant_cc"].items()]
    times = np.arange(0.0, phrase["end"] + 0.5, CC_STEP)
    last = None
    for t, v in zip(times, cc1_curve(times)):
        if v != last:
            msgs.append(mido.Message("control_change", control=1, value=int(v), time=float(t)))
            last = v
    if settings["keyswitch"] is not None:
        msgs.append(mido.Message("note_on", note=settings["keyswitch"], velocity=100, time=0.1))
        msgs.append(mido.Message("note_off", note=settings["keyswitch"], velocity=0, time=0.2))
    for n in phrase["notes"]:
        msgs.append(mido.Message("note_on", note=n["note"], velocity=settings["velocity"], time=n["start"]))
        msgs.append(mido.Message("note_off", note=n["note"], velocity=0, time=n["end"]))
    return sorted(msgs, key=lambda m: m.time)


def level_events(phrase, patch, calibration, level):
    """Messages for one phrase at dynamic level index `level` (0 = softest of LEVELS)."""
    offset = LEVELS[level]
    return events(phrase, patch,
                  lambda t: cc1_for(calibration, patch, phrase["mode"], offset + curve_value(phrase, t)))


def write_midi(msgs, path):
    track = mido.MidiTrack()
    track.append(mido.MetaMessage("set_tempo", tempo=TEMPO, time=0))
    last = 0
    for m in msgs:
        tick = round(m.time / (TEMPO / 1e6) * TICKS_PER_BEAT)
        track.append(m.copy(time=tick - last))
        last = tick
    midi = mido.MidiFile(ticks_per_beat=TICKS_PER_BEAT)
    midi.tracks.append(track)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    midi.save(path)
