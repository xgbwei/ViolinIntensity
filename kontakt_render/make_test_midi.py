"""Write test MIDI files: a G major scale (G3 to G5) at several mod wheel (CC1) levels.

Rendering these checks that a patch state plays every note, that CC1 changes the sound,
and that the playing modes are selected correctly.

Modes:
    separate  notes with gaps (fresh attack on each note)
    fingered  overlapping notes, fingered legato
    bowed     overlapping notes, bowed legato
How each mode is selected (keyswitch, velocity) comes from patches.py.

Usage:
    python kontakt_render/make_test_midi.py OUT_DIR --patch stradivari [--mode separate] [--cc1 20 50 80 110 127]
"""
import argparse
from pathlib import Path

import mido

from patches import PATCHES

TICKS_PER_BEAT = 480
TEMPO = 500000  # microseconds per beat, so 1 beat = 0.5 s
SCALE = [55, 57, 59, 60, 62, 64, 66, 67, 69, 71, 72, 74, 76, 78, 79]


def ticks(seconds):
    return round(seconds / (TEMPO / 1e6) * TICKS_PER_BEAT)


def scale_file(patch, mode, cc1, note_seconds=0.8):
    """Notes start every note_seconds + 0.2 s (separate) or every note_seconds - 0.05 s (overlapping)."""
    settings = PATCHES[patch]["modes"][mode]
    step = note_seconds + 0.2 if mode == "separate" else note_seconds - 0.05
    events = [(0.0, mido.Message("control_change", control=cc, value=v))
              for cc, v in PATCHES[patch]["constant_cc"].items()]
    events.append((0.0, mido.Message("control_change", control=1, value=cc1)))
    if settings["keyswitch"] is not None:
        events.append((0.1, mido.Message("note_on", note=settings["keyswitch"], velocity=100)))
        events.append((0.2, mido.Message("note_off", note=settings["keyswitch"], velocity=0)))
    for i, note in enumerate(SCALE):
        start = 0.5 + i * step
        events.append((start, mido.Message("note_on", note=note, velocity=settings["velocity"])))
        events.append((start + note_seconds, mido.Message("note_off", note=note, velocity=0)))
    events.sort(key=lambda e: e[0])

    track = mido.MidiTrack()
    track.append(mido.MetaMessage("set_tempo", tempo=TEMPO, time=0))
    last = 0
    for t, msg in events:
        track.append(msg.copy(time=ticks(t) - last))
        last = ticks(t)
    midi = mido.MidiFile(ticks_per_beat=TICKS_PER_BEAT)
    midi.tracks.append(track)
    return midi


parser = argparse.ArgumentParser()
parser.add_argument("out_dir")
parser.add_argument("--patch", choices=sorted(PATCHES), required=True)
parser.add_argument("--mode", choices=["separate", "fingered", "bowed"], default="separate")
parser.add_argument("--cc1", type=int, nargs="+", default=[20, 50, 80, 110, 127])
args = parser.parse_args()

if args.mode not in PATCHES[args.patch]["modes"]:
    parser.error(f"patch {args.patch} has no {args.mode} mode")
out_dir = Path(args.out_dir)
out_dir.mkdir(parents=True, exist_ok=True)
for cc1 in args.cc1:
    path = out_dir / f"{args.patch}_scale_{args.mode}_cc1_{cc1:03d}.mid"
    scale_file(args.patch, args.mode, cc1).save(path)
    print(path)
