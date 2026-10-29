"""Render phrase sets for one patch: every phrase at every dynamic level.

The same seeds give the same melodies and curves in every patch, so libraries can be compared
phrase by phrase. Train, validation and test splits use different seeds.
In the test split, legato phrases are also rendered a second time at the middle level, to
measure how much two takes of the same phrase differ.

Usage:
    python kontakt_render/render_set.py PATCH [--train 40] [--val 4] [--test 6] [--data data]
Writes <data>/audio/<split>/<patch>/<name>.wav (48 kHz stereo, 24-bit), the matching MIDI under
<data>/midi/, and <data>/manifest/<patch>.jsonl with one line per render (paths relative to <data>).
"""
import argparse
import json
import time
from pathlib import Path

import soundfile as sf

from kontakt import SAMPLE_RATE, check, load_kontakt, render, restore, wait_until_loaded
from patches import LIBRARY, PATCHES
from phrases import LEVELS, level_events, load_calibration, make_phrase, write_midi

SPLIT_SEED = {"train": 100000, "val": 200000, "test": 300000}
MODE_SEED = {"separate": 0, "fingered": 10000, "bowed": 20000}
REPEAT_LEVEL = 2

parser = argparse.ArgumentParser()
parser.add_argument("patch", choices=sorted(PATCHES))
parser.add_argument("--train", type=int, default=40)
parser.add_argument("--val", type=int, default=4)
parser.add_argument("--test", type=int, default=6)
parser.add_argument("--data", default="data")
args = parser.parse_args()

data = Path(args.data)
calibration = load_calibration()
state_path = Path(__file__).with_name("states") / f"{args.patch}.bin"
state = state_path.read_bytes()

jobs = []  # (split, phrase, level, repeat)
for split in ("train", "val", "test"):
    for mode in PATCHES[args.patch]["modes"]:
        for i in range(getattr(args, split)):
            phrase = make_phrase(SPLIT_SEED[split] + MODE_SEED[mode] + i, mode)
            jobs += [(split, phrase, level, False) for level in range(len(LEVELS))]
            if split == "test" and mode != "separate":
                jobs.append((split, phrase, REPEAT_LEVEL, True))

t0 = time.time()
plugin = load_kontakt(state_path)
wait_until_loaded(plugin)
print(f"{args.patch}: Kontakt ready after {time.time() - t0:.0f} s; {len(jobs)} renders", flush=True)

manifest_path = data / "manifest" / f"{args.patch}.jsonl"
manifest_path.parent.mkdir(parents=True, exist_ok=True)
t0, audio_seconds, problems = time.time(), 0.0, 0
with open(manifest_path, "w") as manifest:
    for k, (split, phrase, level, repeat) in enumerate(jobs):
        name = f"{phrase['mode']}_{phrase['seed']}_L{level}" + ("_repeat" if repeat else "")
        msgs = level_events(phrase, args.patch, calibration, level)
        midi_path = data / "midi" / split / args.patch / f"{name}.mid"
        wav_path = data / "audio" / split / args.patch / f"{name}.wav"
        write_midi(msgs, midi_path)
        restore(plugin, state)
        audio = render(plugin, msgs, phrase["end"])
        wav_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(wav_path, audio.T, SAMPLE_RATE, subtype="PCM_24")
        result = check(audio, msgs)
        problems += bool(result["silent"] or result["clipped"] or result["flagged_notes"])
        audio_seconds += audio.shape[1] / SAMPLE_RATE
        manifest.write(json.dumps({
            "split": split, "patch": args.patch, "library": LIBRARY[args.patch], "mode": phrase["mode"],
            "seed": phrase["seed"], "level": level, "offset": LEVELS[level], "repeat": repeat,
            "curve": phrase["curve"]["shape"],
            "wav": str(wav_path.relative_to(data)), "midi": str(midi_path.relative_to(data)),
            "notes": phrase["notes"], **result,
        }) + "\n")
        if (k + 1) % 50 == 0 or k + 1 == len(jobs):
            print(f"  {k + 1}/{len(jobs)} renders, {audio_seconds / 60:.0f} min of audio in "
                  f"{time.time() - t0:.0f} s, {problems} with check warnings", flush=True)
