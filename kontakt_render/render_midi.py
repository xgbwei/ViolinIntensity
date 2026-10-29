"""Render MIDI files through Kontakt using a saved patch state.

Usage:
    python kontakt_render/render_midi.py STATE OUT_DIR file1.mid [file2.mid ...]

Writes OUT_DIR/<name>.wav (32-bit float, stereo) and appends one row per file to
OUT_DIR/render_log.csv with the checks from kontakt.check.
"""
import argparse
import csv
import time
from pathlib import Path

import soundfile as sf

from kontakt import SAMPLE_RATE, check, load_kontakt, read_midi, render, restore, wait_until_loaded

parser = argparse.ArgumentParser()
parser.add_argument("state", help="Kontakt state file from save_state.py")
parser.add_argument("out_dir")
parser.add_argument("midi", nargs="+")
args = parser.parse_args()

out_dir = Path(args.out_dir)
out_dir.mkdir(parents=True, exist_ok=True)
log_path = out_dir / "render_log.csv"

state = Path(args.state).read_bytes()
t = time.time()
plugin = load_kontakt(args.state)
print(f"Kontakt loaded in {time.time() - t:.0f} s")
print(f"Samples ready after {wait_until_loaded(plugin):.0f} s")

fields = ["file", "state", "seconds", "silent", "peak_db", "clipped", "notes",
          "median_note_db", "quietest_note_db", "flagged_notes"]
new_log = not log_path.exists()
with open(log_path, "a", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    if new_log:
        writer.writeheader()
    for midi_path in map(Path, args.midi):
        restore(plugin, state)
        messages, end_time = read_midi(midi_path)
        audio = render(plugin, messages, end_time)
        sf.write(out_dir / f"{midi_path.stem}.wav", audio.T, SAMPLE_RATE, subtype="FLOAT")
        result = check(audio, messages)
        writer.writerow({"file": midi_path.name, "state": Path(args.state).name,
                         "seconds": round(audio.shape[1] / SAMPLE_RATE, 2), **result})
        f.flush()
        warn = "  CHECK" if result["silent"] or result["clipped"] or result["flagged_notes"] else ""
        print(f"{midi_path.name}: peak {result['peak_db']} dB, "
              f"{result['notes']} notes, flagged {result['flagged_notes']}{warn}")
