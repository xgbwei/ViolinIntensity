"""Open Kontakt's window so a patch can be loaded and set up by hand, then save Kontakt's state.

Usage:
    python kontakt_render/save_state.py kontakt_render/states/stradivari.bin
    python kontakt_render/save_state.py NEW.bin --from OLD.bin   # start from a saved state
"""
import argparse
import threading

from kontakt import load_kontakt, process_until, save_state

parser = argparse.ArgumentParser()
parser.add_argument("out", help="where to write the state file")
parser.add_argument("--from", dest="start", help="state file to open first")
args = parser.parse_args()

plugin = load_kontakt(args.start)

# Keep Kontakt's audio thread running while the window is open, as a DAW would.
stop = threading.Event()
audio_thread = threading.Thread(target=process_until, args=(plugin, stop), daemon=True)
audio_thread.start()

print("Kontakt window is open. Load and set up the patch, then close the window to save.")
plugin.show_editor()
stop.set()
audio_thread.join()

save_state(plugin, args.out)
print(f"Saved {len(plugin.raw_state)} bytes to {args.out}")
