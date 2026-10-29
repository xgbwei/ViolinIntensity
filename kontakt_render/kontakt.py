"""Load Kontakt in pedalboard, restore a saved patch state, and render MIDI files to audio.

pedalboard reloads instrument plugins from scratch on every call unless reset=False,
which would make Kontakt reload its samples each time. Every render here passes
reset=False and clears notes itself instead.
"""
import time
from pathlib import Path

import mido
import numpy as np
from pedalboard import load_plugin

KONTAKT_PATH = "/Library/Audio/Plug-Ins/VST3/Kontakt 8.vst3"
SAMPLE_RATE = 48000
BUFFER_SIZE = 512
TAIL_SECONDS = 2.0
LOWEST_NOTE = 55  # G3, the violin's open G string; lower notes are keyswitches

# All Sound Off (CC120) and All Notes Off (CC123) on every channel.
_ALL_OFF = [
    mido.Message("control_change", channel=ch, control=cc, value=0)
    for ch in range(16)
    for cc in (120, 123)
]


def load_kontakt(state_path=None):
    plugin = load_plugin(KONTAKT_PATH)
    if state_path is not None:
        plugin.raw_state = Path(state_path).read_bytes()
    return plugin


def save_state(plugin, state_path):
    state_path = Path(state_path)
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state_path.write_bytes(plugin.raw_state)


def read_midi(path):
    """Return the file's channel messages with absolute times in seconds, and the last event time."""
    t = 0.0
    messages = []
    for msg in mido.MidiFile(path):
        t += msg.time
        if not msg.is_meta:
            messages.append(msg.copy(time=t))
    return messages, t


def _play(plugin, messages, duration):
    return plugin(
        messages,
        duration=duration,
        sample_rate=SAMPLE_RATE,
        num_channels=2,
        buffer_size=BUFFER_SIZE,
        reset=False,
    )


def process_until(plugin, stop, chunk_seconds=0.02):
    """Feed Kontakt empty audio blocks at about real-time speed until stop (a threading.Event) is set.

    Kontakt runs instrument scripts on the audio thread, which a DAW keeps running even when
    idle. Without this, scripts stall while the editor window is open (for example, Stradivari
    fills only its first articulation slot).
    """
    while not stop.is_set():
        _play(plugin, [], chunk_seconds)
        time.sleep(chunk_seconds)


def flush(plugin):
    """Stop all notes and let release tails die out so the next render starts from silence."""
    _play(plugin, _ALL_OFF, TAIL_SECONDS)


def restore(plugin, state):
    """Reload a saved state (bytes) so every render starts from the same patch state.

    Without this, the patch's cycle through alternate recordings carries over between files
    and the same MIDI renders differently. With it, separate-note renders are identical;
    legato renders still vary at random (Stradivari, tested October 28).
    """
    plugin.raw_state = state
    flush(plugin)


def render(plugin, messages, end_time):
    """Render messages (absolute .time in seconds) plus a tail after the last event. Returns (channels, samples)."""
    audio = _play(plugin, messages, end_time + TAIL_SECONDS)
    flush(plugin)
    return audio


def wait_until_loaded(plugin, note=67, timeout=600.0):
    """Kontakt loads samples in the background after a state is restored.

    Play a test note until it makes sound. Returns the seconds waited.
    """
    test = [
        mido.Message("control_change", control=1, value=80),
        mido.Message("control_change", control=11, value=100),
        mido.Message("note_on", note=note, velocity=100, time=0.05),
    ]
    start = time.time()
    while time.time() - start < timeout:
        audio = _play(plugin, test, 1.0)
        flush(plugin)
        if np.abs(audio).max() > 1e-3:
            return time.time() - start
        time.sleep(1.0)
    raise TimeoutError(f"Kontakt made no sound within {timeout:.0f} s; is a patch loaded?")


def _db(x):
    return float(20 * np.log10(max(float(x), 1e-10)))


def note_spans(messages):
    """(note, start, end) for every note, pairing note-ons with the next note-off of the same pitch."""
    open_notes = {}
    spans = []
    for msg in messages:
        if msg.type == "note_on" and msg.velocity > 0:
            open_notes[(msg.channel, msg.note)] = msg.time
        elif msg.type in ("note_off", "note_on"):
            start = open_notes.pop((msg.channel, msg.note), None)
            if start is not None:
                spans.append((msg.note, start, msg.time))
    return sorted(spans, key=lambda s: s[1])


def check(audio, messages, quiet_db=30.0, silent_db=-60.0):
    """Summary checks on a render: silence, peak level, clipping, and notes much quieter than the file's median note.

    A note more than quiet_db below the median note level is flagged as possibly missing.
    """
    mono = audio.mean(axis=0)
    levels = []
    playable = [s for s in note_spans(messages) if s[0] >= LOWEST_NOTE]  # skip silent keyswitch notes
    for note, start, end in playable:
        a, b = int(start * SAMPLE_RATE), int(end * SAMPLE_RATE)
        seg = mono[a:b]
        levels.append((note, start, _db(np.sqrt(np.mean(seg**2))) if len(seg) else -200.0))
    median = float(np.median([lv for _, _, lv in levels])) if levels else -200.0
    flagged = [(note, round(start, 3)) for note, start, lv in levels if lv < median - quiet_db]
    peak = float(np.abs(audio).max())
    return {
        "silent": _db(peak) < silent_db,
        "peak_db": round(_db(peak), 2),
        "clipped": peak >= 1.0,
        "notes": len(levels),
        "median_note_db": round(median, 2),
        "quietest_note_db": round(min((lv for _, _, lv in levels), default=-200.0), 2),
        "flagged_notes": flagged,
    }
