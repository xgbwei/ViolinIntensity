"""Compute model inputs for every rendered file in <data>/manifest/*.jsonl.

For each render: 16 kHz mono audio, pitch (CREPE), periodicity, A-weighted loudness, and
tone features (MFCC mean and spread over the clearly pitched frames).

Each patch gets one fixed gain so that its loudest calibrated level (calibration top_db) lands
at TOP_TARGET_DB. Without this the model would read a quietly recorded library as soft playing.

Usage:
    python model/extract.py [--data data] [--device mps] [--patches stradivari guarneri ...]
Writes <data>/features/<split>/<patch>/<name>.npz
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import loudness_db, mfcc, pitch, to_model_audio

CALIBRATION = Path(__file__).resolve().parent.parent / "kontakt_render" / "calibration.json"
TOP_TARGET_DB = -2.0  # close to Stradivari's own top level, so e-instruments gains stay near 0 dB


def patch_gain_db(calibration, patch):
    tops = [m["top_db"] for m in calibration[patch].values()]
    return TOP_TARGET_DB - float(np.mean(tops))


def fill_unpitched(f0, periodicity, threshold=0.3):
    """Replace pitch in unpitched frames (silence, noise) by interpolating from pitched neighbours."""
    voiced = periodicity >= threshold
    if voiced.sum() < 2:
        return f0
    idx = np.arange(len(f0))
    return np.interp(idx, idx[voiced], f0[voiced])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--patches", nargs="*")
    args = parser.parse_args()

    data = Path(args.data)
    calibration = json.loads(CALIBRATION.read_text())
    records = []
    for path in sorted((data / "manifest").glob("*.jsonl")):
        if args.patches and path.stem not in args.patches:
            continue
        records += [json.loads(line) for line in path.read_text().splitlines()]

    t0 = time.time()
    for k, r in enumerate(records):
        name = Path(r["wav"]).stem
        out = data / "features" / r["split"] / r["patch"] / f"{name}.npz"
        if out.exists():
            continue
        # Build the path from --data: manifest paths are relative to wherever render_set.py ran.
        audio, sr = sf.read(data / "audio" / r["split"] / r["patch"] / f"{name}.wav", always_2d=True, dtype="float32")
        gain_db = patch_gain_db(calibration, r["patch"])
        x = to_model_audio(audio.T, sr) * 10 ** (gain_db / 20)
        n = len(x) // 160
        x = x[: n * 160]
        f0, per = pitch(x, device=args.device)
        f0, per = f0.numpy(), per.numpy()
        ld = loudness_db(x).numpy()
        mf = mfcc(x).numpy()
        active = per >= 0.5
        if active.sum() < 10:
            active = ld >= ld.max() - 30
        tone = np.concatenate([mf[active].mean(axis=0), mf[active].std(axis=0)])
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez(out, audio=x.numpy(), f0=fill_unpitched(f0, per).astype(np.float32),
                 periodicity=per.astype(np.float32), loudness=ld.astype(np.float32),
                 tone=tone.astype(np.float32), gain_db=np.float32(gain_db))
        if (k + 1) % 100 == 0:
            print(f"{k + 1}/{len(records)} files, {time.time() - t0:.0f} s", flush=True)
    print(f"done: {len(records)} files, {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
