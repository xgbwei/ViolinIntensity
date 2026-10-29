"""Resynthesize a rendered phrase with a trained model, optionally with an intensity edit.

The edit keeps pitch and the tone vector from the input and shifts its loudness curve by
--shift-db (positive = louder playing). --shift-db 0 is the no-edit reconstruction.

Usage:
    python model/resynth.py runs/A_ni/ckpt_best.pt data/features/val/stradivari/fingered_210000_L1.npz out.wav [--shift-db 6]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ddsp import DDSP, SAMPLE_RATE


def load_model(ckpt_path, device="cpu"):
    ck = torch.load(ckpt_path, map_location=device)
    tone_dim = ck["model"]["tone_mean"].shape[0]
    model = DDSP(tone_dim=tone_dim).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    return model, ck["step"]


def resynthesize(model, features, shift_db=0.0, device="cpu"):
    f0 = torch.as_tensor(features["f0"], device=device)[None]
    ld = torch.as_tensor(features["loudness"], device=device)[None] + shift_db
    tone = torch.as_tensor(features["tone"], device=device)[None]
    with torch.no_grad():
        return model(f0, ld, tone)[0].cpu().numpy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("ckpt")
    parser.add_argument("features")
    parser.add_argument("out")
    parser.add_argument("--shift-db", type=float, default=0.0)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    model, step = load_model(args.ckpt, args.device)
    audio = resynthesize(model, np.load(args.features), args.shift_db, args.device)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    sf.write(args.out, audio, SAMPLE_RATE, subtype="FLOAT")
    print(f"step {step}: wrote {args.out}, peak {np.abs(audio).max():.3f}")


if __name__ == "__main__":
    main()
