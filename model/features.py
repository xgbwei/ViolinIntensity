"""Audio features shared by calibration, feature extraction and the model.

All features use 16 kHz mono audio and 100 frames per second (hop of 160 samples).
"""
import numpy as np
import torch
import torchaudio

SAMPLE_RATE = 16000
HOP = 160
FRAME_RATE = SAMPLE_RATE // HOP
N_FFT = 2048
N_MFCC = 30


def to_model_audio(audio, sample_rate):
    """(channels, samples) or (samples,) array at any rate -> mono float32 tensor at 16 kHz."""
    x = torch.as_tensor(np.asarray(audio, dtype=np.float32))
    if x.ndim == 2:
        x = x.mean(dim=0)
    if sample_rate != SAMPLE_RATE:
        x = torchaudio.functional.resample(x, sample_rate, SAMPLE_RATE)
    return x


def _a_weighting_db(freqs):
    f2 = np.asarray(freqs, dtype=np.float64) ** 2
    ra = (12194.0**2 * f2**2) / ((f2 + 20.6**2) * np.sqrt((f2 + 107.7**2) * (f2 + 737.9**2)) * (f2 + 12194.0**2))
    return 20 * np.log10(np.maximum(ra, 1e-20)) + 2.0


def loudness_db(audio):
    """A-weighted loudness per frame in dB: the power spectrum weighted by human hearing sensitivity.

    audio: 1-D tensor at 16 kHz. Returns a 1-D tensor with len(audio) // HOP frames.
    """
    window = torch.hann_window(N_FFT, device=audio.device)
    spec = torch.stft(audio, N_FFT, HOP, window=window, return_complex=True).abs() ** 2
    freqs = np.fft.rfftfreq(N_FFT, 1 / SAMPLE_RATE)
    weight = torch.as_tensor(10 ** (_a_weighting_db(freqs) / 10), dtype=spec.dtype, device=audio.device)
    power = (spec * weight[:, None]).sum(dim=0) / window.pow(2).sum()
    return (10 * torch.log10(power + 1e-12))[: len(audio) // HOP]


def mfcc(audio):
    """MFCCs (a standard compact summary of tone color) per frame: (frames, N_MFCC)."""
    transform = torchaudio.transforms.MFCC(
        sample_rate=SAMPLE_RATE, n_mfcc=N_MFCC,
        melkwargs={"n_fft": 1024, "hop_length": HOP, "n_mels": 128, "f_min": 30.0, "f_max": 8000.0},
    ).to(audio.device)
    return transform(audio).T[: len(audio) // HOP]


def pitch(audio, device="cpu"):
    """Pitch in Hz and periodicity (0-1, how clearly pitched) per frame, from the CREPE pitch tracker.

    Uses CREPE's small model: on a Stradivari test scale it was ~25x faster than real time on the
    Apple GPU and within a median 9 cents of the full model. Use the same tracker everywhere.
    """
    import torchcrepe

    f0, periodicity = torchcrepe.predict(
        audio[None], SAMPLE_RATE, hop_length=HOP, fmin=150.0, fmax=2500.0, model="tiny",
        return_periodicity=True, batch_size=2048, device=device,
    )
    n = len(audio) // HOP
    return f0[0, :n].cpu(), periodicity[0, :n].cpu()
