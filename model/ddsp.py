"""DDSP synthesizer conditioned on pitch, loudness and a phrase-level tone vector.

A neural network turns per-frame pitch and loudness (100 frames/s) plus one tone vector per
phrase into synthesizer settings: overall harmonic amplitude, the balance between harmonics,
and filtered-noise band levels. A reverb whose shape is predicted from the tone vector is added
last (each library was recorded in a different room). The synthesizer produces 16 kHz audio,
and every step is differentiable, so the network trains on a spectral loss against real audio.

The intensity edit: keep pitch and tone vector from the input, change the loudness curve.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

SAMPLE_RATE = 16000
HOP = 160
N_HARMONICS = 40  # enough to reach 8 kHz from the violin's lowest note (G3, 196 Hz)
N_NOISE = 65
REVERB_SECONDS = 1.0
REVERB_BAND_EDGES = [0, 125, 250, 500, 1000, 2000, 3000, 4500, 8000]


def exp_sigmoid(x, exponent=10.0, max_value=2.0, threshold=1e-7):
    """Positive output with a wide dynamic range (from the DDSP paper)."""
    return max_value * torch.sigmoid(x) ** math.log(exponent) + threshold


def mlp(n_in, hidden, layers=3):
    mods = []
    for k in range(layers):
        mods += [nn.Linear(n_in if k == 0 else hidden, hidden), nn.LayerNorm(hidden), nn.LeakyReLU()]
    return nn.Sequential(*mods)


def upsample(x, n_samples):
    """(batch, frames, channels) -> (batch, n_samples, channels), linear interpolation."""
    return F.interpolate(x.transpose(1, 2), size=n_samples, mode="linear", align_corners=False).transpose(1, 2)


def harmonic_synth(f0, amplitude, distribution, n_samples):
    """Sum of sine waves at whole-number multiples of f0, each with its own amplitude over time."""
    k = torch.arange(1, distribution.shape[-1] + 1, device=f0.device, dtype=f0.dtype)
    distribution = distribution * (f0[..., None] * k < SAMPLE_RATE / 2)  # drop harmonics above 8 kHz
    distribution = distribution / (distribution.sum(-1, keepdim=True) + 1e-7)
    amps = upsample(amplitude * distribution, n_samples)
    f0_up = upsample(f0[..., None], n_samples)[..., 0]
    phase = 2 * math.pi * torch.cumsum(f0_up / SAMPLE_RATE, dim=1)
    return (torch.sin(phase[..., None] * k) * amps).sum(-1)


def filtered_noise(magnitudes, n_samples):
    """White noise shaped per frame by a filter with the given band magnitudes (linear frequency)."""
    b, t, n_bands = magnitudes.shape
    ir = torch.fft.irfft(magnitudes.to(torch.complex64), dim=-1)  # zero-phase impulse response
    size = ir.shape[-1]
    ir = torch.roll(ir, size // 2, dims=-1) * torch.hann_window(size, device=ir.device)
    noise = torch.rand(b, t, HOP, device=magnitudes.device) * 2 - 1
    length = HOP + size - 1
    n_fft = 2 ** math.ceil(math.log2(length))
    frames = torch.fft.irfft(torch.fft.rfft(noise, n_fft) * torch.fft.rfft(ir, n_fft), n_fft)[..., :length]
    out = F.fold(frames.transpose(1, 2), output_size=(1, (t - 1) * HOP + length),
                 kernel_size=(1, length), stride=(1, HOP))
    return out.reshape(b, -1)[:, size // 2: size // 2 + n_samples]


def fft_convolve(audio, ir):
    n = audio.shape[-1] + ir.shape[-1] - 1
    n_fft = 2 ** math.ceil(math.log2(n))
    return torch.fft.irfft(torch.fft.rfft(audio, n_fft) * torch.fft.rfft(ir, n_fft), n_fft)[..., : audio.shape[-1]]


class Reverb(nn.Module):
    """Decaying band-limited noise as the room's impulse response; gain and decay per band from the tone vector."""

    def __init__(self, tone_dim):
        super().__init__()
        n_bands = len(REVERB_BAND_EDGES) - 1
        self.net = nn.Sequential(nn.Linear(tone_dim, 128), nn.LeakyReLU(), nn.Linear(128, 2 * n_bands))
        nn.init.constant_(self.net[-1].bias[:n_bands], -3.0)  # start with little reverb
        length = int(REVERB_SECONDS * SAMPLE_RATE)
        g = torch.Generator().manual_seed(0)
        spec = torch.fft.rfft(torch.randn(length, generator=g))
        freqs = torch.fft.rfftfreq(length, 1 / SAMPLE_RATE)
        bases = [torch.fft.irfft(spec * ((freqs >= lo) & (freqs < hi)), length)
                 for lo, hi in zip(REVERB_BAND_EDGES[:-1], REVERB_BAND_EDGES[1:])]
        bases = torch.stack(bases)
        self.register_buffer("bases", bases / bases.std(dim=1, keepdim=True))
        self.register_buffer("t", torch.arange(length) / SAMPLE_RATE)

    def forward(self, tone, audio):
        p = self.net(tone)
        n = self.bases.shape[0]
        gain = exp_sigmoid(p[:, :n]) * 0.01
        decay = 0.05 + 1.5 * torch.sigmoid(p[:, n:])  # seconds
        ir = (gain[..., None] * torch.exp(-self.t / decay[..., None]) * self.bases).sum(1)
        ir = ir * (self.t > 0)  # the dry sound is added separately
        return audio + fft_convolve(audio, ir)


class DDSP(nn.Module):
    def __init__(self, tone_dim=60, hidden=512):
        super().__init__()
        self.f0_mlp = mlp(1, hidden)
        self.ld_mlp = mlp(1, hidden)
        self.tone_mlp = mlp(tone_dim, hidden)
        self.gru = nn.GRU(3 * hidden, hidden, batch_first=True)
        self.out_mlp = mlp(3 * hidden, hidden)
        self.proj = nn.Linear(hidden, 1 + N_HARMONICS + N_NOISE)
        self.reverb = Reverb(tone_dim)
        # Input normalization, set from the training data by set_stats().
        self.register_buffer("ld_mean", torch.tensor(0.0))
        self.register_buffer("ld_std", torch.tensor(1.0))
        self.register_buffer("tone_mean", torch.zeros(tone_dim))
        self.register_buffer("tone_std", torch.ones(tone_dim))

    def set_stats(self, ld_mean, ld_std, tone_mean, tone_std):
        self.ld_mean.fill_(ld_mean)
        self.ld_std.fill_(ld_std)
        self.tone_mean.copy_(torch.as_tensor(tone_mean))
        self.tone_std.copy_(torch.as_tensor(tone_std))

    def forward(self, f0, loudness, tone):
        """f0 in Hz and loudness in dB: (batch, frames). tone: (batch, tone_dim), raw. Returns (batch, frames*HOP)."""
        t = f0.shape[1]
        midi = 12 * torch.log2(f0.clamp(min=20) / 440) + 69
        a = self.f0_mlp((midi / 127)[..., None])
        b = self.ld_mlp(((loudness - self.ld_mean) / self.ld_std)[..., None])
        tone = (tone - self.tone_mean) / self.tone_std
        c = self.tone_mlp(tone)[:, None].expand(-1, t, -1)
        h, _ = self.gru(torch.cat([a, b, c], -1))
        p = self.proj(self.out_mlp(torch.cat([h, a, b], -1)))
        amplitude = exp_sigmoid(p[..., :1])
        distribution = exp_sigmoid(p[..., 1:1 + N_HARMONICS])
        noise = exp_sigmoid(p[..., 1 + N_HARMONICS:] - 5.0)
        n = t * HOP
        audio = harmonic_synth(f0, amplitude, distribution, n) + filtered_noise(noise, n)
        return self.reverb(tone, audio)


def spectral_loss(x, y, sizes=(1024, 512, 256, 128, 64)):
    """Multi-resolution spectrogram distance: linear and log magnitudes, at several FFT sizes."""
    loss = 0.0
    for n in sizes:
        w = torch.hann_window(n, device=x.device)
        sx = torch.stft(x, n, n // 4, window=w, return_complex=True).abs()
        sy = torch.stft(y, n, n // 4, window=w, return_complex=True).abs()
        loss = loss + (sx - sy).abs().mean() + (torch.log(sx + 1e-5) - torch.log(sy + 1e-5)).abs().mean()
    return loss
