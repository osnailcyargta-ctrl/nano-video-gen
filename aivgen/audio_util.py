"""STFT / mel / Griffin-Lim utilities implemented with plain torch (no torchaudio)."""
import numpy as np
import torch
import torch.nn.functional as F

from .config import AUDIO_SR, AUDIO_N_FFT, AUDIO_HOP, AUDIO_N_MEL, AUDIO_FMIN, AUDIO_FMAX


def mel_filterbank(sr=AUDIO_SR, n_fft=AUDIO_N_FFT, n_mel=AUDIO_N_MEL,
                   fmin=AUDIO_FMIN, fmax=AUDIO_FMAX):
    n_bins = n_fft // 2 + 1
    def hz2mel(f): return 2595.0 * np.log10(1.0 + f / 700.0)
    def mel2hz(m): return 700.0 * (10 ** (m / 2595.0) - 1.0)
    mels = np.linspace(hz2mel(fmin), hz2mel(fmax), n_mel + 2)
    freqs = mel2hz(mels)
    bins = np.floor((n_fft + 1) * freqs / sr).astype(int)
    fb = np.zeros((n_mel, n_bins))
    for i in range(n_mel):
        l, c, r = bins[i], bins[i + 1], bins[i + 2]
        c = max(c, l + 1); r = max(r, c + 1)
        for k in range(l, c):
            fb[i, k] = (k - l) / (c - l)
        for k in range(c, r):
            fb[i, k] = (r - k) / (r - c)
    return fb.astype(np.float32)


def pinv_mel(fb):
    return np.linalg.pinv(fb).astype(np.float32)  # [n_bins, n_mel]


class MelFront:
    """Shared mel front-end for training and inference."""
    def __init__(self, norm=None):
        self.fb = torch.tensor(mel_filterbank())          # [n_mel, bins]
        self.pinv = torch.tensor(pinv_mel(mel_filterbank()))
        self.window = torch.hann_window(AUDIO_N_FFT)
        self.norm = norm or {"mean": 0.0, "std": 1.0}

    def logmel(self, wav):
        """wav: torch 1-D -> log-mel [T_frames, n_mel] (raw, un-normalized)."""
        spec = torch.stft(wav, AUDIO_N_FFT, AUDIO_HOP, window=self.window,
                          return_complex=True, center=True)
        mag = spec.abs() ** 2                              # power [bins, T]
        mel = self.fb @ mag + 1e-6
        return torch.log(mel).T                            # [T, n_mel]

    def normalize(self, lm):
        return (lm - self.norm["mean"]) / self.norm["std"]

    def denormalize(self, lm):
        return lm * self.norm["std"] + self.norm["mean"]

    @torch.no_grad()
    def mel_to_wav(self, mel_norm):
        """mel_norm [T, n_mel] normalized -> waveform 1-D (Griffin-Lim)."""
        mel = torch.relu(self.denormalize(mel_norm).T).cpu()      # [n_mel, T] log-power mel
        mag = torch.relu(self.pinv @ (torch.exp(mel) - 1e-6))     # approximate linear power
        mag = mag.clamp_min(1e-8)
        T = mag.shape[1]
        phase = torch.rand(mag.shape) * 2 * torch.pi - torch.pi
        for _ in range(48):
            spec = torch.complex(mag * phase.cos(), mag * phase.sin())
            wav = torch.istft(spec, AUDIO_N_FFT, AUDIO_HOP, window=self.window,
                              center=True, length=(T - 1) * AUDIO_HOP + AUDIO_N_FFT)
            spec2 = torch.stft(wav, AUDIO_N_FFT, AUDIO_HOP, window=self.window,
                               return_complex=True, center=True)
            phase = torch.angle(spec2)[:, :T]
        wav = torch.istft(torch.complex(mag * phase.cos(), mag * phase.sin()),
                          AUDIO_N_FFT, AUDIO_HOP, window=self.window, center=True,
                          length=(T - 1) * AUDIO_HOP + AUDIO_N_FFT)
        peak = wav.abs().max().clamp_min(1e-8)
        return (wav / peak * 0.9).numpy()
