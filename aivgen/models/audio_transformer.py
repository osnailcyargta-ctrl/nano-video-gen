"""Tiny causal (GPT-style) transformer over log-mel audio frames.
Trained from scratch on REAL field recordings (CC-licensed, see audio_dataset/credits.json).
Generation: autoregressive mel frames -> Griffin-Lim -> waveform."""
import math
import torch
import torch.nn as nn

from ..config import AUD_D, AUD_LAYERS, AUD_HEADS, AUD_FF, AUDIO_CTX


class AudioTransformer(nn.Module):
    def __init__(self, n_mel=64, n_cls=6, d=AUD_D, layers=AUD_LAYERS, heads=AUD_HEADS,
                 ff=AUD_FF, dropout=0.1):
        super().__init__()
        self.tok = nn.Linear(n_mel, d)
        self.cls_emb = nn.Embedding(n_cls + 1, d)  # +1 = silence/none
        self.sos_emb = nn.Parameter(torch.zeros(d))
        self.time_mlp = nn.Sequential(nn.Linear(64, d), nn.GELU(), nn.Linear(d, d))
        layer = nn.TransformerEncoderLayer(d, heads, ff, dropout, batch_first=True,
                                           norm_first=True, activation="gelu")
        self.encoder = nn.TransformerEncoder(layer, layers)
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, n_mel)

    @staticmethod
    def time_feats(t):
        half = 32
        freqs = torch.exp(torch.arange(half, device=t.device,
                                       dtype=t.dtype) * (-math.log(100.0) / half))
        ang = t[..., None] * freqs * 2 * math.pi
        return torch.cat([ang.sin(), ang.cos()], dim=-1)

    def forward(self, x, cls, t_sec, sos=False):
        """x [B,T,n_mel] input frames, cls [B], t_sec [B,T] absolute seconds."""
        B, T, _ = x.shape
        tok = self.tok(x) + self.time_mlp(self.time_feats(t_sec))
        tok[:, 0] = tok[:, 0] + self.sos_emb if sos else tok[:, 0]
        tok = tok + self.cls_emb(cls).unsqueeze(1)
        causal = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), 1)
        h = self.norm(self.encoder(tok, mask=causal))
        return self.head(h)  # predicts same positions; shift externally for next-frame loss
