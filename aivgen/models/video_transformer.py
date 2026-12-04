"""Bidirectional (MaskGIT-style) transformer over per-frame latents.

Conditioning:
  - 5 tag tokens (scene/color/speed/size/bg) + 1 mode token as a prefix
  - endpoint frames can be given (user images encoded by the VAE) and stay fixed
Generation: iterative parallel refinement of masked middle frames.
Trained from scratch on procedurally rendered scenes.
"""
import math
import torch
import torch.nn as nn

from ..config import LATENT_DIM, MAX_FRAMES, VID_D, VID_LAYERS, VID_HEADS, VID_FF, N_PREFIX
from ..tags import FIELDS, N_VALUES, MODE_TEXT, MODE_ENDPOINTS, MODE_FIRST


class VideoGenTransformer(nn.Module):
    # noise-level conditioning (NCSN-style): idx 0..5 = SIGMA_LEVELS low->high, 6 = "fully noisy start"
    N_SIGMA = 8

    def __init__(self, d=VID_D, layers=VID_LAYERS, heads=VID_HEADS, ff=VID_FF,
                 latent=LATENT_DIM, max_frames=MAX_FRAMES, dropout=0.1):
        super().__init__()
        self.d, self.latent, self.max_frames = d, latent, max_frames
        self.proj = nn.Linear(latent, d)
        self.head = nn.Linear(d, latent)
        self.field_emb = nn.Embedding(len(FIELDS), d)
        self.value_emb = nn.Embedding(N_VALUES + 4, d)
        self.mode_emb = nn.Embedding(3, d)   # text-only / endpoints / first-only
        self.flag_emb = nn.Embedding(4, d)   # 0 visible, 1 masked, 2 ep-first, 3 ep-last
        self.sigma_emb = nn.Embedding(self.N_SIGMA, d)
        self.time_mlp = nn.Sequential(nn.Linear(64, d), nn.GELU(), nn.Linear(d, d))
        layer = nn.TransformerEncoderLayer(d, heads, ff, dropout, batch_first=True,
                                           norm_first=True, activation="gelu")
        self.encoder = nn.TransformerEncoder(layer, layers)
        self.norm = nn.LayerNorm(d)

    @staticmethod
    def time_feats(t):
        # continuous sinusoidal features of normalized time t in [0,1]
        half = 32
        freqs = torch.exp(torch.arange(half, device=t.device,
                                       dtype=t.dtype) * (-math.log(1000.0) / half))
        ang = t[..., None] * freqs * 2 * math.pi
        return torch.cat([ang.sin(), ang.cos()], dim=-1)  # [B,n,64]

    def forward(self, guess, mask, t01, cond_ids, mode, sigma_ids=None):
        """guess [B,n,lat], mask [B,n] bool (True=to generate), t01 [B,n],
        cond_ids [B,5] value indices, mode [B] long, sigma_ids [B] long noise level."""
        B, n, _ = guess.shape
        flag = torch.zeros(B, n, dtype=torch.long, device=guess.device)
        flag[mask] = 1
        if mode is not None:
            ep = (mode == MODE_ENDPOINTS)
            fo = (mode == MODE_FIRST)
            flag[:, 0] = torch.where(ep | fo, torch.tensor(2, device=guess.device), flag[:, 0])
            flag[:, -1] = torch.where(ep, torch.tensor(3, device=guess.device), flag[:, -1])
        if sigma_ids is None:
            sigma_ids = torch.zeros(B, dtype=torch.long, device=guess.device)
        tok = (self.proj(guess) + self.flag_emb(flag) + self.sigma_emb(sigma_ids).unsqueeze(1)
               + self.time_mlp(self.time_feats(t01)))
        f = torch.arange(len(FIELDS), device=guess.device).unsqueeze(0).expand(B, -1)
        cond = self.field_emb(f) + self.value_emb(cond_ids)
        prefix = torch.cat([cond, self.mode_emb(mode).unsqueeze(1)], dim=1)
        x = torch.cat([prefix, tok], dim=1)
        x = self.norm(self.encoder(x))
        return self.head(x[:, N_PREFIX:])  # [B,n,latent]
