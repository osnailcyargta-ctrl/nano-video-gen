"""Convolutional frame autoencoder: 80x80x3 <-> 128-d latent per frame.
Input frames are rendered at 64x64 then Lanczos-upscaled to 80x80.
Trained from scratch. No pretrained weights anywhere."""
import torch
import torch.nn as nn

from ..config import LATENT_DIM, RES


class FrameVAE(nn.Module):
    def __init__(self, latent=LATENT_DIM):
        super().__init__()
        self.latent = latent
        s8 = RES // 8                       # 80 -> 10 spatial after 3 /2 strides
        c1, c2, c3 = 64, 128, 256
        self.enc = nn.Sequential(
            nn.Conv2d(3, c1, 4, 2, 1), nn.ReLU(),    # 80 -> 40
            nn.Conv2d(c1, c2, 4, 2, 1), nn.ReLU(),   # 40 -> 20
            nn.Conv2d(c2, c3, 4, 2, 1), nn.ReLU(),   # 20 -> 10
        )
        self.to_latent = nn.Linear(c3 * s8 * s8, latent)
        self.from_latent = nn.Linear(latent, c3 * s8 * s8)
        self.dec = nn.Sequential(
            nn.ConvTranspose2d(c3, c2, 4, 2, 1), nn.ReLU(),   # 10 -> 20
            nn.ConvTranspose2d(c2, c1, 4, 2, 1), nn.ReLU(),   # 20 -> 40
            nn.ConvTranspose2d(c1, 3, 4, 2, 1), nn.Sigmoid(), # 40 -> 80
        )

    def encode(self, x):        # x in [0,1], [B,3,RES,RES]
        h = self.enc(x)
        return self.to_latent(h.flatten(1))

    def decode(self, z):        # -> [B,3,RES,RES] in [0,1]
        s8 = RES // 8
        h = self.from_latent(z).view(-1, 256, s8, s8)
        return self.dec(h)

    def forward(self, x):
        z = self.encode(x)
        return self.decode(z), z
