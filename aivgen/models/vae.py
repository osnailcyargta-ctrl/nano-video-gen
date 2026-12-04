"""Tiny convolutional frame autoencoder: 64x64x3 <-> 128-d latent per frame.
Trained from scratch. No pretrained weights anywhere."""
import torch
import torch.nn as nn

from ..config import LATENT_DIM


class FrameVAE(nn.Module):
    def __init__(self, latent=LATENT_DIM):
        super().__init__()
        self.latent = latent
        self.enc = nn.Sequential(
            nn.Conv2d(3, 48, 4, 2, 1), nn.ReLU(),    # 64 -> 32
            nn.Conv2d(48, 96, 4, 2, 1), nn.ReLU(),   # 32 -> 16
            nn.Conv2d(96, 192, 4, 2, 1), nn.ReLU(),  # 16 -> 8
        )
        self.to_latent = nn.Linear(192 * 8 * 8, latent)
        self.from_latent = nn.Linear(latent, 192 * 8 * 8)
        self.dec = nn.Sequential(
            nn.ConvTranspose2d(192, 96, 4, 2, 1), nn.ReLU(),  # 8 -> 16
            nn.ConvTranspose2d(96, 48, 4, 2, 1), nn.ReLU(),   # 16 -> 32
            nn.ConvTranspose2d(48, 3, 4, 2, 1), nn.Sigmoid(), # 32 -> 64
        )

    def encode(self, x):        # x in [0,1], [B,3,64,64]
        h = self.enc(x)
        return self.to_latent(h.flatten(1))

    def decode(self, z):        # -> [B,3,64,64] in [0,1]
        h = self.from_latent(z).view(-1, 192, 8, 8)
        return self.dec(h)

    def forward(self, x):
        z = self.encode(x)
        return self.decode(z), z
