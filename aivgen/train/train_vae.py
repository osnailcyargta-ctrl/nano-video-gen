"""Train the frame VAE from scratch on procedurally rendered scene frames."""
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from aivgen.models.vae import FrameVAE
from aivgen.scenes import SceneVideo
from aivgen.tags import random_tags
from aivgen.config import CKPT_DIR, RES, MAX_FRAMES

STEPS = 3000
BATCH = 24
LR = 2e-4
GRAD_W = 0.5    # weight of the image-gradient L1 loss
MINE_W = 15.0   # extra weight on the worst 5% pixels (hard-example mining)
MINE_Q = 0.95


def sample_batch(rng, bs):
    xs = np.empty((bs, 3, RES, RES), np.float32)
    for b in range(bs):
        tags = random_tags(rng)
        sv = SceneVideo(tags, seed=int(rng.integers(1 << 31)))
        i = int(rng.integers(0, MAX_FRAMES))
        f = sv.frame(i, MAX_FRAMES)  # [RES,RES,3] uint8
        xs[b] = f.transpose(2, 0, 1).astype(np.float32) / 255.0
    return torch.from_numpy(xs)


def recon_loss(xhat, x):
    """Hard-mined MSE + gradient L1.

    Plain MSE lets a small bright object (~2-3% of pixels) be averaged away:
    the encoder simply never allocates latent dims to it. Fix: each step,
    pixels in the top (1-MINE_Q) of squared error (i.e. the object, once the
    smooth background is learned) get MINE_W x weight. This forces the
    encoder to carry the object through the bottleneck."""
    err = ((xhat - x) ** 2).mean(1, keepdim=True)              # [B,1,H,W]
    B = err.size(0)
    flat = err.view(B, -1)
    thr = torch.quantile(flat, MINE_Q, dim=1).view(B, 1, 1, 1)
    w = 1.0 + MINE_W * (err > thr).float()
    mined = (w * err).mean()
    gx_t, gy_t = x[:, :, 1:, :] - x[:, :, :-1, :], x[:, :, :, 1:] - x[:, :, :, :-1]
    gx_p, gy_p = xhat[:, :, 1:, :] - xhat[:, :, :-1, :], xhat[:, :, :, 1:] - xhat[:, :, :, :-1]
    g = (gx_t - gx_p).abs().mean() + (gy_t - gy_p).abs().mean()
    loss = mined + GRAD_W * g
    mse = err.mean()
    return loss, mse, g


def main():
    os.makedirs(CKPT_DIR, exist_ok=True)
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    model = FrameVAE()
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS, eta_min=LR * 0.1)
    log = open(os.path.join(CKPT_DIR, "train_vae.log"), "w")
    t0 = time.time()
    for step in range(1, STEPS + 1):
        x = sample_batch(rng, BATCH)
        xhat, z = model(x)
        loss, mse, g = recon_loss(xhat, x)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if step % 100 == 0 or step == 1:
            msg = f"step {step}/{STEPS} loss {loss.item():.5f} mse {mse.item():.5f} grad {g.item():.4f} lr {sched.get_last_lr()[0]:.2e} {time.time()-t0:.0f}s"
            print(msg); log.write(msg + "\n"); log.flush()
        if step % 1000 == 0 or step == STEPS:
            torch.save({"model": model.state_dict()}, os.path.join(CKPT_DIR, "vae.pt"))
    log.close()
    print("VAE training done")


if __name__ == "__main__":
    main()
