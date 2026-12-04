"""Train the frame VAE from scratch on procedurally rendered scene frames."""
import math
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from aivgen.models.vae import FrameVAE
from aivgen.scenes import SceneVideo
from aivgen.tags import random_tags
from aivgen.config import CKPT_DIR, RES

STEPS = 3500
BATCH = 32
LR = 2e-4


def sample_batch(rng, bs):
    xs = np.empty((bs, 3, RES, RES), np.float32)
    for b in range(bs):
        tags = random_tags(rng)
        sv = SceneVideo(tags, seed=int(rng.integers(1 << 31)))
        i = int(rng.integers(0, 80))
        f = sv.frame(i, 80)  # [64,64,3] uint8
        xs[b] = f.transpose(2, 0, 1).astype(np.float32) / 255.0
    return torch.from_numpy(xs)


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
        loss = torch.nn.functional.mse_loss(xhat, x)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if step % 100 == 0 or step == 1:
            msg = f"step {step}/{STEPS} loss {loss.item():.5f} lr {sched.get_last_lr()[0]:.2e} {time.time()-t0:.0f}s"
            print(msg); log.write(msg + "\n"); log.flush()
        if step % 1000 == 0 or step == STEPS:
            torch.save({"model": model.state_dict()}, os.path.join(CKPT_DIR, "vae.pt"))
    log.close()
    print("VAE training done")


if __name__ == "__main__":
    main()
