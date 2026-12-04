"""Train the video generation transformer (MaskGIT-style masked latent prediction)
on pre-encoded scene latents. Three training modes cover text-to-video, first-frame,
and first+last frame (interpolation) conditioning."""
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from aivgen.config import CACHE_DIR, CKPT_DIR, MAX_FRAMES
from aivgen.models.video_transformer import VideoGenTransformer
from aivgen.tags import parse_tag_string, fill_defaults, cond_value_ids, MODE_TEXT, MODE_ENDPOINTS, MODE_FIRST

STEPS = 2600
BATCH = 12
LR = 3e-4
WARM = 300


def main():
    torch.manual_seed(0)
    lat = np.load(os.path.join(CACHE_DIR, "latents.npy"), mmap_mode="r")
    meta = json.load(open(os.path.join(CACHE_DIR, "latents_meta.json")))
    std = meta["std"]
    tags_all = json.load(open(os.path.join(CACHE_DIR, "tags.json")))
    n_vid = len(tags_all)
    cond_ids_all = np.array([cond_value_ids(fill_defaults(parse_tag_string(t))) for t in tags_all],
                            dtype=np.int64)

    model = VideoGenTransformer()
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=STEPS,
                                                pct_start=WARM / STEPS)
    rng = np.random.default_rng(0)
    log = open(os.path.join(CKPT_DIR, "train_video.log"), "w")
    t0 = time.time()
    ema_loss = None
    for step in range(1, STEPS + 1):
        idx = rng.integers(0, n_vid, BATCH)
        true = torch.from_numpy(np.asarray(lat[idx], dtype=np.float32)) / std  # [B,80,128]
        cond = torch.from_numpy(cond_ids_all[idx])
        r = rng.random(BATCH)
        mode = np.where(r < 0.30, MODE_TEXT, np.where(r < 0.85, MODE_ENDPOINTS, MODE_FIRST))
        mode_t = torch.from_numpy(mode.astype(np.int64))

        mask = torch.zeros(BATCH, MAX_FRAMES, dtype=torch.bool)
        # mode TEXT: everything masked
        mask[mode_t == MODE_TEXT] = True
        # mode ENDPOINTS: first & last visible, middles masked (small dropout on endpoints)
        ep = mode_t == MODE_ENDPOINTS
        mask[ep] = True
        if ep.any():
            mask[ep, 0] = torch.from_numpy(rng.random(int(ep.sum())) > 0.02)
            mask[ep, -1] = torch.from_numpy(rng.random(int(ep.sum())) > 0.02)
        # mode FIRST: first visible, rest masked
        fo = mode_t == MODE_FIRST
        mask[fo] = True
        if fo.any():
            mask[fo, 0] = torch.from_numpy(rng.random(int(fo.sum())) > 0.02)
        # random-ratio mode for extra robustness (replace some endpoint-mode samples)
        rr = ep & (rng.random(BATCH) < 0.25)
        if rr.any():
            ratio = rng.uniform(0.3, 0.95, int(rr.sum()))
            mask[rr] = torch.rand((int(rr.sum()), MAX_FRAMES)) < torch.from_numpy(ratio).unsqueeze(1)

        # warm/cold masked inputs
        warm = torch.from_numpy(rng.random((BATCH, MAX_FRAMES)) < 0.5)
        guess = torch.where((mask & warm).unsqueeze(-1), true, torch.zeros_like(true))
        guess[~mask] = true[~mask]

        pos = torch.linspace(0, 1, MAX_FRAMES).unsqueeze(0).expand(BATCH, -1)
        pred = model(guess, mask, pos, cond, mode_t)
        loss = ((pred - true) ** 2)[mask].mean()

        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()

        l = loss.item()
        ema_loss = l if ema_loss is None else 0.95 * ema_loss + 0.05 * l
        if step % 50 == 0 or step == 1:
            msg = (f"step {step}/{STEPS} loss {l:.4f} ema {ema_loss:.4f} "
                   f"lr {sched.get_last_lr()[0]:.2e} {time.time()-t0:.0f}s")
            print(msg); log.write(msg + "\n"); log.flush()
        if step % 500 == 0 or step == STEPS:
            torch.save({"model": model.state_dict(), "std": std},
                       os.path.join(CKPT_DIR, "video_gen.pt"))
    log.close()
    print("video transformer training done")


if __name__ == "__main__":
    main()
