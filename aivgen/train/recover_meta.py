"""Recovery: latents.npy memmap was fully written before the std-computation crash.
Regenerate tags.json (deterministic seeds), latents_meta.json and endpoint PNGs
without re-rendering/re-encoding anything."""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from aivgen.config import CACHE_DIR, SAMPLES_DIR, MAX_FRAMES
from aivgen.scenes import SceneVideo
from aivgen.tags import random_tags, tag_string

N_VIDEOS = 3600
SEED_BASE = 1000


def main():
    lat = np.load(os.path.join(CACHE_DIR, "latents.npy"), mmap_mode="r")
    n = lat.shape[0]
    print("latents shape:", lat.shape)
    # std over a large sample (memmap-friendly)
    rng = np.random.default_rng(0)
    idx = rng.choice(n, size=min(600, n), replace=False)
    std = float(np.asarray(lat[idx], dtype=np.float32).std())
    json.dump({"std": std, "n": int(n), "frames": MAX_FRAMES},
              open(os.path.join(CACHE_DIR, "latents_meta.json"), "w"))
    tags_all = []
    for i in range(n):
        rng_i = np.random.default_rng(SEED_BASE + i)
        tags_all.append(tag_string(random_tags(rng_i)))
    json.dump(tags_all, open(os.path.join(CACHE_DIR, "tags.json"), "w"))
    print("latent std:", std, "| tags:", len(tags_all))

    from PIL import Image
    os.makedirs(SAMPLES_DIR, exist_ok=True)
    for k in range(6):
        vi = SEED_BASE + k * 7
        rng_i = np.random.default_rng(vi)
        tags = random_tags(rng_i)
        sv = SceneVideo(tags, seed=vi)
        Image.fromarray(sv.frame(0, MAX_FRAMES)).resize((256, 256), Image.NEAREST).save(
            os.path.join(SAMPLES_DIR, f"endpoint{k}_first.png"))
        Image.fromarray(sv.frame(MAX_FRAMES - 1, MAX_FRAMES)).resize((256, 256), Image.NEAREST).save(
            os.path.join(SAMPLES_DIR, f"endpoint{k}_last.png"))
    print("recovery done")


if __name__ == "__main__":
    main()
