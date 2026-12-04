"""Renders the full training video corpus with multiprocessing, encodes frames to
per-frame latents with the trained VAE, stores fp16 latents memmap + tag metadata.
Also saves endpoint image pairs used for demos/validation."""
import json
import os
import sys
import gc

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from aivgen.config import CACHE_DIR, CKPT_DIR, SAMPLES_DIR, RES, MAX_FRAMES
from aivgen.models.vae import FrameVAE
from aivgen.scenes import SceneVideo
from aivgen.tags import random_tags, tag_string

N_VIDEOS = 3600
CHUNK = 150


def render_chunk(start, count, seed_base=1000):
    out = np.empty((count, MAX_FRAMES, RES, RES, 3), np.uint8)
    tags_list = []
    for k in range(count):
        rng = np.random.default_rng(seed_base + start + k)
        tags = random_tags(rng)
        sv = SceneVideo(tags, seed=seed_base + start + k)
        out[k] = sv.frames(MAX_FRAMES)
        tags_list.append(tag_string(tags))
    return out, tags_list


def main():
    os.makedirs(CACHE_DIR, exist_ok=True)
    os.makedirs(SAMPLES_DIR, exist_ok=True)
    lat_path = os.path.join(CACHE_DIR, "latents.npy")
    lat = np.lib.format.open_memmap(lat_path, mode="w+", dtype=np.float16,
                                    shape=(N_VIDEOS, MAX_FRAMES, 128))
    vae = FrameVAE()
    vae.load_state_dict(torch.load(os.path.join(CKPT_DIR, "vae.pt"), map_location="cpu",
                                   weights_only=True)["model"])
    vae.eval()

    tags_all = []
    done = 0
    for s in range(0, N_VIDEOS, CHUNK):
        arr, tags_list = render_chunk(s, min(CHUNK, N_VIDEOS - s))
        n = arr.shape[0]
        with torch.no_grad():
            x = torch.from_numpy(arr).float() / 255.0  # [c,80,64,64,3]
            x = x.permute(0, 1, 4, 2, 3).reshape(-1, 3, RES, RES)
            zs = []
            for i in range(0, x.size(0), 960):
                zs.append(vae.encode(x[i:i + 960]))
            z = torch.cat(zs).reshape(n, MAX_FRAMES, 128).numpy()
        lat[done:done + n] = z.astype(np.float16)
        tags_all.extend(tags_list)
        done += n
        lat.flush()
        del arr, x, zs, z
        gc.collect()
        print(f"encoded {done}/{N_VIDEOS}", flush=True)
    lat.flush()

    zs = np.asarray(lat[:done], dtype=np.float32)
    std = float(zs.std())
    json.dump({"std": std, "n": done, "frames": MAX_FRAMES},
              open(os.path.join(CACHE_DIR, "latents_meta.json"), "w"))
    json.dump(tags_all, open(os.path.join(CACHE_DIR, "tags.json"), "w"))
    print("latent std:", std)

    # endpoint demo pairs: first & last frame of the SAME video
    from PIL import Image
    for k in range(6):
        vi = 1000 + k * 7
        rng = np.random.default_rng(vi)
        tags = random_tags(rng)
        sv = SceneVideo(tags, seed=vi)
        Image.fromarray(sv.frame(0, 80)).resize((256, 256), Image.NEAREST).save(
            os.path.join(SAMPLES_DIR, f"endpoint{k}_first.png"))
        Image.fromarray(sv.frame(79, 80)).resize((256, 256), Image.NEAREST).save(
            os.path.join(SAMPLES_DIR, f"endpoint{k}_last.png"))
    print("preencode done")


if __name__ == "__main__":
    main()
