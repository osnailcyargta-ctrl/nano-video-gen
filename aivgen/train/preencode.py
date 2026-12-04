"""Renders the full training video corpus with multiprocessing, encodes frames to
per-frame latents with the trained VAE, stores fp16 latents memmap + tag metadata.
Also saves endpoint image pairs used for demos/validation."""
import json
import multiprocessing as mp
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from aivgen.config import CACHE_DIR, CKPT_DIR, SAMPLES_DIR, RES, MAX_FRAMES, LATENT_DIM
from aivgen.models.vae import FrameVAE
from aivgen.scenes import SceneVideo
from aivgen.tags import random_tags, tag_string

N_VIDEOS = 2400
CHUNK = 60


def _render_one(args):
    k, seed = args
    rng = np.random.default_rng(seed)
    tags = random_tags(rng)
    sv = SceneVideo(tags, seed=seed)
    frames = sv.frames(MAX_FRAMES)          # [MAX_FRAMES,RES,RES,3] uint8
    return frames, tag_string(tags)


def render_chunk(start, count, seed_base=1000):
    jobs = [(k, seed_base + start + k) for k in range(count)]
    with mp.Pool(processes=2) as pool:
        results = pool.map(_render_one, jobs, chunksize=4)
    out = np.empty((count, MAX_FRAMES, RES, RES, 3), np.uint8)
    tags_list = []
    for k, (frames, tg) in enumerate(results):
        out[k] = frames
        tags_list.append(tg)
    return out, tags_list


def main():
    os.makedirs(CACHE_DIR, exist_ok=True)
    os.makedirs(SAMPLES_DIR, exist_ok=True)
    lat_path = os.path.join(CACHE_DIR, "latents.npy")
    lat = np.lib.format.open_memmap(lat_path, mode="w+", dtype=np.float16,
                                    shape=(N_VIDEOS, MAX_FRAMES, LATENT_DIM))
    vae = FrameVAE()
    vae.load_state_dict(torch.load(os.path.join(CKPT_DIR, "vae.pt"), map_location="cpu",
                                   weights_only=True)["model"])
    vae.eval()

    tags_all = []
    done = 0
    t0 = __import__("time").time()
    for s in range(0, N_VIDEOS, CHUNK):
        arr, tags_list = render_chunk(s, min(CHUNK, N_VIDEOS - s))
        n = arr.shape[0]
        with torch.no_grad():
            x = torch.from_numpy(arr).float() / 255.0  # [c,FRAMES,RES,RES,3]
            x = x.permute(0, 1, 4, 2, 3).reshape(-1, 3, RES, RES)
            zs = []
            for i in range(0, x.size(0), 600):
                zs.append(vae.encode(x[i:i + 600]))
            z = torch.cat(zs).reshape(n, MAX_FRAMES, LATENT_DIM).numpy()
        lat[done:done + n] = z.astype(np.float16)
        tags_all.extend(tags_list)
        done += n
        lat.flush()
        del arr, x, zs, z
        print(f"encoded {done}/{N_VIDEOS}  ({__import__('time').time()-t0:.0f}s)", flush=True)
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
        Image.fromarray(sv.frame(0, MAX_FRAMES)).resize((320, 320), Image.LANCZOS).save(
            os.path.join(SAMPLES_DIR, f"endpoint{k}_first.png"))
        Image.fromarray(sv.frame(MAX_FRAMES - 1, MAX_FRAMES)).resize((320, 320), Image.LANCZOS).save(
            os.path.join(SAMPLES_DIR, f"endpoint{k}_last.png"))
    print("preencode done")


if __name__ == "__main__":
    main()
