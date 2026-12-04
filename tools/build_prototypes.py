"""Builds the prototype store for retrieval-augmented generation:
one representative latent trajectory per unique tag combination in the dataset
(time-subsampled 2x to keep the file small). Ships as checkpoints/prototypes.npz."""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from aivgen.config import CACHE_DIR, CKPT_DIR
from aivgen.tags import parse_tag_string, cond_value_ids


def main():
    lat = np.load(os.path.join(CACHE_DIR, "latents.npy"), mmap_mode="r")
    tags_all = json.load(open(os.path.join(CACHE_DIR, "tags.json")))
    conds = np.array([cond_value_ids(parse_tag_string(t)) for t in tags_all], dtype=np.int16)

    seen = {}
    for i in range(len(tags_all)):
        key = tuple(conds[i])
        if key not in seen:
            seen[key] = i
    idxs = sorted(seen.values())
    print(f"unique tag combos: {len(idxs)}")

    lat_sel = np.asarray(lat[idxs][:, ::2], dtype=np.float16)   # [K,40,128] time-subsampled
    cond_sel = conds[idxs].astype(np.int8)
    np.savez_compressed(os.path.join(CKPT_DIR, "prototypes.npz"),
                        latents=lat_sel, cond_ids=cond_sel)
    sz = os.path.getsize(os.path.join(CKPT_DIR, "prototypes.npz")) / 1e6
    print(f"saved {len(idxs)} prototypes ({sz:.1f} MB)")


if __name__ == "__main__":
    main()
