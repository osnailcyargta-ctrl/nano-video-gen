"""Standalone val-accuracy evaluation for the prompt converter checkpoint."""
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from aivgen.config import CACHE_DIR, CKPT_DIR
from aivgen.models.prompt_transformer import PromptConverter
from aivgen.prompt_data import build_vocab, encode_input, decode_output

MAX_IN, MAX_OUT = 24, 10

train = json.load(open(os.path.join(CACHE_DIR, "prompt_train.json")))
val = json.load(open(os.path.join(CACHE_DIR, "prompt_val.json")))
vocab = build_vocab(train)
itos = {v: k for k, v in vocab.items()}
model = PromptConverter(len(vocab))
model.load_state_dict(torch.load(os.path.join(CKPT_DIR, "prompt_conv.pt"),
                                 map_location="cpu", weights_only=True)["model"])
model.eval()
correct, shown = 0, 0
field_ok = {"scene": 0, "color": 0, "speed": 0, "size": 0, "bg": 0}
core_ok = 0
with torch.no_grad():
    for i in range(0, len(val), 64):
        rows = val[i:i + 64]
        src = torch.from_numpy(np.array([encode_input(r["input"], vocab, MAX_IN) for r in rows], np.int64))
        ys = model.greedy_decode(src, vocab["<bos>"], vocab["<eos>"], MAX_OUT)
        for r, y in zip(rows, ys):
            pred = " ".join(decode_output(y.tolist(), itos))
            ok = pred == r["output"]
            correct += ok
            ptags = dict(p.split("=") for p in pred.split() if "=" in p)
            gtags = dict(p.split("=") for p in r["output"].split() if "=" in p)
            for f in field_ok:
                field_ok[f] += int(ptags.get(f) == gtags.get(f))
            core_ok += int(all(ptags.get(f) == gtags.get(f) for f in ("scene", "color", "speed")))
            if shown < 6 and (ok or shown < 3):
                print(("OK " if ok else "BAD"), r["input"][:52], "->", pred)
                shown += 1
n = len(val)
print(f"\nval exact-match accuracy : {correct / n:.3f}  ({correct}/{n})")
print(f"val core-match (scene+color+speed): {core_ok / n:.3f}")
for f, c in field_ok.items():
    print(f"  field {f:6s}: {c / n:.3f}")
json.dump({"val_acc": correct / n, "core_acc": core_ok / n,
           "field_acc": {f: c / n for f, c in field_ok.items()}},
          open(os.path.join(CKPT_DIR, "prompt_val_acc.json"), "w"))
