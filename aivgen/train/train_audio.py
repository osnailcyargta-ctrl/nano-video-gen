"""Train the tiny GPT-style audio transformer from scratch on the real recordings."""
import json
import os
import sys
import time
import wave

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from aivgen.config import AUDIO_DIR, CKPT_DIR, AUDIO_SR, AUDIO_HOP, AUDIO_CTX
from aivgen.audio_util import MelFront
from aivgen.models.audio_transformer import AudioTransformer
from aivgen.tags import AUDIO_CLASSES

STEPS = 2200
BATCH = 8
LR = 3e-4
CTX = AUDIO_CTX  # 160 mel frames = ~10.2s


def load_class_mels():
    front = MelFront()
    data, all_frames = {}, []
    for ci, cls in enumerate(AUDIO_CLASSES):
        path = os.path.join(AUDIO_DIR, f"{cls}.wav")
        with wave.open(path, "rb") as w:
            wav = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
        lm = front.logmel(torch.from_numpy(wav))     # [T, 64]
        data[cls] = lm
        all_frames.append(lm)
    cat = torch.cat(all_frames)
    norm = {"mean": float(cat.mean()), "std": float(cat.std().clamp_min(1e-4))}
    json.dump(norm, open(os.path.join(CKPT_DIR, "audio_norm.json"), "w"))
    for cls in data:
        data[cls] = front.normalize(data[cls])
    return front, data, norm


def main():
    torch.manual_seed(0)
    front, data, norm = load_class_mels()
    n_cls = len(AUDIO_CLASSES)
    model = AudioTransformer(n_cls=n_cls)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=STEPS, pct_start=0.08)
    rng = np.random.default_rng(0)
    log = open(os.path.join(CKPT_DIR, "train_audio.log"), "w")
    t0 = time.time()
    ema = None
    for step in range(1, STEPS + 1):
        cls_idx = rng.integers(0, n_cls, BATCH)
        xs, ts = [], []
        for ci in cls_idx:
            cls = AUDIO_CLASSES[ci]
            lm = data[cls]
            T = lm.size(0)
            s0 = rng.integers(0, max(1, T - CTX))
            win = lm[s0:s0 + CTX]
            if win.size(0) < CTX:  # pad by repeating start (rare)
                pad = CTX - win.size(0)
                win = torch.cat([win, win[-1:].repeat(pad, 1)])
            xs.append(win)
            ts.append((torch.arange(CTX) + s0) * AUDIO_HOP / AUDIO_SR)
        x = torch.stack(xs)              # [B,CTX,64] normalized logmel
        tsec = torch.stack(ts)
        cls_t = torch.from_numpy(cls_idx.astype(np.int64))
        pred = model(x, cls_t, tsec)     # predicts same-position
        # next-frame loss: predict x[t+1] from x[..t]
        loss = torch.nn.functional.mse_loss(pred[:, :-1], x[:, 1:])
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        l = loss.item()
        ema = l if ema is None else 0.95 * ema + 0.05 * l
        if step % 50 == 0 or step == 1:
            msg = f"step {step}/{STEPS} mse {l:.4f} ema {ema:.4f} {time.time()-t0:.0f}s"
            print(msg); log.write(msg + "\n"); log.flush()
        if step % 500 == 0 or step == STEPS:
            torch.save({"model": model.state_dict()}, os.path.join(CKPT_DIR, "audio_gen.pt"))
    log.close()
    print("audio transformer training done")


if __name__ == "__main__":
    main()
