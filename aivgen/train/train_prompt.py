"""Train the prompt converter (free text EN/ID -> canonical tags) from scratch."""
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from aivgen.config import CACHE_DIR, CKPT_DIR
from aivgen.models.prompt_transformer import PromptConverter
from aivgen.prompt_data import build_vocab, encode_input, encode_output

STEPS = 2200
BATCH = 64
LR = 3e-4
MAX_IN, MAX_OUT = 24, 10


def main():
    torch.manual_seed(0)
    train = json.load(open(os.path.join(CACHE_DIR, "prompt_train.json")))
    val = json.load(open(os.path.join(CACHE_DIR, "prompt_val.json")))
    vocab = build_vocab(train)
    itos = {v: k for k, v in vocab.items()}
    os.makedirs(CKPT_DIR, exist_ok=True)
    json.dump(vocab, open(os.path.join(CKPT_DIR, "prompt_vocab.json"), "w"))
    json.dump({"max_in": MAX_IN, "max_out": MAX_OUT},
              open(os.path.join(CKPT_DIR, "prompt_meta.json"), "w"))

    model = PromptConverter(len(vocab))
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS, eta_min=LR * 0.05)
    rng = np.random.default_rng(0)
    log = open(os.path.join(CKPT_DIR, "train_prompt.log"), "w")
    t0 = time.time()

    def batch_of(rows):
        src = np.array([encode_input(r["input"], vocab, MAX_IN) for r in rows], np.int64)
        tgt = np.array([encode_output(r["output"], vocab, MAX_OUT) for r in rows], np.int64)
        return torch.from_numpy(src), torch.from_numpy(tgt)

    ema = None
    for step in range(1, STEPS + 1):
        rows = [train[i] for i in rng.integers(0, len(train), BATCH)]
        src, tgt = batch_of(rows)
        tgt_in, tgt_out = tgt[:, :-1], tgt[:, 1:]
        logits = model(src, tgt_in)
        loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)),
                                                 tgt_out.reshape(-1), ignore_index=0)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        l = loss.item()
        ema = l if ema is None else 0.95 * ema + 0.05 * l
        if step % 100 == 0 or step == 1:
            msg = f"step {step}/{STEPS} ce {l:.4f} ema {ema:.4f} {time.time()-t0:.0f}s"
            print(msg); log.write(msg + "\n"); log.flush()
        if step % 500 == 0 or step == STEPS:
            torch.save({"model": model.state_dict()}, os.path.join(CKPT_DIR, "prompt_conv.pt"))

    # validation: exact-match accuracy with greedy decode
    model.eval()
    correct = 0
    with torch.no_grad():
        for i in range(0, len(val), 64):
            rows = val[i:i + 64]
            src = torch.from_numpy(np.array([encode_input(r["input"], vocab, MAX_IN) for r in rows], np.int64))
            ys = model.greedy_decode(src, vocab["<bos>"], vocab["<eos>"], MAX_OUT)
            for r, y in zip(rows, ys):
                pred = " ".join(decode_out_row(y.tolist(), itos))
                if pred == r["output"]:
                    correct += 1
    acc = correct / len(val)
    print(f"val exact-match accuracy: {acc:.3f}")
    log.write(f"val exact-match accuracy: {acc:.3f}\n"); log.close()
    json.dump({"val_acc": acc}, open(os.path.join(CKPT_DIR, "prompt_val_acc.json"), "w"))


def decode_out_row(ids, itos):
    from aivgen.prompt_data import decode_output
    return decode_output(ids, itos)


if __name__ == "__main__":
    main()
