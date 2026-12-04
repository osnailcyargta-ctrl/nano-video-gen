"""Prints model parameter counts and file-size breakdown."""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from aivgen.config import CKPT_DIR, ROOT
from aivgen.models.vae import FrameVAE
from aivgen.models.video_transformer import VideoGenTransformer
from aivgen.models.prompt_transformer import PromptConverter
from aivgen.models.audio_transformer import AudioTransformer


def human(n):
    for u in ["B", "KB", "MB", "GB"]:
        if n < 1024:
            return f"{n:.1f} {u}"
        n /= 1024
    return f"{n:.1f} TB"


def main():
    vocab = json.load(open(os.path.join(CKPT_DIR, "prompt_vocab.json")))
    counts = {
        "frame_vae": sum(p.numel() for p in FrameVAE().parameters()),
        "video_transformer": sum(p.numel() for p in VideoGenTransformer().parameters()),
        "prompt_converter": sum(p.numel() for p in PromptConverter(len(vocab)).parameters()),
        "audio_transformer": sum(p.numel() for p in AudioTransformer().parameters()),
    }
    total = sum(counts.values())
    print("== PARAMETERS (trained from scratch) ==")
    for k, v in counts.items():
        print(f"  {k:20s} {v:>12,}  ({v/1e6:.2f}M)")
    print(f"  {'TOTAL':20s} {total:>12,}  ({total/1e6:.2f}M)")

    print("\n== FILE SIZES ==")
    groups = {"checkpoints": os.path.join(ROOT, "checkpoints"),
              "audio_dataset": os.path.join(ROOT, "audio_dataset"),
              "samples": os.path.join(ROOT, "samples"),
              "docs": os.path.join(ROOT, "docs")}
    code = 0
    for dirpath, dirs, files in os.walk(ROOT):
        rel = os.path.relpath(dirpath, ROOT)
        if rel.startswith((".git", "cache", "checkpoints", "audio_dataset", "samples", "docs")):
            continue
        for f in files:
            code += os.path.getsize(os.path.join(dirpath, f))
    allsz = 0
    per_file_ck = []
    for name, path in groups.items():
        s = 0
        for dirpath, dirs, files in os.walk(path):
            for f in files:
                fp = os.path.join(dirpath, f)
                s += os.path.getsize(fp)
                if name == "checkpoints":
                    per_file_ck.append((f, os.path.getsize(fp)))
        allsz += s
        print(f"  {name:14s} {human(s)}")
    print(f"  {'code+configs':14s} {human(code)}")
    print(f"  {'repo total':14s} {human(allsz + code)}")
    print("\n  checkpoints detail:")
    for f, s in sorted(per_file_ck):
        print(f"    {f:22s} {human(s)}")


if __name__ == "__main__":
    main()
