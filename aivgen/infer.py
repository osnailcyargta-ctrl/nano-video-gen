"""End-to-end inference pipeline:
  free text (EN/ID) -> PromptConverter -> canonical tags -> VideoGenTransformer
  (MaskGIT-style iterative refinement, optional first/last frame from user images)
  -> FrameVAE decode -> frames -> AudioTransformer (mel) -> Griffin-Lim -> mux to MP4.
"""
import argparse
import json
import os
import subprocess
import tempfile
import time
import wave

import imageio.v2 as imageio
import numpy as np
import torch
from PIL import Image, ImageOps

from .config import (CKPT_DIR, FPS, RES, MIN_FRAMES, MAX_FRAMES, LATENT_DIM,
                     REFINE_STEPS, AUDIO_SR, AUDIO_HOP, AUDIO_CTX)
from .models.vae import FrameVAE
from .models.video_transformer import VideoGenTransformer
from .models.prompt_transformer import PromptConverter
from .models.audio_transformer import AudioTransformer
from .audio_util import MelFront
from .tags import (FIELDS, fill_defaults, parse_tag_string, tag_string, cond_value_ids,
                   MODE_TEXT, MODE_ENDPOINTS, MODE_FIRST, AUDIO_CLASSES, SCENE_AUDIO)
from .prompt_data import encode_input, decode_output, build_vocab

MAX_IN, MAX_OUT = 24, 10


def _load_vae():
    m = FrameVAE()
    m.load_state_dict(torch.load(os.path.join(CKPT_DIR, "vae.pt"), map_location="cpu",
                                 weights_only=True)["model"])
    return m.eval()


def _load_video(std):
    m = VideoGenTransformer()
    m.load_state_dict(torch.load(os.path.join(CKPT_DIR, "video_gen.pt"), map_location="cpu",
                                 weights_only=True)["model"])
    return m.eval()


class Pipeline:
    def __init__(self):
        self.vae = _load_vae()
        self.video = _load_video(std=None)
        meta = json.load(open(os.path.join(CKPT_DIR, "prompt_vocab.json")))
        self.vocab = meta
        self.itos = {v: k for k, v in meta.items()}
        pc_meta = json.load(open(os.path.join(CKPT_DIR, "prompt_meta.json")))
        self.pc = PromptConverter(len(self.vocab))
        self.pc.load_state_dict(torch.load(os.path.join(CKPT_DIR, "prompt_conv.pt"),
                                           map_location="cpu", weights_only=True)["model"])
        self.pc.eval()
        self.audio_norm = json.load(open(os.path.join(CKPT_DIR, "audio_norm.json")))
        self.mel = MelFront(norm=self.audio_norm)
        self.audio = AudioTransformer(n_cls=len(AUDIO_CLASSES))
        self.audio.load_state_dict(torch.load(os.path.join(CKPT_DIR, "audio_gen.pt"),
                                              map_location="cpu", weights_only=True)["model"])
        self.audio.eval()
        vm = torch.load(os.path.join(CKPT_DIR, "video_gen.pt"), map_location="cpu",
                        weights_only=True)
        self.latent_std = vm.get("std", 1.0)

    # ---------------- prompt understanding ----------------
    @torch.no_grad()
    def convert_prompt(self, text):
        src = torch.tensor([encode_input(text, self.vocab, MAX_IN)], dtype=torch.long)
        ys = self.pc.greedy_decode(src, self.vocab["<bos>"], self.vocab["<eos>"], MAX_OUT)
        toks = decode_output(ys[0].tolist(), self.itos)
        raw = " ".join(toks)
        tags = fill_defaults(parse_tag_string(raw))
        return tags, raw

    # ---------------- images ----------------
    def _encode_image(self, path):
        img = Image.open(path).convert("RGB")
        img = ImageOps.fit(img, (RES, RES), Image.LANCZOS)
        x = torch.from_numpy(np.asarray(img, np.float32) / 255.0).permute(2, 0, 1)[None]
        with torch.no_grad():
            z = self.vae.encode(x)
        return z[0] / self.latent_std

    # ---------------- video generation ----------------
    @torch.no_grad()
    def _generate_latents(self, tags, n, z_first=None, z_last=None, seed=None):
        g = torch.Generator().manual_seed(seed if seed is not None else int(time.time()))
        mode = MODE_TEXT
        if z_first is not None and z_last is not None:
            mode = MODE_ENDPOINTS
        elif z_first is not None:
            mode = MODE_FIRST
        lat = torch.zeros(1, n, LATENT_DIM)
        mask = torch.ones(1, n, dtype=torch.bool)
        if z_first is not None:
            lat[0, 0] = z_first
            mask[0, 0] = False
        if z_last is not None:
            lat[0, -1] = z_last
            mask[0, -1] = False
        if mode == MODE_TEXT:
            lat += 0.15 * torch.randn(1, n, LATENT_DIM, generator=g)
        t01 = torch.linspace(0, 1, n)[None]
        cond = torch.tensor([cond_value_ids(tags)], dtype=torch.long)
        mode_t = torch.tensor([mode])
        for it in range(REFINE_STEPS):
            pred = self.video(lat, mask, t01, cond, mode_t)
            lat = torch.where(mask.unsqueeze(-1), pred, lat)
        return lat * self.latent_std

    @torch.no_grad()
    def _decode_frames(self, lat):
        outs = []
        for i in range(0, lat.size(1), 32):
            outs.append(self.vae.decode(lat[:, i:i + 32]))
        frames = torch.cat(outs)[0].permute(1, 2, 0).numpy()  # [n,64,64,3] 0..1
        return (np.clip(frames, 0, 1) * 255).astype(np.uint8)

    # ---------------- audio generation ----------------
    @torch.no_grad()
    def _generate_audio(self, tags, n_frames):
        cls_name = SCENE_AUDIO[tags["scene"]]
        cls_idx = AUDIO_CLASSES.index(cls_name)
        T = int(np.ceil(n_frames / FPS * AUDIO_SR / AUDIO_HOP)) + 1
        ctx = []
        cur = torch.zeros(1, 1, 64) + 0.1 * torch.randn(1, 1, 64)
        tsec = torch.zeros(1, 1)
        frames = []
        for i in range(T):
            pred = self.audio(cur, torch.tensor([cls_idx]), tsec)
            nxt = pred[:, -1:] + 0.04 * torch.randn(1, 1, 64)
            frames.append(nxt[:, 0])
            cur = torch.cat([cur, nxt], 1)[:, -AUDIO_CTX:]
            tsec = torch.arange(cur.size(1)).unsqueeze(0) * AUDIO_HOP / AUDIO_SR
        mel_norm = torch.stack(frames, 1)  # [1, T, 64]
        wav = self.mel.mel_to_wav(mel_norm[0])
        # fades
        f = int(0.15 * AUDIO_SR)
        env = np.ones_like(wav)
        env[:f] = np.linspace(0, 1, f); env[-f:] = np.linspace(1, 0, f)
        wav = wav * env
        return wav, cls_name

    # ---------------- public API ----------------
    def generate(self, prompt=None, seconds=5.0, img1=None, img2=None, out_path=None,
                 seed=None, verbose=False):
        t0 = time.time()
        seconds = float(np.clip(seconds, 4.0, 10.0))
        n = int(np.clip(round(seconds * FPS), MIN_FRAMES, MAX_FRAMES))
        if prompt:
            tags, raw = self.convert_prompt(prompt)
        else:
            tags, raw = fill_defaults({}), ""
        z1 = self._encode_image(img1) if img1 else None
        z2 = self._encode_image(img2) if img2 else None
        if verbose:
            print("tags:", raw, "->", tag_string(tags), "| mode:", (z1, z2) is not None)
        lat = self._generate_latents(tags, n, z1, z2, seed)
        frames = self._decode_frames(lat)
        wav, audio_cls = self._generate_audio(tags, n)

        tmp = tempfile.mkdtemp(prefix="aivgen_")
        raw_vid = os.path.join(tmp, "raw.mp4")
        with imageio.get_writer(raw_vid, fps=FPS, codec="libx264", quality=8) as w:
            for f in frames:
                w.append_data(f)
        wav_path = os.path.join(tmp, "audio.wav")
        with wave.open(wav_path, "wb") as wf:
            wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(AUDIO_SR)
            wf.writeframes((np.clip(wav, -1, 1) * 32767).astype(np.int16).tobytes())
        if out_path is None:
            out_path = os.path.join(tempfile.gettempdir(), f"aivgen_{int(time.time())}.mp4")
        ff = imageio_ffmpeg_exe()
        cmd = [ff, "-y", "-i", raw_vid, "-i", wav_path,
               "-vf", "scale=256:256:flags=lanczos",
               "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
               "-c:a", "aac", "-b:a", "96k", "-shortest", out_path]
        subprocess.run(cmd, capture_output=True, check=True)
        return {"out_path": out_path, "tags": tags, "tags_raw": raw, "frames": n,
                "seconds": n / FPS, "audio_class": audio_cls,
                "gen_seconds": round(time.time() - t0, 1)}


def imageio_ffmpeg_exe():
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def main():
    ap = argparse.ArgumentParser(description="Nano Video Generator (from scratch)")
    ap.add_argument("--prompt", default="a red ball bouncing fast during the day")
    ap.add_argument("--seconds", type=float, default=5.0)
    ap.add_argument("--img1", default=None, help="first frame image")
    ap.add_argument("--img2", default=None, help="last frame image")
    ap.add_argument("--out", default=None)
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()
    p = Pipeline()
    r = p.generate(args.prompt, args.seconds, args.img1, args.img2, args.out, args.seed,
                   verbose=True)
    print(json.dumps({k: v for k, v in r.items() if k != "tags"}, indent=2))
    print("tags:", tag_string(r["tags"]))


if __name__ == "__main__":
    main()
