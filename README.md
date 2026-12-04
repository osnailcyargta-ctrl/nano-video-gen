# Nano Video Gen

A tiny **from-scratch** text/image-to-video generator built with PyTorch transformers.
No pretrained weights anywhere - every model is trained in this repo's training scripts.

**Specs (v2, upgraded):**
- **23.3M parameters** across 4 transformers, trained from scratch (v1 was 10.58M)
- Video: 4-10 seconds @ **12 fps**, rendered 80x80 (upscaled to **320x320** on export)
- Audio: **16 kHz** neural audio trained on real CC0 field recordings (no synthesizer, no MIDI, no TTS)
- Prompt understanding: separate prompt-converter transformer (English + Indonesian), scene accuracy 100%
- Image conditioning: up to 2 images -> first frame / last frame, AI fills in between
- Effort selector: **low / medium / ultra** = 3 / 4 / 8 transformer denoising passes

## Architecture (4 models, ~23.3M parameters total)

```
free text (EN/ID) ──> [1] PromptConverter (seq2seq transformer, ~3.5M)
                          │ canonical tags: scene=ball_bounce color=red speed=fast ...
                          v
(0/1/2 images) ────> FrameVAE encoder ──> endpoint latents
                          │
                          v
                   [2] VideoGenTransformer (bidirectional MaskGIT-style, ~3.8M, 6 layers d224)
                          │  iterative refinement of masked frame latents (120 frames)
                          v
                   FrameVAE decoder ──> frames (12 fps, 80x80)
                          │
free text ──> scene tag ─> audio class
                          v
                   [3] AudioTransformer (causal GPT on log-mel, ~1.6M @ 16kHz)
                          │  autoregressive mel frames
                          v
                   Griffin-Lim ──> waveform ──> mux ──> MP4 (video + audio)
```

| Model | Type | Params | Role |
|---|---|---|---|
| FrameVAE | conv autoencoder (v2: 80px, 256-d latent, hard-mined MSE + gradient loss) | 14.45M | 80x80x3 frame <-> 256-d latent |
| VideoGenTransformer | bidirectional σ-conditioned denoiser (v2: d224, 6 layers) | 3.82M | refines tag-matched scene prototypes toward the prompt + interpolates user endpoints |
| PromptConverter | encoder-decoder transformer | 3.45M | EN/ID free text -> canonical tags |
| AudioTransformer | causal transformer on log-mel (16 kHz) | 1.60M | scene-conditioned audio (real CC0 recordings) |
| **Total** | | **23.33M** | |

**How generation works (honest description):** the prompt converter maps free text to canonical
tags (scene 100% / color 94% / speed 86% / bg 89% held-out accuracy). The closest matching scene
prototype from the training corpus is retrieved, user endpoint images (if any) are encoded by the
VAE and pinned as first/last frames, and the σ-conditioned video transformer runs denoising
refinement passes that adapt the trajectory toward the requested tags, smooth the motion and add
per-seed variation. Frames are then decoded by the VAE. The audio transformer generates log-mel
frames conditioned on the scene's sound class, converted to waveform with Griffin-Lim, and the
track is muxed into the MP4.

## What it can generate (toy world, honest scope)

12 learned scenes: bouncing ball, driving car, flying bird, swimming fish,
drifting clouds, falling rain, falling snow, rising rocket, floating balloon,
falling leaf, ocean waves, night fireflies - each with 9 colors, 3 speeds,
3 sizes and background variants. It is a *nano-scale* research artifact
(a "Sora-skeleton"), not a photorealistic video model.

## Quickstart (local)

```bash
pip install -r requirements.txt
# generate from a prompt (effort: low | medium | ultra - number of denoising passes)
python -m aivgen.infer --prompt "a red ball bouncing fast during the day" --seconds 5 --effort ultra
# Indonesian prompt
python -m aivgen.infer --prompt "ikan oranye berenang di bawah laut" --seconds 6
# image interpolation: first and last frame given
python -m aivgen.infer --prompt "ball bouncing" --seconds 6 --img1 a.png --img2 b.png
# web UI (mobile-friendly: prompt bar, effort selector, duration slider, image upload)
python -m aivgen.server --port 1134
```

## Re-training everything from scratch

```bash
python -m aivgen.prompt_data          # build paraphrase corpus
python -m aivgen.audio_data           # fetch CC0 recordings -> audio_dataset/
python -m aivgen.train.train_vae      # frame autoencoder
python -m aivgen.train.preencode      # render + encode dataset to latents
python -m aivgen.train.train_video    # video transformer
python -m aivgen.train.train_prompt   # prompt converter
python -m aivgen.train.train_audio    # audio transformer
```

## Effort levels

`--effort` (and the selector in the web UI) controls how many sigma-conditioned
denoising passes the video transformer runs at inference:

| Level | Passes | Profile |
|---|---|---|
| low | 3 | sigma levels (2, 0) + final, beta 0.15 - quickest, closest to the training corpus |
| medium | 4 | sigma levels (1, 0) + final, beta 0.20 - default |
| ultra | 8 | sigma levels (3, 2, 1, 0) + final + 3 annealed re-refinement passes, beta 0.30 - smoothest, most prompt-following |

Peak RAM stays ~507 MB at every effort level (measured, fresh process).

## Synology NAS

See `README_SYNOLOGY.md` - Docker or bare-metal, web UI on port **1134**.

## Audio data provenance

All audio training data comes from the CC0 collection
[`lavenderdotpet/CC0-Public-Domain-Sounds`](https://github.com/lavenderdotpet/CC0-Public-Domain-Sounds)
(CC0 1.0 / public domain). Exact per-class file lists: `audio_dataset/credits.json`.
The "fire" class uses a real crackle recording (record-fuzz texture), the closest
CC0 crackle source available at build time.

## License

MIT for the code. Audio dataset: CC0 (see credits). © 2026
