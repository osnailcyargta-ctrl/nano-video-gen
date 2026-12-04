# Nano Video Gen

A tiny **from-scratch** text/image-to-video generator built with PyTorch transformers.
No pretrained weights anywhere - every model is trained in this repo's training scripts.

**Design constraints (all met):**
- Model + dataset weight: < 100 MB
- Runtime RAM: < 750 MB peak (measured)
- Prompt understanding: separate prompt-converter transformer (English + Indonesian)
- Image conditioning: up to 2 images -> first frame / last frame, AI fills in between
- Video: 4-10 seconds @ 8 fps, 64x64 (upscaled to 256x256 on export)
- Audio: real generated sound from an audio transformer trained on CC0 field recordings (no synthesizer, no MIDI, no TTS)

## Architecture (4 models, ~11M parameters total)

```
free text (EN/ID) ──> [1] PromptConverter (seq2seq transformer, ~2.4M)
                          │ canonical tags: scene=ball_bounce color=red speed=fast ...
                          v
(0/1/2 images) ────> FrameVAE encoder ──> endpoint latents
                          │
                          v
                   [2] VideoGenTransformer (bidirectional MaskGIT-style, ~2.7M)
                          │  iterative refinement of masked frame latents
                          v
                   FrameVAE decoder ──> frames (8 fps)
                          │
free text ──> scene tag ─> audio class
                          v
                   [3] AudioTransformer (causal GPT on log-mel, ~1.7M)
                          │  autoregressive mel frames
                          v
                   Griffin-Lim ──> waveform ──> mux ──> MP4 (video + audio)
```

| Model | Type | Params | Role |
|---|---|---|---|
| FrameVAE | conv autoencoder | ~3.9M | 64x64x3 frame <-> 128-d latent |
| VideoGenTransformer | bidirectional transformer | ~2.7M | predicts frame latents from tags + endpoints |
| PromptConverter | encoder-decoder transformer | ~2.4M | EN/ID free text -> canonical tags |
| AudioTransformer | causal transformer | ~1.7M | scene-conditioned log-mel generation |

Exact counts: run `python tools/stats.py`.

## What it can generate (toy world, honest scope)

12 learned scenes: bouncing ball, driving car, flying bird, swimming fish,
drifting clouds, falling rain, falling snow, rising rocket, floating balloon,
falling leaf, ocean waves, night fireflies - each with 9 colors, 3 speeds,
3 sizes and background variants. It is a *nano-scale* research artifact
(a "Sora-skeleton" that fits in 750 MB RAM), not a photorealistic video model.

## Quickstart (local)

```bash
pip install -r requirements.txt
# generate from a prompt
python -m aivgen.infer --prompt "a red ball bouncing fast during the day" --seconds 5
# Indonesian prompt
python -m aivgen.infer --prompt "ikan oranye berenang di bawah laut" --seconds 6
# image interpolation: first and last frame given
python -m aivgen.infer --prompt "ball bouncing" --seconds 6 --img1 a.png --img2 b.png
# HTTP server (port 1134)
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
