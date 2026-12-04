import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CKPT_DIR = os.path.join(ROOT, "checkpoints")
CACHE_DIR = os.path.join(ROOT, "cache")
AUDIO_DIR = os.path.join(ROOT, "audio_dataset")
SAMPLES_DIR = os.path.join(ROOT, "samples")

RES = 80            # frame resolution (RES x RES) - rendered at 64 then Lanczos-upscaled
FPS = 12            # frames per second of generated video
MIN_SEC = 4.0
MAX_SEC = 10.0
MIN_FRAMES = 48     # 4s * 12fps
MAX_FRAMES = 120    # 10s * 12fps
LATENT_DIM = 256    # per-frame latent dim (v2: raised from 128 so small objects survive the bottleneck)
COND_FIELDS = 5     # scene/color/speed/size/bg -> 5 prefix tokens + 1 mode token
N_PREFIX = 6

AUDIO_SR = 16000
AUDIO_N_FFT = 2048
AUDIO_HOP = 1024
AUDIO_N_MEL = 64
AUDIO_FMIN = 50.0
AUDIO_FMAX = 7600.0
AUDIO_CTX = 120     # mel frames training context (~7.7s); generation slides the window

VID_D = 224
VID_LAYERS = 6
VID_HEADS = 8
VID_FF = 896

AUD_D = 160
AUD_LAYERS = 5
AUD_HEADS = 8
AUD_FF = 640

PC_D = 192
PC_ENC_LAYERS = 4
PC_DEC_LAYERS = 4
PC_HEADS = 6
PC_FF = 512

REFINE_STEPS = 6    # generation iterations at the no-hint level
SIGMA_LEVELS = [0.05, 0.2, 0.4, 0.6, 0.8, 1.2]   # denoising levels, idx 0=low .. 5=high
LEVEL_NOHINT = 6    # input is pure noise: model must generate from tags+context only

EXPORT_SCALE = 4    # final MP4 upscale factor: 80 -> 320 px (lanczos)
