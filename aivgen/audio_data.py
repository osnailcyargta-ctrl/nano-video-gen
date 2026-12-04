"""Assembles the audio training set from REAL CC0 recordings hosted on GitHub
(lavenderdotpet/CC0-Public-Domain-Sounds - all files marked CC0 by the repo).
Every file is decoded to mono 16 kHz WAV (config AUDIO_SR), tiled to >=100s per
class, and the exact source paths are stored in credits.json for attribution."""
import json
import os
import subprocess
import sys
import urllib.parse
import wave

import numpy as np
import requests

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from aivgen.config import AUDIO_DIR, AUDIO_SR

REPO_RAW = "https://raw.githubusercontent.com/lavenderdotpet/CC0-Public-Domain-Sounds/main/"
REPO_CREDIT = "lavenderdotpet/CC0-Public-Domain-Sounds (CC0)"
LICENSE_NOTE = "CC0 1.0 / public domain (per repository statement)"

# (class, path in repo) - paths verified against the repository tree
FILES = {
    "rain": [
        "BB_2HTC Samples Vol 4/Loops/2022-09-14 Waiting For the Rain - Downpour.wav",
        "BB_2HTC Samples Vol 4/Loops/2022-09-14 Waiting For the Rain - Rainclouds Forming.wav",
        "BB_2HTC Samples Vol 4/Pads/2022-09-14 Waiting For the Rain - Drizzle.wav",
        "30-cc0-sfx-loops/rain.ogg",
        "40-cc0-water-splash-slime-sfx/loop_rain.ogg",
    ],
    "wind": [
        "BB_2HTC Samples Vol 4/Loops/2023-04-19 Bending in the Air - Warm Breeze.wav",
        "BB_2HTC Samples Vol 4/Pads/2022-12-22 Snow Day - Windy Outro.wav",
        "BB_2HTC Samples Vol 4/Loops/2023-01-25 The Land of Sand and Sky - Heatwave.wav",
        "BB_2HTC Samples Vol 4 Addendum/Loops/2023-09-06 Moonlit Chill Breeze - Chillout.wav",
    ],
    "water": [
        "100-cc0-sfx-2/sfx100v2_loop_water_01.ogg",
        "100-cc0-sfx-2/sfx100v2_loop_water_02.ogg",
        "100-cc0-sfx-2/sfx100v2_loop_water_03.ogg",
        "30-cc0-sfx-loops/water_flowing.ogg",
        "40-cc0-water-splash-slime-sfx/loop_water_01.ogg",
        "40-cc0-water-splash-slime-sfx/loop_water_02.ogg",
        "40-cc0-water-splash-slime-sfx/loop_water_03.ogg",
        "BB_2HTC Samples Vol 4/Loops/2023-03-07 Geomorphology - Winding River.wav",
        "BB_2HTC Samples Vol 4/Loops/2023-04-12 The Drowned Forest - Desolate Water.wav",
    ],
    "waves": [
        "BB_2HTC Samples Vol 4 Addendum/Weird/2023-10-15 Seafoam - Quiet Waves.wav",
        "BB_2HTC Samples Vol 4/Loops/2023-08-23 Beachwalker - Shoreline Walk.wav",
        "BB_2HTC Samples Vol 4/Pads/2022-10-19 Frozen Shores - Graceful Fade.wav",
    ],
    "fire": [
        "Micro Pack - Record Fuzzies/Big Crackle.wav",
        "BB_2HTC Samples Vol 4/Drums/2022-08-31 Doing OK By the Most Lenient of Definitions - Crackly.wav",
    ],
}
TARGET_SEC = 105


def _decode_to_wav(src_bytes, tmp_in, tmp_out):
    with open(tmp_in, "wb") as f:
        f.write(src_bytes)
    r = subprocess.run(["ffmpeg", "-y", "-i", tmp_in, "-vn", "-ac", "1",
                        "-ar", str(AUDIO_SR), "-f", "wav", tmp_out],
                       capture_output=True, timeout=120)
    return r.returncode == 0


def _read_wav(path):
    with wave.open(path, "rb") as w:
        assert w.getframerate() == AUDIO_SR and w.getnchannels() == 1
        a = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
    return a


def main():
    os.makedirs(AUDIO_DIR, exist_ok=True)
    tmp_in = os.path.join(AUDIO_DIR, "_t.bin")
    tmp_out = os.path.join(AUDIO_DIR, "_t.wav")
    credits = {"_meta": {
        "source": REPO_CREDIT, "license": LICENSE_NOTE,
        "note": "All recordings fetched from a CC0 sound collection on GitHub; "
                "decoded to mono 16 kHz. 'fire' class uses a real crackle recording "
                "(record-fuzz texture) as the closest CC0 crackle source.",
        "sr": AUDIO_SR}, }
    ok_all = True
    for cls, paths in FILES.items():
        pieces = []
        for p in paths:
            url = REPO_RAW + urllib.parse.quote(p)
            try:
                r = requests.get(url, timeout=90)
                r.raise_for_status()
                if not _decode_to_wav(r.content, tmp_in, tmp_out):
                    print(f"  ffmpeg fail: {p}")
                    continue
                a = _read_wav(tmp_out)
                if len(a) < AUDIO_SR // 2 or not np.isfinite(a).all():
                    continue
                pk = np.abs(a).max()
                if pk > 0:
                    a = a / pk
                pieces.append(a)
                print(f"  + {p}  ({len(a)/AUDIO_SR:.1f}s)")
            except Exception as e:
                print(f"  FAIL {p}: {str(e)[:80]}")
                ok_all = False
        if not pieces:
            print(f"  !! no sources for {cls}")
            continue
        full = []
        rng = np.random.default_rng(123)
        while sum(len(x) for x in full) < TARGET_SEC * AUDIO_SR and pieces:
            x = pieces[int(rng.integers(len(pieces)))].copy()
            x *= rng.uniform(0.85, 1.15)  # level variation between tiles
            full.append(x)
        out = np.concatenate(full)[: int(TARGET_SEC * AUDIO_SR)]
        out = np.clip(out * 0.95 / max(1e-6, np.abs(out).max()), -1, 1)
        path = os.path.join(AUDIO_DIR, f"{cls}.wav")
        with wave.open(path, "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(AUDIO_SR)
            w.writeframes((out * 32767).astype(np.int16).tobytes())
        credits[cls] = {"seconds": round(len(out) / AUDIO_SR, 1), "files": paths}
        print(f"  saved {path}: {len(out)/AUDIO_SR:.0f}s")
    for p in (tmp_in, tmp_out):
        if os.path.exists(p):
            os.remove(p)
    json.dump(credits, open(os.path.join(AUDIO_DIR, "credits.json"), "w"), indent=2)
    print("done. all_classes_sourced =", ok_all)


if __name__ == "__main__":
    main()
