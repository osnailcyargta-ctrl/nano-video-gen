"""Generates the paraphrase corpus for the prompt converter (EN + Indonesian).
Input: free-form text. Output: canonical tag string like
'scene=ball_bounce color=red speed=fast size=medium bg=day'."""
import json
import os
import random

from .config import CACHE_DIR
from .tags import SCENES, COLORS, SPEEDS, SIZES, tag_string, SCENE_BGS, random_tags

SUBJ_EN = {"ball_bounce": "ball", "car_drive": "car", "bird_fly": "bird", "fish_swim": "fish",
           "cloud_drift": "cloud", "rain_fall": "rain", "snow_fall": "snowfall",
           "rocket_rise": "rocket", "balloon_float": "balloon", "leaf_fall": "leaf",
           "ocean_waves": "ocean waves", "fireflies_night": "fireflies"}
SUBJ_ID = {"ball_bounce": "bola", "car_drive": "mobil", "bird_fly": "burung", "fish_swim": "ikan",
           "cloud_drift": "awan", "rain_fall": "hujan", "snow_fall": "salju", "rocket_rise": "roket",
           "balloon_float": "balon", "leaf_fall": "daun", "ocean_waves": "ombak laut",
           "fireflies_night": "kunang-kunang"}
MOTION_EN = {"ball_bounce": "bouncing", "car_drive": "driving down the road", "bird_fly": "flying",
             "fish_swim": "swimming", "cloud_drift": "drifting across the sky", "rain_fall": "pouring down",
             "snow_fall": "falling", "rocket_rise": "launching upward", "balloon_float": "floating upward",
             "leaf_fall": "falling and swaying", "ocean_waves": "rolling in", "fireflies_night": "blinking"}
MOTION_ID = {"ball_bounce": "memantul", "car_drive": "melaju di jalan", "bird_fly": "terbang",
             "fish_swim": "berenang", "cloud_drift": "berarak di langit", "rain_fall": "turun deras",
             "snow_fall": "berjatuhan", "rocket_rise": "meluncur naik", "balloon_float": "melayang naik",
             "leaf_fall": "berjatuhan", "ocean_waves": "berguling", "fireflies_night": "berkedip"}
BG_EN = {"day": "during the day", "sunset": "at sunset", "night": "at night", "underwater": "underwater",
         "forest": "in a forest", "space": "in outer space", "snowfield": "in a snowy field"}
BG_ID = {"day": "di siang hari", "sunset": "saat senja", "night": "di malam hari", "underwater": "di bawah laut",
         "forest": "di hutan", "space": "di luar angkasa", "snowfield": "di padang salju"}
SPEED_EN = {"slow": "slowly", "normal": "", "fast": "fast"}
SPEED_ID = {"slow": "perlahan", "normal": "", "fast": "dengan cepat"}
SIZE_EN = {"small": "small", "medium": "", "large": "large"}
SIZE_ID = {"small": "kecil", "medium": "", "large": "besar"}
COLOR_ID = {"red": "merah", "blue": "biru", "green": "hijau", "yellow": "kuning", "white": "putih",
            "black": "hitam", "orange": "oranye", "purple": "ungu", "pink": "merah muda"}

COLOR_SYN = {"crimson": "red", "scarlet": "red", "cherry": "red", "merah tua": "red",
             "azure": "blue", "cyan": "blue", "navy": "blue", "cobalt": "blue",
             "emerald": "green", "lime": "green", "golden": "yellow", "amber": "yellow",
             "ivory": "white", "jet": "black", "charcoal": "black",
             "tangerine": "orange", "jingga": "orange", "violet": "purple", "lavender": "purple",
             "magenta": "pink", "rose": "pink", "berwarna": ""}
FILLER_EN = ["", "a video of ", "a clip of ", "an animation of ", "please generate ", "generate ",
             "create ", "show me ", "make ", "render "]
FILLER_ID = ["", "video tentang ", "bikin video ", "buat video ", "tolong buatkan ", "gw mau video ",
             "aku mau video ", "animasi tentang ", "sebuah video tentang "]
ARTICLE_EN = {True: ["a", "the"], False: [""]}
ARTICLES_ID = ["", "seekor ", "sebuah "]

_TPL_EN = [
    "{filler}{art} {size} {color} {subj} {motion} {speed}{bgp}",
    "{filler}{art} {color} {subj} {motion} {speed}{bgp}",
    "{filler}{speed} {color} {subj} {motion}{bgp}",
    "{filler}{art} {size} {color} {subj} that is {motion_ing} {speed}{bgp}",
    "{color} {subj}, {speed} {motion}{bgp}",
    "{filler}{art} {color} {subj}{bgp}",
]
_TPL_ID = [
    "{filler}{art}{size} {color} {subj} {motion} {speed}{bgp}",
    "{filler}{art}{subj} {color} {motion} {speed}{bgp}",
    "{filler}{subj} {color} {size} {motion} {speed}{bgp}",
    "{filler}{art}{subj} {color} {motion}{bgp}",
    "{filler}{art}{color} {subj} yang sedang {motion_id_base} {speed}{bgp}",
]


def _is_plural_subject(subj_en):
    return subj_en in ("ocean waves", "fireflies", "rain", "snowfall")


def make_input_en(tags, rng):
    subj = SUBJ_EN[tags["scene"]]
    plural = _is_plural_subject(subj)
    art = rng.choice(ARTICLE_EN[plural])
    if plural:
        art = ""
    d = {
        "filler": rng.choice(FILLER_EN),
        "art": art,
        "size": SIZE_EN[tags["size"]],
        "color": rng.choice(list(COLOR_SYN)) if rng.random() < 0.15 and COLOR_SYN.get(rng.choice(list(COLOR_SYN))) else tags["color"],
        "subj": subj,
        "motion": MOTION_EN[tags["scene"]],
        "motion_ing": MOTION_EN[tags["scene"]],
        "speed": SPEED_EN[tags["speed"]],
        "bgp": (" " + BG_EN[tags["bg"]]) if rng.random() < 0.8 else "",
    }
    if d["speed"]:
        d["speed"] = ", " + d["speed"] if rng.random() < 0.4 else " " + d["speed"]
    tpl = rng.choice(_TPL_EN)
    txt = tpl.format(**d)
    return " ".join(txt.split())


def make_input_id(tags, rng):
    art = rng.choice(ARTICLES_ID) if rng.random() < 0.6 else ""
    if tags["scene"] not in ("bird_fly", "fish_swim"):
        art = art if art != "seekor " else ""
    d = {
        "filler": rng.choice(FILLER_ID),
        "art": art,
        "size": SIZE_ID[tags["size"]],
        "color": COLOR_ID[tags["color"]],
        "subj": SUBJ_ID[tags["scene"]],
        "motion": MOTION_ID[tags["scene"]],
        "motion_id_base": MOTION_ID[tags["scene"]].split()[0],
        "speed": SPEED_ID[tags["speed"]],
        "bgp": (" " + BG_ID[tags["bg"]]) if rng.random() < 0.8 else "",
    }
    tpl = rng.choice(_TPL_ID)
    txt = tpl.format(**d)
    return " ".join(txt.split())


def generate_corpus(n, seed=7):
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        t = random_tags(rng)
        lang = rng.random()
        if lang < 0.45:
            txt = make_input_en(t, rng)
        else:
            txt = make_input_id(t, rng)
        out.append({"input": txt, "output": tag_string(t)})
    # dedupe
    seen, uniq = set(), []
    for r in out:
        key = r["input"]
        if key not in seen:
            seen.add(key)
            uniq.append(r)
    return uniq


def build_vocab(rows):
    words = set()
    for r in rows:
        words.update(r["input"].lower().split())
        words.update(r["output"].split())
    vocab = {"<pad>": 0, "<unk>": 1, "<bos>": 2, "<eos>": 3}
    for w in sorted(words):
        vocab[w] = len(vocab)
    return vocab


def encode_input(text, vocab, max_len=24):
    ids = [vocab.get(w, 1) for w in text.lower().split()][:max_len]
    return ids + [0] * (max_len - len(ids))


def encode_output(tags_str, vocab, max_len=10):
    toks = tags_str.split()
    ids = [2] + [vocab.get(w, 1) for w in toks][:max_len - 1]
    ids = ids[:max_len - 1] + [3]
    return ids + [0] * (max_len - len(ids))


def decode_output(ids, itos):
    toks = []
    for i in ids:
        w = itos.get(int(i), "<unk>")
        if w == "<eos>":
            break
        if w not in ("<bos>", "<pad>"):
            toks.append(w)
    return toks


if __name__ == "__main__":
    os.makedirs(CACHE_DIR, exist_ok=True)
    train = generate_corpus(26000, seed=7)
    val = generate_corpus(600, seed=999)
    json.dump(train, open(os.path.join(CACHE_DIR, "prompt_train.json"), "w"))
    json.dump(val, open(os.path.join(CACHE_DIR, "prompt_val.json"), "w"))
    vocab = build_vocab(train + val)
    json.dump(vocab, open(os.path.join(CACHE_DIR, "prompt_vocab.json"), "w"))
    print(f"train={len(train)} val={len(val)} vocab={len(vocab)}")
    for r in train[:5]:
        print(" IN :", r["input"])
        print(" OUT:", r["output"])
