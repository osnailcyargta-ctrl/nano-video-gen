"""Canonical tag system: the interface between the prompt converter and the video generator."""

SCENES = ["ball_bounce", "car_drive", "bird_fly", "fish_swim", "cloud_drift", "rain_fall",
          "snow_fall", "rocket_rise", "balloon_float", "leaf_fall", "ocean_waves", "fireflies_night"]
COLORS = ["red", "blue", "green", "yellow", "white", "black", "orange", "purple", "pink"]
SPEEDS = ["slow", "normal", "fast"]
SIZES = ["small", "medium", "large"]
BGS = ["day", "sunset", "night", "underwater", "forest", "space", "snowfield"]

FIELDS = ["scene", "color", "speed", "size", "bg"]
FIELD_VALUES = {"scene": SCENES, "color": COLORS, "speed": SPEEDS, "size": SIZES, "bg": BGS}

VALUE_INDEX = {}
_i = 0
for _f in FIELDS:
    for _v in FIELD_VALUES[_f]:
        VALUE_INDEX[(_f, _v)] = _i
        _i += 1
N_VALUES = _i  # 34

MODE_TEXT = 0      # no endpoint images, pure text-to-video
MODE_ENDPOINTS = 1 # first + last frame given
MODE_FIRST = 2     # only first frame given

DEFAULT_TAGS = {"scene": "ball_bounce", "color": "red", "speed": "normal",
                "size": "medium", "bg": "day"}

SCENE_BGS = {
    "ball_bounce": ["day", "sunset", "night", "forest", "snowfield", "space"],
    "car_drive": ["day", "sunset", "night", "snowfield"],
    "bird_fly": ["day", "sunset", "night"],
    "fish_swim": ["underwater"],
    "cloud_drift": ["day", "sunset", "night"],
    "rain_fall": ["night", "day", "forest"],
    "snow_fall": ["snowfield", "night"],
    "rocket_rise": ["space", "sunset", "night"],
    "balloon_float": ["day", "sunset"],
    "leaf_fall": ["forest", "sunset"],
    "ocean_waves": ["day", "sunset", "night"],
    "fireflies_night": ["night", "forest"],
}

AUDIO_CLASSES = ["rain", "wind", "water", "waves", "fire"]
SCENE_AUDIO = {
    "rain_fall": "rain", "snow_fall": "wind", "bird_fly": "wind", "fish_swim": "water",
    "ocean_waves": "waves", "rocket_rise": "fire", "cloud_drift": "wind", "balloon_float": "wind",
    "leaf_fall": "wind", "fireflies_night": "wind", "ball_bounce": "wind", "car_drive": "wind",
}


def parse_tag_string(s):
    tags = {}
    for part in s.split():
        if "=" in part:
            k, v = part.split("=", 1)
            if k in FIELDS:
                tags[k] = v
    return tags


def tag_string(tags):
    return " ".join(f"{f}={tags[f]}" for f in FIELDS if f in tags)


def fill_defaults(tags):
    out = {}
    for f in FIELDS:
        v = tags.get(f, DEFAULT_TAGS[f])
        if v not in FIELD_VALUES[f]:
            v = DEFAULT_TAGS[f]
        out[f] = v
    return out


def cond_value_ids(tags):
    return [VALUE_INDEX[(f, tags[f])] for f in FIELDS]


def _rand(rng, n):
    # works with both random.Random and numpy Generator
    try:
        return int(rng.integers(n))
    except AttributeError:
        return min(int(rng.random() * n), n - 1)


def random_tags(rng):
    scene = SCENES[_rand(rng, len(SCENES))]
    bgs = SCENE_BGS[scene]
    return {
        "scene": scene,
        "color": COLORS[_rand(rng, len(COLORS))],
        "speed": SPEEDS[_rand(rng, len(SPEEDS))],
        "size": SIZES[_rand(rng, len(SIZES))],
        "bg": bgs[_rand(rng, len(bgs))],
    }
