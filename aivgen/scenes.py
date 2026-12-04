"""Procedural scene renderer: renders video frames for the 12 training scenes.
Drawing happens in a fixed 64x64 coordinate space, then frames are Lanczos-upscaled
 to the config resolution (80). Each video is fully determined by (tags, seed).
Used for training data and demos."""
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from .tags import fill_defaults, SCENE_BGS

RES = 64          # internal drawing space (scene coordinates are absolute)
OUT_RES = None    # set lazily from config (80) - upscale target

PALETTES = {
    "day": ((120, 190, 235), (215, 238, 255)),
    "sunset": ((250, 130, 80), (70, 40, 90)),
    "night": ((10, 14, 38), (35, 55, 105)),
    "underwater": ((12, 70, 130), (25, 150, 175)),
    "forest": ((40, 90, 60), (140, 185, 120)),
    "space": ((6, 6, 16), (25, 25, 55)),
    "snowfield": ((175, 195, 230), (238, 246, 255)),
}
GROUND = {"day": (95, 130, 65), "sunset": (75, 55, 65), "night": (22, 28, 42),
          "forest": (45, 75, 50), "space": (35, 35, 48), "snowfield": (228, 238, 248),
          "underwater": (18, 85, 125)}
COLORS2RGB = {"red": (222, 62, 52), "blue": (58, 110, 235), "green": (62, 185, 92),
              "yellow": (242, 210, 62), "white": (242, 242, 242), "black": (32, 32, 38),
              "orange": (246, 142, 42), "purple": (152, 82, 205), "pink": (242, 132, 182)}
SPEED_F = {"slow": 0.6, "normal": 1.0, "fast": 1.7}
SIZE_F = {"small": 0.55, "medium": 1.0, "large": 1.55}


def _blend(a, b, t):
    return tuple(int(a[i] * (1 - t) + b[i] * t) for i in range(3))


class SceneVideo:
    def __init__(self, tags, seed=0):
        tags = fill_defaults(dict(tags))
        self.req_tags = tags
        self.rng = np.random.default_rng(int(seed) + 12345)
        scene = tags["scene"]
        self.scene = scene
        allowed = SCENE_BGS.get(scene, list(PALETTES))
        self.bg = tags["bg"] if tags["bg"] in allowed else allowed[int(self.rng.integers(len(allowed)))]
        self.color = COLORS2RGB[tags["color"]]
        self.speed = SPEED_F[tags["speed"]]
        self.size = SIZE_F[tags["size"]]
        self._prep()

    # ---------- background ----------
    def _background(self):
        top, bot = PALETTES[self.bg]
        grad = np.linspace(np.array(top, np.float32), np.array(bot, np.float32), RES)
        arr = np.repeat(grad[:, None, :], RES, axis=1)  # [64,64,3]
        # stars on dark skies
        if self.bg in ("night", "space"):
            for (x, y, b) in self.stars:
                arr[int(y), int(x)] = np.maximum(arr[int(y), int(x)], 255 * b * np.array([1, 1, 1]))
        # sun / moon
        if self.bg == "day" and self.scene not in ("ocean_waves", "fish_swim"):
            self._glow_circle(arr, 48, 12, 5, (255, 245, 190), 0.85)
        elif self.bg == "sunset":
            self._glow_circle(arr, 32, 22, 7, (255, 190, 110), 0.7)
        elif self.bg == "night":
            self._glow_circle(arr, 46, 12, 4, (225, 230, 245), 0.8)
        return arr.astype(np.uint8)

    @staticmethod
    def _glow_circle(arr, cx, cy, r, color, strength):
        yy, xx = np.mgrid[0:RES, 0:RES]
        dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        w = np.clip(1 - dist / (r * 1.6), 0, 1) ** 1.5 * strength
        w = w[..., None]
        arr[:] = arr * (1 - w) + np.array(color, np.float32) * w

    def _ground(self, d, y0=52, color=None):
        c = color or GROUND[self.bg]
        d.rectangle([0, y0, RES, RES], fill=c)

    # ---------- preparation ----------
    def _prep(self):
        r = self.rng
        self.stars = [(r.uniform(0, 63), r.uniform(0, 42), r.uniform(0.35, 1.0))
                      for _ in range(45)]
        self.dir = 1.0 if r.random() < 0.5 else -1.0
        s = self.scene
        if s == "ball_bounce":
            self.x_mid = r.uniform(18, 46)
            self.bounces = max(2, int(round(2 + self.speed * 1.6)))
            self.apex = r.uniform(16, 30)
        elif s == "bird_fly":
            self.y0 = r.uniform(14, 30)
        elif s == "fish_swim":
            self.y0 = r.uniform(24, 44)
        elif s == "cloud_drift":
            self.blobs = [(r.uniform(-10, 64), r.uniform(6, 30), r.uniform(5, 11),
                           r.uniform(6, 12)) for _ in range(4)]
        elif s == "rain_fall":
            self.drops = [(r.uniform(0, 63), r.uniform(0, 72), r.uniform(0.8, 1.3))
                          for _ in range(46)]
        elif s == "snow_fall":
            self.flakes = [(r.uniform(0, 63), r.uniform(0, 72), r.uniform(0, 6.28))
                           for _ in range(32)]
        elif s == "rocket_rise":
            self.x0 = r.uniform(24, 40)
        elif s == "balloon_float":
            self.x0 = r.uniform(18, 46)
        elif s == "leaf_fall":
            self.x0 = r.uniform(14, 50)
        elif s == "ocean_waves":
            self.phase = r.uniform(0, 6.28)
        elif s == "fireflies_night":
            self.flies = [(r.uniform(6, 58), r.uniform(14, 52), r.uniform(0, 6.28),
                           r.uniform(0.5, 1.6)) for _ in range(14)]

    # ---------- rendering ----------
    def frame(self, i, n):
        global OUT_RES
        if OUT_RES is None:
            from .config import RES as OUT_RES_  # noqa: default render target
            OUT_RES = OUT_RES_
        t = i / (n - 1) if n > 1 else 0.0
        img = Image.fromarray(self._background())
        d = ImageDraw.Draw(img)
        getattr(self, "_" + self.scene)(d, t)
        if self.scene == "cloud_drift":
            img = img.filter(ImageFilter.GaussianBlur(0.7))
        if OUT_RES != RES:
            img = img.resize((OUT_RES, OUT_RES), Image.LANCZOS)
        return np.asarray(img, np.uint8)

    def frames(self, n=80):
        return np.stack([self.frame(i, n) for i in range(n)])

    # ---------- scenes ----------
    def _ball_bounce(self, d, t):
        self._ground(d)
        u = abs(((t * self.speed * 0.75) % 2) - 1)          # ping-pong 0..1
        x = 6 + u * 52
        b = abs(np.sin(np.pi * t * self.bounces))
        y = 52 - b * self.apex - 2
        r = 3 + 3.5 * self.size
        d.ellipse([x - r, 52 - r * 0.4, x + r, 52 + r * 0.25], fill=_blend(GROUND[self.bg], (0, 0, 0), 0.35))
        d.ellipse([x - r, y - r, x + r, y + r], fill=self.color)
        hr = r * 0.35
        d.ellipse([x - r * 0.4, y - r * 0.5, x - r * 0.4 + hr, y - r * 0.5 + hr], fill=_blend(self.color, (255, 255, 255), 0.55))

    def _car_drive(self, d, t):
        self._ground(d, 44, (62, 62, 68))
        self._ground(d, 52)
        for k in range(6):  # moving lane dashes
            xd = (k * 12 + t * 26 * self.speed * self.dir) % 84 - 10
            d.rectangle([xd, 47.5, xd + 6, 48.5], fill=(210, 210, 200))
        x = -18 + t * 100 * self.speed if self.dir > 0 else 82 - t * 100 * self.speed
        d.rectangle([x - 8, 38, x + 8, 45], fill=self.color)
        d.rectangle([x - 4, 34.5, x + 4, 39.5], fill=self.color)
        d.ellipse([x - 7, 43.5, x - 3, 47.5], fill=(24, 24, 28))
        d.ellipse([x + 3, 43.5, x + 7, 47.5], fill=(24, 24, 28))

    def _bird_fly(self, d, t):
        x = 4 + t * 56 if self.dir > 0 else 60 - t * 56
        y = self.y0 + np.sin(t * 10) * 3
        flap = np.sin(t * 26)
        d.ellipse([x - 4, y - 1.8, x + 4, y + 1.8], fill=self.color)
        d.polygon([(x - 1, y), (x - 5, y - 2 - 3 * flap), (x + 1, y - 1)], fill=_blend(self.color, (255, 255, 255), 0.25))
        d.polygon([(x + 1, y), (x + 5, y - 2 + 3 * flap), (x - 1, y - 1)], fill=_blend(self.color, (20, 20, 20), 0.25))
        d.ellipse([x + 2.6, y - 1.4, x + 3.8, y - 0.2], fill=(20, 20, 20))

    def _fish_swim(self, d, t):
        x = 4 + t * 56 if self.dir > 0 else 60 - t * 56
        y = self.y0 + np.sin(t * 9) * 5
        wig = np.sin(t * 20) * 1.6
        d.polygon([(x + 5, y), (x + 9.5, y - 3 + wig), (x + 9.5, y + 3 + wig)], fill=_blend(self.color, (255, 255, 255), 0.3))
        d.ellipse([x - 5.5, y - 2.6, x + 5.5, y + 2.6], fill=self.color)
        d.ellipse([x + 2.4, y - 1.6, x + 3.6, y - 0.4], fill=(15, 15, 20))
        for k in range(3):
            by = 12 + k * 16
            d.ellipse([8 + 2 * np.sin(t * 3 + k), by, 10 + 2 * np.sin(t * 3 + k), by + 2], fill=(190, 225, 240))

    def _cloud_drift(self, d, t):
        for (bx, by, bw, bh) in self.blobs:
            cx = (bx + t * 46 * self.speed) % 92 - 14
            c = _blend((250, 250, 255), self.color, 0.28)
            d.ellipse([cx - bw, by - bh * 0.6, cx + bw, by + bh * 0.6], fill=c)
            d.ellipse([cx - bw * 0.5, by - bh * 0.9, cx + bw * 0.7, by + bh * 0.3], fill=c)

    def _rain_fall(self, d, t):
        d.rectangle([0, 0, RES, 9], fill=_blend(PALETTES[self.bg][0], (10, 10, 18), 0.5))
        for (dx, dy0, v) in self.drops:
            y = (dy0 + t * 95 * v * self.speed) % 78 - 6
            c = _blend(self.color, (205, 220, 240), 0.65)
            d.line([dx, y, dx - 1.4, y + 4.6], fill=c, width=1)

    def _snow_fall(self, d, t):
        for (sx, sy0, ph) in self.flakes:
            y = (sy0 + t * 50 * self.speed) % 76 - 4
            x = sx + np.sin(t * 8 + ph) * 2.8
            r = 1.1 + 0.5 * ((ph * 7) % 1)
            d.ellipse([x - r, y - r, x + r, y + r], fill=(246, 249, 253))

    def _rocket_rise(self, d, t):
        y = 58 - t * 52 * min(self.speed, 1.35)
        x = self.x0 + np.sin(t * 6) * 1.6
        fl = 4.5 + 2.6 * abs(np.sin(t * 42))
        d.polygon([(x - 2.4, y), (x + 2.4, y), (x, y + fl)], fill=(255, 150, 50))
        d.polygon([(x - 1.2, y), (x + 1.2, y), (x, y + fl * 0.6)], fill=(255, 230, 140))
        d.rectangle([x - 3, y - 8.5, x + 3, y], fill=_blend(self.color, (235, 238, 245), 0.55))
        d.polygon([(x - 3, y - 8.5), (x + 3, y - 8.5), (x, y - 12)], fill=self.color)
        d.polygon([(x - 3, y - 1), (x - 5.5, y + 3.5), (x - 3, y + 3.5)], fill=_blend(self.color, (0, 0, 0), 0.3))
        d.polygon([(x + 3, y - 1), (x + 5.5, y + 3.5), (x + 3, y + 3.5)], fill=_blend(self.color, (0, 0, 0), 0.3))
        d.ellipse([x - 1.4, y - 5.5, x + 1.4, y - 2.7], fill=(150, 200, 255))

    def _balloon_float(self, d, t):
        x = self.x0 + np.sin(t * 5) * 3.2
        y = 58 - t * 50 * min(self.speed, 1.2)
        d.line([x, y + 5, x + np.sin(t * 7) * 1.5, y + 14], fill=(90, 90, 95), width=1)
        d.ellipse([x - 5, y - 10, x + 5, y + 5], fill=self.color)
        d.polygon([(x - 1.6, y + 4.6), (x + 1.6, y + 4.6), (x, y + 6.6)], fill=_blend(self.color, (0, 0, 0), 0.25))
        d.ellipse([x - 2.8, y - 7.5, x - 0.8, y - 4.8], fill=_blend(self.color, (255, 255, 255), 0.5))

    def _leaf_fall(self, d, t):
        self._ground(d)
        x = self.x0 + np.sin(t * 9) * 9
        y = 4 + t * 46
        ang = np.sin(t * 9) * 0.9
        ca, sa = np.cos(ang) * 3.4, np.sin(ang) * 3.4
        c = _blend(self.color, (120, 170, 70), 0.4)
        d.line([x - ca, y - sa, x + ca, y + sa], fill=c, width=3)
        d.line([x, y, x - sa * 0.5, y + ca * 0.5], fill=_blend(c, (0, 0, 0), 0.3), width=1)

    def _ocean_waves(self, d, t):
        horizon = 22
        top, _ = PALETTES[self.bg]
        arr_img = d._image
        d.rectangle([0, horizon, RES, RES], fill=(22, 92, 160))
        for band in range(3):
            yb = 27 + band * 12
            c = _blend((200, 225, 245), (60, 130, 190), band / 2.5)
            for x in range(0, RES, 2):
                y = yb + 1.9 * np.sin(0.30 * x + t * 7 * (band + 1) * self.speed + self.phase)
                d.rectangle([x, y, x + 2.2, y + 0.9], fill=c)
        d.rectangle([0, horizon - 1, RES, horizon + 1], fill=_blend(top, (255, 255, 255), 0.35))

    def _fireflies_night(self, d, t):
        for (fx, fy, ph, sp) in self.flies:
            x = fx + np.sin(t * 3 * sp + ph) * 3.4
            y = fy + np.cos(t * 2.3 * sp + ph) * 2.2
            glow = max(0.0, np.sin(t * 9 * sp + ph)) ** 3
            if glow > 0.04:
                c = (int(35 + 185 * glow), int(45 + 205 * glow), int(35 + 85 * glow))
                d.ellipse([x - 2.2, y - 2.2, x + 2.2, y + 2.2], fill=c)
                d.ellipse([x - 0.8, y - 0.8, x + 0.8, y + 0.8], fill=(255, 255, 200))
