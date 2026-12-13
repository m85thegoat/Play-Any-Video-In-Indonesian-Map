from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from coast import FONT, Coastlines, load_image

INK = (24, 19, 15)
PAPER = (242, 247, 244)
MUTED = (181, 167, 150)
MINT = (177, 225, 155)
RED = (73, 67, 249)
RULE = (56, 47, 39)


@lru_cache(maxsize=384)
def lettering(text: str, size: int, color: tuple) -> np.ndarray:
    font = ImageFont.truetype(str(FONT), size)
    image = Image.new("RGB", (round(font.getlength(text)) + 6, 2 * size), INK)
    ImageDraw.Draw(image).text((3, size - 1), text, font=font, fill=color, anchor="lm")
    return np.asarray(image)


def text(image: np.ndarray, title: str, x: int, y: int, size: int, color: tuple = PAPER) -> None:
    tag = lettering(title, size, color)
    image[y - size : y + size, x - 3 : x - 3 + tag.shape[1]] = tag


def thumbnail(image: np.ndarray, target: np.ndarray) -> None:
    height, width = target.shape[:2]
    scale = min(height / image.shape[0], width / image.shape[1])
    w, h = max(1, round(scale * image.shape[1])), max(1, round(scale * image.shape[0]))
    x, y = (width - w) // 2, (height - h) // 2
    target[:] = 0
    target[y : y + h, x : x + w] = cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA)[:, :, None]


class Panel:
    def __init__(self, coast: Coastlines, vertical: bool) -> None:
        self.coast = coast
        self.vertical = vertical
        self.points = np.rint(coast.positions * np.array([287 / 8960, 114 / 3584])).astype(int)
        self.seen = set()
        self.focus = None
        self.top = np.full((360, 320, 3), INK, np.uint8)
        self.bottom = self.top.copy()
        self.top[24:40, 18:66] = RED
        self.top[40:56, 18:66] = PAPER
        text(self.top, "INDONESIA", 81, 39, 26)
        self.top[79:81, 18:302] = RULE
        text(self.top, "ORIGINAL", 18, 224, 12, MUTED)
        text(self.top, "LAND MASK", 166, 224, 12, MUTED)
        self.top[252:254, 18:302] = RULE
        text(self.top, "MATCH", 18, 329, 13, MUTED)
        text(self.top, "PROVINCES", 166, 329, 13, MUTED)
        text(self.bottom, "TILE LOCATIONS", 18, 25, 13, MUTED)
        mask = load_image("map.png", cv2.IMREAD_GRAYSCALE)
        alpha = cv2.resize(mask, (288, 115), interpolation=cv2.INTER_AREA)[:, :, None] / 255
        self.bottom[48:163, 16:304] = alpha * [110, 160, 95] + (1 - alpha) * INK
        self.bottom[253:255, 18:302] = RULE
        text(self.bottom, "Sentinel-2 cloudless  /  EOX", 18, 316, 12, MUTED)
        text(self.bottom, "Copernicus 2016   •   CC BY-SA 4.0", 18, 338, 11, MUTED)

    def draw(
        self,
        frame: np.ndarray,
        original: np.ndarray,
        indices: np.ndarray,
        mask: np.ndarray,
        score: float,
        number: int,
        fps: int,
    ) -> np.ndarray:
        top, bottom = self.top.copy(), self.bottom.copy()
        thumbnail(original, top[98:200, 18:154])
        thumbnail(mask, top[98:200, 166:302])
        land = indices[self.coast.regions[indices] != 0]
        self.seen.update(self.coast.regions[land])
        text(top, f"{score:.1f}%", 18, 293, 26, MINT)
        text(top, f"{len(self.seen)} / 38", 166, 293, 26)
        for x, y in self.points[land]:
            cv2.circle(bottom, (x + 16, y + 48), 2, RED, -1, cv2.LINE_AA)
        if number % fps == 0 or self.focus not in indices:
            pool = land if land.size else indices
            self.focus = pool[(number // fps) % len(pool)]
        x, y = self.points[self.focus]
        cv2.circle(bottom, (x + 16, y + 48), 7, PAPER, 1, cv2.LINE_AA)
        name = self.coast.names[self.coast.regions[self.focus]]
        text(bottom, name, 18, 194, 21)
        px, py = self.coast.positions[self.focus].astype(float)
        lon = (389 + px / 128) * 360 / 512 - 180
        lat = np.degrees(np.arctan(np.sinh(np.pi * (1 - (246 + py / 128) / 256))))
        text(bottom, f"{abs(lat):.3f}° {'N' if lat >= 0 else 'S'}    {lon:.3f}° E", 18, 229, 14, MUTED)
        seconds = number // fps
        text(bottom, f"{seconds // 60:02d}:{seconds % 60:02d}     /     Frame {number + 1:,}", 18, 281, 16)
        if self.vertical:
            strip = np.full((320, 720, 3), INK, np.uint8)
            strip[:, 24:344] = cv2.resize(top, (320, 320))
            strip[:, 376:696] = cv2.resize(bottom, (320, 320))
            return np.vstack((frame, strip))
        return np.hstack((frame, np.vstack((top, bottom))))
