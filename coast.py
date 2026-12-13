import json
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ASSETS = Path(__file__).resolve().parent / "assets"
FONT = ASSETS / "Inter_700Bold.ttf"
SAMPLE_WIDTH = 16
SAMPLE_HEIGHT = 12


def load_image(name: str, mode: int = cv2.IMREAD_COLOR) -> np.ndarray:
    path = ASSETS / name
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), mode)
    if image is None:
        raise ValueError(f"Unreadable map asset: {path}")
    return image


def descriptors(samples: np.ndarray) -> np.ndarray:
    return samples.reshape(-1, 6, 2, 8, 2).mean(axis=(2, 4), dtype=np.float32).reshape(-1, 48).copy()


def label(text: str, width: int) -> np.ndarray:
    size = min(15, max(9, width // 10))
    font = ImageFont.truetype(str(FONT), size)
    if font.getlength(text) > width - 10:
        text = text.replace("Kalimantan ", "Kal. ").replace("Sulawesi ", "Sul. ").replace("Nusa Tenggara ", "NT ")
    while font.getlength(text) > width - 10 and size > 8:
        size -= 1
        font = ImageFont.truetype(str(FONT), size)
    tag = Image.new("RGB", (min(width, int(font.getlength(text)) + 8), size + 6), (21, 16, 12))
    ImageDraw.Draw(tag).text((4, tag.height // 2 - 1), text, fill="white", font=font, anchor="lm")
    return np.asarray(tag)


class Coastlines:
    def __init__(self, width: int, height: int, density: int, labels: bool) -> None:
        self.width = width
        self.height = height
        self.labels = labels
        self.atlas = load_image("indonesia.jpg")
        self.names = json.loads((ASSETS / "names.json").read_text(encoding="utf-8"))
        with np.load(ASSETS / "coasts.npz") as data:
            self.tiles = data["tiles"].astype(np.int32)
            self.positions = data["positions"]
            self.masks = np.unpackbits(data["masks"], axis=1).reshape(-1, SAMPLE_HEIGHT, SAMPLE_WIDTH)
        self.regions = self.tiles[:, 3]
        self.columns = max(1, round(density * width / max(width, height * 4 / 3)))
        self.rows = max(1, round(density * height / max(height, width * 3 / 4)))
        self.sample_size = self.columns * SAMPLE_WIDTH, self.rows * SAMPLE_HEIGHT
        self.tile_size = round(width / self.columns), round(height / self.rows)
        self.count = self.rows * self.columns
        self.previous = None
        coverage = self.masks.sum(axis=(1, 2))
        self.shore = np.flatnonzero((coverage > 0) & (coverage < 192))
        self.land = np.flatnonzero(coverage == 192)
        self.water = np.flatnonzero(coverage == 0)
        cv2.setRNGSeed(135)
        self.features = descriptors(self.masks[self.shore])
        self.index = cv2.flann_Index(self.features, {"algorithm": 1, "trees": 3})
        self.tags = [label(name, self.tile_size[0]) for name in self.names] if labels else []
        self.tile = lru_cache(maxsize=min(512, 48000000 // (3 * self.tile_size[0] * self.tile_size[1])))(self._tile)

    def _tile(self, index: int) -> np.ndarray:
        x, y, w, p = self.tiles[index]
        crop = self.atlas[y : y + w * 3 // 4, x : x + w]
        image = cv2.resize(
            crop, self.tile_size, interpolation=cv2.INTER_AREA if w > self.tile_size[0] else cv2.INTER_LINEAR
        )
        if self.labels and self.tile_size[0] >= 80:
            tag = self.tags[p]
            h, w = tag.shape[:2]
            image[:h, :w] = tag
        if self.labels:
            image[0] = image[:, 0] = (25, 18, 11)
        return image

    def match(self, gray: np.ndarray, threshold: int) -> tuple[np.ndarray, np.ndarray, float]:
        reduced = cv2.resize(gray, self.sample_size, interpolation=cv2.INTER_AREA)
        binary = (reduced >= threshold).astype(np.uint8)
        blocks = binary.reshape(self.rows, 12, self.columns, 16).transpose(0, 2, 1, 3).reshape(self.count, 12, 16)
        area = blocks.sum(axis=(1, 2))
        cells = np.arange(self.count)
        chosen = np.where(
            area > 96, self.land[(53 * cells + 31) % len(self.land)], self.water[(131 * cells + 17) % len(self.water)]
        )
        mixed = np.flatnonzero((area > 0) & (area < 192))
        if mixed.size:
            targets = blocks[mixed]
            nearest, _ = self.index.knnSearch(descriptors(targets), 8, params={"checks": 64})
            candidates = np.column_stack((self.shore[nearest], chosen[mixed]))
            errors = np.count_nonzero(self.masks[candidates] != targets[:, None], axis=(2, 3))
            chosen[mixed] = candidates[np.arange(len(mixed)), errors.argmin(axis=1)]
        if self.previous is not None:
            old = np.count_nonzero(self.masks[self.previous] != blocks, axis=(1, 2))
            new = np.count_nonzero(self.masks[chosen] != blocks, axis=(1, 2))
            keep = old <= new + np.where(new > 0, 3, 0)
            chosen[keep] = self.previous[keep]
        self.previous = chosen
        matched = (
            self.masks[chosen].reshape(self.rows, self.columns, 12, 16).transpose(0, 2, 1, 3).reshape(binary.shape)
        )
        return chosen, matched * 255, 100 * float(np.mean(matched == binary))

    def paint(self, indices: np.ndarray, gray: np.ndarray, tone: bool) -> np.ndarray:
        w, h = self.tile_size
        frame = np.empty((self.rows * h, self.columns * w, 3), np.uint8)
        for cell, index in enumerate(indices):
            row, col = divmod(cell, self.columns)
            frame[row * h : (row + 1) * h, col * w : (col + 1) * w] = self.tile(int(index))
        if frame.shape[:2] != (self.height, self.width):
            frame = cv2.resize(frame, (self.width, self.height))
        if tone:
            light = cv2.resize(gray, (self.width, self.height))
            cv2.addWeighted(frame, 0.68, cv2.cvtColor(light, cv2.COLOR_GRAY2BGR), 0.48, -10, frame)
        return frame
