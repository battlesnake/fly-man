"""Seeded small-RGB preprocessing; geometry and object identities stay outside it."""

from dataclasses import asdict, dataclass

import numpy as np
from PIL import Image, ImageFilter


@dataclass(frozen=True)
class VisionConfig:
    width: int = 64
    height: int = 64
    blur_radius: float = 1.2
    noise_bound: float = 2 / 255

    def __post_init__(self):
        if self.width < 1 or self.height < 1:
            raise ValueError("Positive image dimensions required")
        if not np.isfinite([self.blur_radius, self.noise_bound]).all() or self.blur_radius < 0 or not 0 <= self.noise_bound <= 1:
            raise ValueError("Invalid blur or noise setting")

    def manifest(self):
        return {**asdict(self), "colour_space": "renderer display RGB; no linear-light conversion",
                "order": "Gaussian blur, BOX area reduction, independent uniform bounded noise, clip [0,1]",
                "noise_temporal_model": "independent per call using the supplied generator"}


def small_rgb(frame, config, rng):
    """Return H×W×3 float32 in [0,1], without mutating the input frame."""
    if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError("Expected an H×W×3 uint8 renderer frame")
    if frame.shape[1] < config.width or frame.shape[0] < config.height:
        raise ValueError("The sensor only downsamples")
    source = Image.fromarray(frame)
    if config.blur_radius:
        source = source.filter(ImageFilter.GaussianBlur(config.blur_radius))
    image = source.resize((config.width, config.height), Image.Resampling.BOX)
    result = np.asarray(image, dtype=np.float32) / 255
    if config.noise_bound:
        result += rng.uniform(-config.noise_bound, config.noise_bound, result.shape).astype(np.float32)
    return np.clip(result, 0, 1)
