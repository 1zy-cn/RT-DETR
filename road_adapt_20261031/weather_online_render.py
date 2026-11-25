"""Deterministic RGB weather degradations for SVRDD local experiments.

This is a controlled image-degradation renderer, not calibrated physical weather.
Severity 3 belongs to the pilot/stress protocol; callers decide training exposure.
Only NumPy and OpenCV are required. Never changes source pixels or labels.
"""
from __future__ import annotations

import copy
from numbers import Integral

import cv2
import numpy as np

RENDERER_VERSION = "svrdd-online-rgb-20261126-r1"
PARAMETER_RANGES = {
    "fog": {
        1: {"transmittance_base": [0.87, 0.92], "transmittance_variation": 0.015},
        2: {"transmittance_base": [0.77, 0.84], "transmittance_variation": 0.025},
        3: {"transmittance_base": [0.65, 0.73], "transmittance_variation": 0.035},
    },
    "rain": {
        1: {"streaks_per_mp": [110, 170], "opacity": [0.12, 0.18],
            "darken_srgb": [0.95, 0.98], "scale_probabilities": [0.65, 0.28, 0.07]},
        2: {"streaks_per_mp": [220, 320], "opacity": [0.20, 0.28],
            "darken_srgb": [0.90, 0.95], "scale_probabilities": [0.60, 0.30, 0.10]},
        3: {"streaks_per_mp": [380, 520], "opacity": [0.28, 0.36],
            "darken_srgb": [0.84, 0.90], "scale_probabilities": [0.55, 0.32, 0.13]},
    },
    "lowlight": {
        1: {"exposure_linear": [0.62, 0.76], "shot_variance_coefficient": [0.0001, 0.0002],
            "read_noise_sigma_linear": [0.00015, 0.00035]},
        2: {"exposure_linear": [0.36, 0.48], "shot_variance_coefficient": [0.0002, 0.0004],
            "read_noise_sigma_linear": [0.0003, 0.0007]},
        3: {"exposure_linear": [0.20, 0.28], "shot_variance_coefficient": [0.0004, 0.0007],
            "read_noise_sigma_linear": [0.0006, 0.0012]},
    },
}


def render_weather(image: np.ndarray, condition: str, severity: int, seed: int) -> tuple[np.ndarray, dict]:
    """Return an independent RGB uint8 image and JSON-serializable provenance.

    image: nonempty HxWx3 RGB uint8 array (read-only/strided arrays are accepted).
    condition: fog, rain, lowlight with severity 1..3, or clear with severity 0.
    seed: unsigned 64-bit integer. Uses a local generator; no worker/global RNG state.
    """
    if not isinstance(image, np.ndarray) or image.dtype != np.uint8:
        raise ValueError("image must be a nonempty HxWx3 RGB uint8 numpy array")
    if image.ndim != 3 or image.shape[2] != 3 or min(image.shape[:2]) <= 0:
        raise ValueError("image must be a nonempty HxWx3 RGB uint8 numpy array")
    if not isinstance(severity, Integral) or isinstance(severity, (bool, np.bool_)):
        raise ValueError("severity must be an integer")
    if not isinstance(seed, Integral) or isinstance(seed, (bool, np.bool_)) or not 0 <= int(seed) < 2**64:
        raise ValueError("seed must be an unsigned 64-bit integer")
    severity, seed = int(severity), int(seed)
    if condition == "clear":
        if severity != 0:
            raise ValueError("clear requires severity 0")
    elif condition not in PARAMETER_RANGES or severity not in (1, 2, 3):
        raise ValueError("expected fog/rain/lowlight severity 1..3, or clear severity 0")

    provenance = {
        "renderer_version": RENDERER_VERSION, "input_color_order": "RGB",
        "condition": condition, "severity": severity, "seed": seed,
        "rng": "numpy.default_rng/PCG64", "geometry_preserved": True,
        "physically_calibrated": False,
    }
    if condition == "clear":
        provenance["configured_range"] = {}
        provenance["realized"] = {"exact_pixel_copy": True}
        return image.copy(order="C"), provenance

    config = PARAMETER_RANGES[condition][severity]
    provenance["configured_range"] = copy.deepcopy(config)
    rng = np.random.default_rng(seed)
    height, width = image.shape[:2]
    values = image.astype(np.float32) / np.float32(255.0)

    if condition == "fog":
        base = float(rng.uniform(*config["transmittance_base"]))
        variation = float(config["transmittance_variation"])
        coarse = rng.uniform(-1, 1, (max(2, height // 160), max(2, width // 160))).astype(np.float32)
        field = cv2.resize(coarse, (width, height), interpolation=cv2.INTER_CUBIC)
        # Bicubic interpolation can overshoot: bound the field before transmittance.
        field = np.clip(field, -1, 1)
        transmittance = np.clip(base + variation * field, 0.60, 0.97)
        airlight = np.array([232, 235, 238], dtype=np.float32) / 255
        output = values * transmittance[..., None] + airlight * (1 - transmittance[..., None])
        provenance["realized"] = {
            "transmittance_base": base, "transmittance_variation": variation,
            "transmittance_min": float(transmittance.min()),
            "transmittance_max": float(transmittance.max()),
            "airlight_rgb_255": [232, 235, 238], "scene_depth_used": False,
            "field_coarse_shape": list(coarse.shape),
        }

    elif condition == "rain":
        density = float(rng.uniform(*config["streaks_per_mp"]))
        opacity = float(rng.uniform(*config["opacity"]))
        darken = float(rng.uniform(*config["darken_srgb"]))
        count = max(0, round(density * height * width / 1_000_000))
        scales = rng.choice(3, size=count, p=config["scale_probabilities"])
        length_ranges = ((7, 14), (15, 28), (29, 45))
        geometry_scale = max(0.25, min(height, width) / 1024.0)
        wind_sign = int(rng.choice([-1, 1]))
        angle_degrees = float(rng.uniform(8, 18))
        layer = np.zeros((height, width), dtype=np.uint8)
        for scale in scales:
            x, y = int(rng.integers(width)), int(rng.integers(height))
            length = max(2, round(rng.uniform(*length_ranges[int(scale)]) * geometry_scale))
            angle = np.deg2rad(angle_degrees + float(rng.uniform(-2, 2)))
            drift = round(np.tan(angle) * length) * wind_sign
            thickness = 2 if int(scale) == 2 and geometry_scale >= 1 else 1
            intensity = int(rng.integers(170, 241))
            cv2.line(layer, (x, y), (x + drift, y + length), intensity, thickness, cv2.LINE_AA)
        blur_sigma = float(rng.uniform(0.35, 0.65))
        alpha = cv2.GaussianBlur(layer.astype(np.float32) / 255, (3, 3), blur_sigma) * opacity
        rain_color = np.array([210, 218, 226], dtype=np.float32) / 255
        output = values * darken * (1 - alpha[..., None]) + rain_color * alpha[..., None]
        provenance["realized"] = {
            "streaks_per_mp": density, "streak_count": count, "opacity": opacity,
            "darken_srgb": darken, "angle_degrees_from_vertical": angle_degrees,
            "wind_sign": wind_sign, "length_reference_short_side": 1024,
            "length_reference_ranges": [list(pair) for pair in length_ranges],
            "length_geometry_scale": geometry_scale,
            "scale_counts": [int((scales == index).sum()) for index in range(3)],
            "blur_sigma": blur_sigma, "rain_color_rgb_255": [210, 218, 226],
            "full_physical_rain_simulation": False,
        }

    else:
        exposure = float(rng.uniform(*config["exposure_linear"]))
        shot_coefficient = float(rng.uniform(*config["shot_variance_coefficient"]))
        read_sigma = float(rng.uniform(*config["read_noise_sigma_linear"]))
        linear = np.where(values <= 0.04045, values / 12.92, ((values + 0.055) / 1.055) ** 2.4)
        signal = linear * exposure
        sigma = np.sqrt(shot_coefficient * signal + read_sigma**2)
        # Independent RGB noise, with variance tied to exposed signal plus read noise.
        noisy = signal + rng.standard_normal(signal.shape, dtype=np.float32) * sigma
        clipped_low, clipped_high = float((noisy < 0).mean()), float((noisy > 1).mean())
        noisy = np.clip(noisy, 0, 1)
        output = np.where(noisy <= 0.0031308, noisy * 12.92, 1.055 * noisy ** (1 / 2.4) - 0.055)
        provenance["realized"] = {
            "exposure_linear": exposure, "shot_variance_coefficient": shot_coefficient,
            "read_noise_sigma_linear": read_sigma, "encoding": "sRGB",
            "extra_gamma": None, "noise_channels_independent": True,
            "linear_clipped_low_fraction": clipped_low, "linear_clipped_high_fraction": clipped_high,
            "noise_model": "heteroscedastic Gaussian approximation; not camera calibrated",
        }

    result = np.ascontiguousarray(np.rint(np.clip(output, 0, 1) * 255).astype(np.uint8))
    return result, provenance

