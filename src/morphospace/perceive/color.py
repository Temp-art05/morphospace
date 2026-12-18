"""Màu: OKLab (Ottosson 2020), k-means++ tất định, độ rực Hasler–Süsstrunk, tương phản, nóng/lạnh.

Viết bằng numpy (không cần scikit-learn/coloraide) để chạy thật trong gate và tất định theo seed.
"""

from __future__ import annotations

import numpy as np

from morphospace.perceive.base import FeatureOut

MAX_PIXELS = 20_000
WARM_HUE_DEG = (-20.0, 115.0)  # cung ấm trong OKLab: hồng-đỏ → cam → vàng
MIN_CHROMA = 0.02

_M1 = np.array(
    [
        [0.4122214708, 0.5363325363, 0.0514459929],
        [0.2119034982, 0.6806995451, 0.1073969566],
        [0.0883024619, 0.2817188376, 0.6299787005],
    ]
)
_M2 = np.array(
    [
        [0.2104542553, 0.7936177850, -0.0040720468],
        [1.9779984951, -2.4285922050, 0.4505937099],
        [0.0259040371, 0.7827717662, -0.8086757660],
    ]
)


def _pixels(img: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    px = img.reshape(-1, 3) if mask is None else img[mask]
    return px.reshape(-1, 3)


def srgb_to_oklab(rgb: np.ndarray) -> np.ndarray:
    """[..., 3] sRGB (uint8 0–255 hoặc float 0–1) → [..., 3] OKLab (L, a, b)."""
    x = np.asarray(rgb, dtype=np.float64)
    if np.issubdtype(np.asarray(rgb).dtype, np.integer):
        x = x / 255.0
    lin = np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)
    lms = lin @ _M1.T
    return np.cbrt(lms) @ _M2.T


def _sample(px: np.ndarray, seed: int) -> np.ndarray:
    if len(px) <= MAX_PIXELS:
        return px
    idx = np.random.default_rng(seed).choice(len(px), MAX_PIXELS, replace=False)
    return px[np.sort(idx)]


def kmeans(x: np.ndarray, k: int = 5, seed: int = 0, iters: int = 30) -> tuple[np.ndarray, np.ndarray]:
    """k-means++ tất định. Trả (tâm [k, d], nhãn [n]). Ít điểm phân biệt hơn k ⇒ cụm rỗng."""
    rng = np.random.default_rng(seed)
    n = len(x)
    centers = [x[rng.integers(n)]]
    for _ in range(1, k):
        d2 = np.min(((x[:, None, :] - np.array(centers)[None]) ** 2).sum(-1), axis=1)
        tot = d2.sum()
        centers.append(x[rng.choice(n, p=d2 / tot)] if tot > 0 else x[rng.integers(n)])
    c = np.array(centers, dtype=np.float64)
    labels = np.zeros(n, dtype=np.int64)
    for _ in range(iters):
        labels = ((x[:, None, :] - c[None]) ** 2).sum(-1).argmin(1)
        new = c.copy()
        for j in range(k):
            m = labels == j
            if m.any():
                new[j] = x[m].mean(0)
        if np.allclose(new, c):
            break
        c = new
    return c, labels


def palette(img: np.ndarray, k: int = 5, seed: int = 0, mask: np.ndarray | None = None) -> list[dict]:
    """k swatch theo tỉ lệ giảm dần: {share, oklab, hex}."""
    px = _sample(_pixels(img, mask), seed)
    if len(px) == 0:
        return []
    lab = srgb_to_oklab(px)
    c, labels = kmeans(lab, k=k, seed=seed)
    out = []
    for j in range(k):
        m = labels == j
        share = float(m.mean())
        rgb = px[m].mean(0) if m.any() else np.zeros(3)
        hexs = "#" + "".join(f"{int(round(v)):02x}" for v in rgb)
        out.append({"share": share, "oklab": [round(float(v), 5) for v in c[j]], "hex": hexs})
    out.sort(key=lambda s: (-s["share"], s["hex"]))
    return out


def colourfulness(img: np.ndarray, mask: np.ndarray | None = None) -> float:
    """Hasler & Süsstrunk (2003): σ_rgyb + 0.3·μ_rgyb trên kênh rg = R−G, yb = ½(R+G)−B."""
    px = _pixels(img, mask).astype(np.float64)
    if len(px) == 0:
        return 0.0
    rg = px[:, 0] - px[:, 1]
    yb = 0.5 * (px[:, 0] + px[:, 1]) - px[:, 2]
    return float(np.hypot(rg.std(), yb.std()) + 0.3 * np.hypot(rg.mean(), yb.mean()))


def contrast_rms(img: np.ndarray, mask: np.ndarray | None = None) -> float:
    px = _pixels(img, mask)
    return float(srgb_to_oklab(px)[:, 0].std()) if len(px) else 0.0


def mean_l(img: np.ndarray, mask: np.ndarray | None = None) -> float:
    px = _pixels(img, mask)
    return float(srgb_to_oklab(px)[:, 0].mean()) if len(px) else 0.0


def warm_ratio(img: np.ndarray, mask: np.ndarray | None = None) -> float:
    """Tỉ lệ điểm ảnh có màu (chroma > 0.02) nằm trong cung hue ấm; không có điểm có màu ⇒ 0."""
    lab = srgb_to_oklab(_pixels(img, mask))
    if len(lab) == 0:
        return 0.0
    chroma = np.hypot(lab[:, 1], lab[:, 2])
    colored = chroma > MIN_CHROMA
    if not colored.any():
        return 0.0
    hue = np.degrees(np.arctan2(lab[colored, 2], lab[colored, 1]))
    lo, hi = WARM_HUE_DEG
    return float(((hue >= lo) & (hue <= hi)).mean())


def delta_e(img: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    """Khoảng cách OKLab giữa màu trung bình hai vùng."""
    pa, pb = _pixels(img, a), _pixels(img, b)
    if not len(pa) or not len(pb):
        return 0.0
    return float(np.linalg.norm(srgb_to_oklab(pa).mean(0) - srgb_to_oklab(pb).mean(0)))


def image_features(
    img: np.ndarray,
    *,
    k: int = 5,
    seed: int = 0,
    region: str = "full",
    mask: np.ndarray | None = None,
    masks: dict[str, np.ndarray] | None = None,
    segment: str = "full",
) -> list[FeatureOut]:
    """Đặc trưng màu một ảnh (vùng `region` theo `mask`). 

    `masks` (cta/background…) ⇒ thêm đặc trưng từng vùng.
    """
    p = "color." if region == "full" else f"color.{region}."
    feats = [
        FeatureOut(f"{p}swatch_{i}", s["share"], {"oklab": s["oklab"], "hex": s["hex"]}, segment)
        for i, s in enumerate(palette(img, k=k, seed=seed, mask=mask))
    ]
    feats += [
        FeatureOut(f"{p}colourfulness", colourfulness(img, mask), segment=segment),
        FeatureOut(f"{p}contrast_rms", contrast_rms(img, mask), segment=segment),
        FeatureOut(f"{p}warm_ratio", warm_ratio(img, mask), segment=segment),
        FeatureOut(f"{p}mean_L", mean_l(img, mask), segment=segment),
    ]
    for name, m in (masks or {}).items():
        if m.shape == img.shape[:2] and m.any():
            feats += image_features(img, k=k, seed=seed, region=name, mask=m, segment=segment)
    if masks and "cta" in masks and "background" in masks:
        feats.append(FeatureOut("color.cta_vs_bg_deltaE", delta_e(img, masks["cta"], masks["background"]),
                                segment=segment))  # fmt: skip
    return feats
