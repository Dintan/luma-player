#!/usr/bin/env python3
"""Measure HDR->SDR tone-mapping output objectively.

Usage:
  python scripts/compare-tonemap.py <image_a> [image_b]

Prints letterbox-trimmed luminance/colour stats for each image and, when two
are supplied, a side-by-side delta table. All values are display-referred
sRGB in 0..1 (0 = black, 1 = white).

Requires: pillow, numpy
"""
import sys

import numpy as np
from PIL import Image


def metrics(path):
    im = Image.open(path).convert("RGB")
    a = np.asarray(im).astype(np.float32) / 255.0
    h, w, _ = a.shape

    # Trim letterbox / pillarbox bars so they do not skew the histogram.
    rowmax = a.max(axis=(1, 2))
    colmax = a.max(axis=(0, 2))
    top, bot = 0, h - 1
    while top < h and rowmax[top] < 0.02:
        top += 1
    while bot >= 0 and rowmax[bot] < 0.02:
        bot -= 1
    left, right = 0, w - 1
    while left < w and colmax[left] < 0.02:
        left += 1
    while right >= 0 and colmax[right] < 0.02:
        right -= 1
    c = a[max(top, 0):bot + 1, max(left, 0):right + 1]

    r, g, b = c[..., 0], c[..., 1], c[..., 2]
    lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
    mx = c.max(axis=-1)
    mn = c.min(axis=-1)
    sat = np.where(mx > 0.001, (mx - mn) / np.maximum(mx, 1e-6), 0.0)

    pct = lambda m: float(np.mean(m) * 100.0)
    hi_thr = np.percentile(lum, 98)
    return {
        "size": (w, h),
        "active": c.shape[0] * c.shape[1],
        "mean": float(lum.mean()),
        "median": float(np.median(lum)),
        "p05": float(np.percentile(lum, 5)),
        "p50": float(np.percentile(lum, 50)),
        "p95": float(np.percentile(lum, 95)),
        "p99": float(np.percentile(lum, 99)),
        "max": float(lum.max()),
        "lt_0.05": pct(lum < 0.05),
        "lt_0.15": pct(lum < 0.15),
        "gt_0.65": pct(lum > 0.65),
        "gt_0.90": pct(lum > 0.90),
        "clip_gt_0.98": pct(lum > 0.98),
        "mean_r": float(r.mean()),
        "mean_g": float(g.mean()),
        "mean_b": float(b.mean()),
        "sat_mean": float(sat.mean()),
        "sat_hi": float(sat[lum >= hi_thr].mean()),
    }


ROWS = [
    ("mean", "mean luminance"),
    ("median", "median luminance"),
    ("p05", "5th percentile"),
    ("p50", "50th percentile"),
    ("p95", "95th percentile"),
    ("p99", "99th percentile"),
    ("max", "MAX luminance  <-- headroom"),
    ("lt_0.05", "% below 0.05"),
    ("lt_0.15", "% below 0.15"),
    ("gt_0.65", "% above 0.65"),
    ("gt_0.90", "% above 0.90"),
    ("clip_gt_0.98", "% clipped >0.98"),
    ("mean_r", "mean R"),
    ("mean_g", "mean G"),
    ("mean_b", "mean B"),
    ("sat_mean", "mean saturation"),
    ("sat_hi", "highlight saturation"),
]


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    paths = sys.argv[1:3]
    stats = [metrics(p) for p in paths]

    print("\nactive pixels: " + ", ".join(f"{s['active']:,}" for s in stats))
    print()
    if len(stats) == 1:
        s = stats[0]
        for key, label in ROWS:
            print(f"  {label:24s} {s[key]:9.4f}")
        return

    a, b = stats
    print(f"  {'metric':24s} {'A':>9s} {'B':>9s} {'B-A':>9s}")
    print("  " + "-" * 55)
    for key, label in ROWS:
        print(f"  {label:24s} {a[key]:9.4f} {b[key]:9.4f} {b[key] - a[key]:+9.4f}")


if __name__ == "__main__":
    main()
