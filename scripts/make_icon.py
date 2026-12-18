#!/usr/bin/env python3
"""Generate icon.png (256x256) — minimalist page-on-teal glyph for Folio."""
import pathlib

from PIL import Image, ImageDraw

S = 256
img = Image.new("RGBA", (S, S), (0, 0, 0, 0))
d = ImageDraw.Draw(img)
d.rounded_rectangle([8, 8, S - 8, S - 8], radius=48, fill=(24, 42, 48, 255))
px, py, pw, ph = 72, 56, 112, 144
d.rectangle([px, py, px + pw, py + ph], fill=(245, 242, 235, 255))
fold = 28
d.polygon(
    [(px + pw - fold, py), (px + pw, py + fold), (px + pw - fold, py + fold)],
    fill=(200, 196, 186, 255),
)
d.polygon(
    [(px + pw - fold, py), (px + pw, py + fold), (px + pw - fold, py + fold)],
    outline=(24, 42, 48, 255),
)
for i, w in enumerate([72, 56, 64]):
    y = py + 48 + i * 22
    d.rounded_rectangle([px + 16, y, px + 16 + w, y + 8], radius=4, fill=(24, 42, 48, 255))

dest = pathlib.Path(__file__).resolve().parent.parent / "icon.png"
img.save(dest)
print(f"wrote {dest} ({img.size})")