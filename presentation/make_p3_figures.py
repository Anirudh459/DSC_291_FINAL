"""Cuts results/step6/step6_fit.png (2 x 2 panels) into the single panels used on the P3 slides.

Run from the repo root after src/step6_fit.py:
    python3 presentation/make_p3_figures.py

Writes results/step6/slide_fit_top.png (full range + zoom), slide_profile.png and slide_gof.png.
"""
from pathlib import Path

from PIL import Image

STEP6 = Path(__file__).resolve().parent.parent / "results" / "step6"
im = Image.open(STEP6 / "step6_fit.png")
w, h = im.size
im.crop((0, 0, w, h // 2)).save(STEP6 / "slide_fit_top.png")
im.crop((0, h // 2, w // 2, h)).save(STEP6 / "slide_profile.png")
im.crop((w // 2, h // 2, w, h)).save(STEP6 / "slide_gof.png")
print("slide_fit_top.png, slide_profile.png, slide_gof.png written to", STEP6)
