"""Generate the Windows application icon (packaging/app.ico) from the DII tower SVG.

Renders the gold Beyazıt Tower mark onto a dark, softly-glowing rounded tile so it stays legible at
taskbar sizes, and writes a multi-resolution ``.ico``.

Run:  python packaging/make_icon.py
Needs: PySide6 (QtSvg) + Pillow. Re-run whenever the logo or brand colours change.
"""

from __future__ import annotations

import io
import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PIL import Image, ImageDraw, ImageFilter  # noqa: E402
from PySide6.QtCore import QBuffer, QByteArray, QIODevice  # noqa: E402
from PySide6.QtGui import QImage, QPainter  # noqa: E402
from PySide6.QtSvg import QSvgRenderer  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SVG = ROOT / "src" / "dataset_wrangler" / "ui" / "assets" / "dii_tower.svg"
OUT_ICO = ROOT / "packaging" / "app.ico"
OUT_PNG = ROOT / "packaging" / "app_icon_preview.png"

CANVAS = 512
BG = (10, 10, 10, 255)          # brand near-black
GLOW = (218, 166, 90, 115)      # gold
ICO_SIZES = [(256, 256), (128, 128), (64, 64), (48, 48), (32, 32), (16, 16)]


def _qimage_to_pil(img: QImage) -> Image.Image:
    ba = QByteArray()
    buf = QBuffer(ba)
    buf.open(QIODevice.OpenModeFlag.WriteOnly)
    img.save(buf, "PNG")
    buf.close()
    return Image.open(io.BytesIO(bytes(ba))).convert("RGBA")


def _render_tower(height: int) -> Image.Image:
    renderer = QSvgRenderer(str(SVG))
    size = renderer.defaultSize()
    width = max(1, round(height * size.width() / size.height()))
    img = QImage(width, height, QImage.Format.Format_ARGB32)
    img.fill(0)
    painter = QPainter(img)
    renderer.render(painter)
    painter.end()
    return _qimage_to_pil(img)


def build_icon() -> Image.Image:
    canvas = Image.new("RGBA", (CANVAS, CANVAS), BG)

    # Soft gold glow behind the tower.
    glow = Image.new("RGBA", (CANVAS, CANVAS), (0, 0, 0, 0))
    draw = ImageDraw.Draw(glow)
    cx, cy, rad = CANVAS // 2, int(CANVAS * 0.46), 165
    draw.ellipse([cx - rad, cy - rad, cx + rad, cy + rad], fill=GLOW)
    glow = glow.filter(ImageFilter.GaussianBlur(70))
    canvas = Image.alpha_composite(canvas, glow)

    # Tower, centred, ~72% of the tile height.
    tower = _render_tower(760)
    target_h = int(CANVAS * 0.72)
    target_w = max(1, round(tower.width * target_h / tower.height))
    tower = tower.resize((target_w, target_h), Image.LANCZOS)
    canvas.alpha_composite(tower, ((CANVAS - target_w) // 2, (CANVAS - target_h) // 2))

    # Rounded-square mask (content sits on an opaque tile, so this just rounds the corners).
    mask = Image.new("L", (CANVAS, CANVAS), 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, CANVAS - 1, CANVAS - 1], radius=96, fill=255)
    canvas.putalpha(mask)
    return canvas


def main() -> None:
    app = QApplication.instance() or QApplication([])  # noqa: F841 - needed for QImage/QPainter
    icon = build_icon()
    icon.save(OUT_ICO, format="ICO", sizes=ICO_SIZES)
    icon.save(OUT_PNG)
    print(f"Wrote {OUT_ICO} ({', '.join(f'{w}x{h}' for w, h in ICO_SIZES)})")
    print(f"Preview: {OUT_PNG}")


if __name__ == "__main__":
    main()
