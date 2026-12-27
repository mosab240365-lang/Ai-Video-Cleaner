"""Draws the program icon (icon.png and icon.ico) into the assets folder."""

import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtCore import QBuffer, QPointF, QRectF, Qt  # noqa: E402
from PySide6.QtGui import QColor, QGuiApplication, QImage, QPainter, QPen  # noqa: E402

ASSETS = Path(__file__).resolve().parents[1] / "src/cleanframe/gui/assets"


def draw(size: int) -> QImage:
    image = QImage(size, size, QImage.Format.Format_ARGB32)
    image.fill(Qt.GlobalColor.transparent)
    p = QPainter(image)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.scale(size / 256, size / 256)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor("#1d2a40"))
    p.drawRoundedRect(QRectF(8, 8, 240, 240), 52, 52)
    p.setPen(QPen(QColor("#5b9dff"), 18, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap,
                  Qt.PenJoinStyle.RoundJoin))
    for x, y, dx, dy in ((56, 68, 1, 1), (200, 68, -1, 1), (56, 188, 1, -1), (200, 188, -1, -1)):
        p.drawPolyline([QPointF(x + 36 * dx, y), QPointF(x, y), QPointF(x, y + 32 * dy)])
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor("white"))
    p.drawPolygon([QPointF(104, 88), QPointF(104, 168), QPointF(172, 128)])
    p.end()
    return image


def arrow(up: bool) -> QImage:
    image = QImage(18, 12, QImage.Format.Format_ARGB32)
    image.fill(Qt.GlobalColor.transparent)
    p = QPainter(image)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setPen(QPen(QColor("#c5ccd8"), 2.4, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap,
                  Qt.PenJoinStyle.RoundJoin))
    base, tip = (9, 3) if up else (3, 9)
    p.drawPolyline([QPointF(3, base), QPointF(9, tip), QPointF(15, base)])
    p.end()
    return image


def main() -> None:
    app = QGuiApplication([])
    ASSETS.mkdir(parents=True, exist_ok=True)
    draw(256).save(str(ASSETS / "icon.png"))
    arrow(True).save(str(ASSETS / "up.png"))
    arrow(False).save(str(ASSETS / "down.png"))
    pictures = []
    for size in (16, 24, 32, 48, 64, 128, 256):
        buffer = QBuffer()
        buffer.open(QBuffer.OpenModeFlag.WriteOnly)
        draw(size).save(buffer, "PNG")
        pictures.append((size, bytes(buffer.data())))
    header = (0).to_bytes(2, "little") + (1).to_bytes(2, "little") + \
        len(pictures).to_bytes(2, "little")
    offset, entries, data = 6 + 16 * len(pictures), b"", b""
    for size, png in pictures:
        entries += bytes([size % 256, size % 256, 0, 0]) + (1).to_bytes(2, "little") + \
            (32).to_bytes(2, "little") + len(png).to_bytes(4, "little") + \
            offset.to_bytes(4, "little")
        offset += len(png)
        data += png
    (ASSETS / "icon.ico").write_bytes(header + entries + data)
    del app


if __name__ == "__main__":
    main()
