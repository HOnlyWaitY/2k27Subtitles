"""Generate a crisp multi-resolution Windows .ico (64x64 + 32x32 PNG-in-ICO)
matching the golden circular '2K' badge icon used in the Match Console & tray.
Pure Python stdlib (no Pillow required).
"""

from __future__ import annotations

import math
from pathlib import Path
import struct
import zlib

# Crisp 5x7 bitmap glyphs for '2' and 'K'
GLYPHS: dict[str, list[str]] = {
    "2": [
        "01110",
        "10001",
        "00001",
        "00110",
        "01000",
        "10000",
        "11111",
    ],
    "K": [
        "10001",
        "10010",
        "10100",
        "11000",
        "10100",
        "10010",
        "10001",
    ],
}


def _png_chunk(tag: bytes, data: bytes) -> bytes:
    return (
        struct.pack(">I", len(data))
        + tag
        + data
        + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    )


def _encode_rgba_png(width: int, height: int, pixels: bytearray) -> bytes:
    raw = bytearray()
    stride = width * 4
    for y in range(height):
        raw.append(0)  # Filter type 0 (None)
        start = y * stride
        raw.extend(pixels[start : start + stride])
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", zlib.compress(bytes(raw), level=9))
        + _png_chunk(b"IEND", b"")
    )


def _blend(dst: tuple[int, int, int, int], src: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    sa = src[3] / 255.0
    da = dst[3] / 255.0
    out_a = sa + da * (1.0 - sa)
    if out_a <= 1e-6:
        return (0, 0, 0, 0)
    r = int(round((src[0] * sa + dst[0] * da * (1.0 - sa)) / out_a))
    g = int(round((src[1] * sa + dst[1] * da * (1.0 - sa)) / out_a))
    b = int(round((src[2] * sa + dst[2] * da * (1.0 - sa)) / out_a))
    return (min(255, r), min(255, g), min(255, b), min(255, int(round(out_a * 255.0))))


def render_badge_rgba(size: int) -> bytes:
    pixels = bytearray(size * size * 4)
    cx = (size - 1) / 2.0
    cy = (size - 1) / 2.0
    outer_r = size * 0.465
    inner_r = size * 0.425

    for y in range(size):
        for x in range(size):
            dx = x - cx
            dy = y - cy
            dist = math.hypot(dx, dy)
            idx = (y * size + x) * 4

            # Smooth anti-aliased outer gold circle with subtle top-to-bottom gradient
            if dist <= outer_r + 1.0:
                alpha_f = max(0.0, min(1.0, outer_r + 0.5 - dist))
                t = max(0.0, min(1.0, y / float(size)))
                if dist > inner_r:
                    # Warm deep amber rim (#D97706 -> #B45309)
                    r = int(217 + (180 - 217) * t)
                    g = int(119 + (83 - 119) * t)
                    b = int(6 + (9 - 6) * t)
                else:
                    # Bright golden gradient (#FBBF24 -> #F59E0B)
                    r = int(251 + (245 - 251) * t)
                    g = int(191 + (158 - 191) * t)
                    b = int(36 + (11 - 36) * t)
                a = int(round(alpha_f * 255.0))
                pixels[idx : idx + 4] = bytes((r, g, b, a))

    # Draw bold dark '2K' centered inside the badge (with subtle 1px bevel)
    # Total glyph box: 5 (for '2') + 1 (gap) + 5 (for 'K') = 11 cols x 7 rows
    scale = max(2, int(round(size * 0.056)))
    total_w = 11 * scale
    total_h = 7 * scale
    ox = int(round((size - total_w) / 2.0))
    oy = int(round((size - total_h) / 2.0))

    def _stamp_glyph(char: str, col_offset: int, color: tuple[int, int, int, int], dx_px: int = 0, dy_px: int = 0) -> None:
        rows = GLYPHS[char]
        for gy, row in enumerate(rows):
            for gx, ch in enumerate(row):
                if ch != "1":
                    continue
                px0 = ox + (col_offset + gx) * scale + dx_px
                py0 = oy + gy * scale + dy_px
                # Thicken slightly by +1px horizontally on >=48px sizes for bold look
                pad = 1 if size >= 48 else 0
                for py in range(py0, py0 + scale):
                    if not (0 <= py < size):
                        continue
                    for px in range(px0, px0 + scale + pad):
                        if not (0 <= px < size):
                            continue
                        idx = (py * size + px) * 4
                        dst = (pixels[idx], pixels[idx + 1], pixels[idx + 2], pixels[idx + 3])
                        out = _blend(dst, color)
                        pixels[idx : idx + 4] = bytes(out)

    # Subtle highlight below text for crisp contrast
    _stamp_glyph("2", 0, (254, 243, 199, 110), 0, 1)
    _stamp_glyph("K", 6, (254, 243, 199, 110), 0, 1)
    # Main crisp dark charcoal (#111827) lettering
    _stamp_glyph("2", 0, (17, 24, 39, 255), 0, 0)
    _stamp_glyph("K", 6, (17, 24, 39, 255), 0, 0)

    return _encode_rgba_png(size, size, pixels)


def build_ico(out_path: Path, sizes: tuple[int, ...] = (64, 48, 32, 16)) -> None:
    images: list[tuple[int, bytes]] = [(s, render_badge_rgba(s)) for s in sizes]
    count = len(images)
    header = struct.pack("<HHH", 0, 1, count)
    offset = 6 + 16 * count
    entries = bytearray()
    payload = bytearray()
    for size, png_data in images:
        dim = 0 if size >= 256 else size
        entries.extend(
            struct.pack(
                "<BBBBHHII",
                dim,
                dim,
                0,
                0,
                1,
                32,
                len(png_data),
                offset,
            )
        )
        payload.extend(png_data)
        offset += len(png_data)
    out_path.write_bytes(header + bytes(entries) + bytes(payload))


def main() -> None:
    out = Path(__file__).resolve().parent / "app.ico"
    build_ico(out)
    print(f"[OK] Generated {out} ({out.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
