"""Plain PNG line charts with the Python standard library only.

Part of a toy illustration on synthetic data. It is used only when
matplotlib is not installed, so the demo always writes results/figure.png.
It draws grayscale lines, markers and upper case text with a tiny built-in
3x5 bitmap font. The output is 900x540 pixels.
"""
import math
import struct
import zlib

# 3 columns x 5 rows per glyph, read row by row from the top.
_FONT = {
    "A": "010101111101101", "B": "110101110101110", "C": "011100100100011",
    "D": "110101101101110", "E": "111100110100111", "F": "111100110100100",
    "G": "011100101101011", "H": "101101111101101", "I": "111010010010111",
    "J": "001001001101010", "K": "101101110101101", "L": "100100100100111",
    "M": "101111111101101", "N": "110101101101101", "O": "010101101101010",
    "P": "110101110100100", "Q": "010101101110011", "R": "110101110101101",
    "S": "011100010001110", "T": "111010010010010", "U": "101101101101111",
    "V": "101101101101010", "W": "101101111111101", "X": "101101010101101",
    "Y": "101101010010010", "Z": "111001010100111", "0": "111101101101111",
    "1": "010110010010111", "2": "110001010100111", "3": "110001010001110",
    "4": "101101111001001", "5": "111100110001110", "6": "011100111101111",
    "7": "111001010010010", "8": "111101111101111", "9": "111101111001110",
    ".": "000000000000010", "/": "001001010100100", "=": "000111000111000",
    "(": "001010010010001", ")": "100010010010100", ",": "000000000010100",
    "-": "000000111000000", "^": "010101000000000", "[": "011010010010011",
    "]": "110010010010110", ":": "000010000010000", " ": "000000000000000",
}
_DASH = {"-": 0, "--": 6, ":": 2}


class Canvas:
    """Grayscale pixel buffer. 0 is black and 255 is white."""

    def __init__(self, w, h):
        self.w, self.h = w, h
        self.px = bytearray([255]) * (w * h)

    def dot(self, x, y, v=0):
        if 0 <= x < self.w and 0 <= y < self.h:
            self.px[y * self.w + x] = v

    def line(self, x0, y0, x1, y1, v=0, dash=0, thick=1):
        """Straight line, optionally dashed, thick pixels stacked downward."""
        steps = max(abs(x1 - x0), abs(y1 - y0), 1)
        for i in range(steps + 1):
            x = int(round(x0 + (x1 - x0) * i / steps))
            y = int(round(y0 + (y1 - y0) * i / steps))
            if dash and ((x + y) // dash) % 2:
                continue
            for d in range(thick):
                self.dot(x, y + d, v)

    def marker(self, x, y, kind, v=0):
        """Hollow square (o), filled square (s) or filled triangle (^)."""
        if kind == "s":
            for a in range(-3, 4):
                for b in range(-3, 4):
                    self.dot(x + a, y + b, v)
        elif kind == "o":
            for d in range(-3, 4):
                for a, b in ((x + d, y - 3), (x + d, y + 3), (x - 3, y + d), (x + 3, y + d)):
                    self.dot(a, b, v)
        elif kind == "^":
            for r in range(7):
                for d in range(-(r // 2), r // 2 + 1):
                    self.dot(x + d, y - 3 + r, v)

    def text(self, x, y, s, v=0, scale=2, vertical=False):
        """Upper case text. Vertical text reads from bottom to top."""
        for i, ch in enumerate(s.upper()):
            bits = _FONT.get(ch, _FONT[" "])
            for r in range(5):
                for c in range(3):
                    if bits[r * 3 + c] == "0":
                        continue
                    for a in range(scale):
                        for b in range(scale):
                            if vertical:
                                self.dot(x + r * scale + a, y - (i * 4 + c) * scale - b, v)
                            else:
                                self.dot(x + (i * 4 + c) * scale + a, y + r * scale + b, v)

    def save(self, path):
        """Write an 8 bit grayscale PNG."""
        raw = b"".join(b"\x00" + bytes(self.px[y * self.w:(y + 1) * self.w])
                        for y in range(self.h))

        def chunk(tag, data):
            crc = zlib.crc32(tag + data) & 0xFFFFFFFF
            return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

        header = struct.pack(">IIBBBBB", self.w, self.h, 8, 0, 0, 0, 0)
        png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
               + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))
        with open(path, "wb") as fh:
            fh.write(png)


def _fmt(v):
    """Short tick label."""
    return str(int(v)) if float(v).is_integer() else "%g" % v


def _panel(cv, box, p):
    """Draw one subplot described by the dict p inside the pixel box."""
    x0, y0, x1, y1 = box
    (xa, xb), (ya, yb) = p["xlim"], p["ylim"]
    f = math.log10 if p["xlog"] else (lambda v: v)

    def X(v):
        return int(round(x0 + (f(v) - f(xa)) / (f(xb) - f(xa)) * (x1 - x0)))

    def Y(v):
        v = min(max(v, ya), yb)
        return int(round(y1 - (v - ya) / (yb - ya) * (y1 - y0)))

    for a, b, c, d in ((x0, y0, x1, y0), (x0, y1, x1, y1), (x0, y0, x0, y1), (x1, y0, x1, y1)):
        cv.line(a, b, c, d)
    for s in p["series"]:
        pts = [(X(a), Y(b)) for a, b in zip(s["x"], s["y"])]
        for (a, b), (c, d) in zip(pts, pts[1:]):
            cv.line(a, b, c, d, s["gray"], _DASH[s["ls"]], 2)
        if s["marker"]:
            for a, b in pts:
                cv.marker(a, b, s["marker"], s["gray"])
    for v in p["xticks"]:
        lab = _fmt(v)
        cv.line(X(v), y1, X(v), y1 + 5)
        cv.text(X(v) - len(lab) * 4, y1 + 9, lab)
    for v in p["yticks"]:
        lab = _fmt(v)
        cv.line(x0 - 5, Y(v), x0, Y(v))
        cv.text(x0 - 9 - len(lab) * 8, Y(v) - 5, lab)
    xc = (x0 + x1) // 2
    cv.text(xc - len(p["xlabel"]) * 4, y1 + 26, p["xlabel"])
    cv.text(x0 - 62, (y0 + y1) // 2 + len(p["ylabel"]) * 4, p["ylabel"], vertical=True)
    cv.text(xc - len(p["title"]) * 4, y0 - 16, p["title"])
    lx = x0 + int(p["legend_x"] * (x1 - x0))
    ly = y0 + 8 + int(p["legend_y"] * (y1 - y0))
    for s in p["series"]:
        if not s["label"]:
            continue
        cv.line(lx, ly + 4, lx + 22, ly + 4, s["gray"], _DASH[s["ls"]], 2)
        if s["marker"]:
            cv.marker(lx + 11, ly + 4, s["marker"], s["gray"])
        cv.text(lx + 28, ly, s["label"])
        ly += 14


def draw_figure(path, panels, title, w=900, h=540):
    """Two side by side panels plus an overall title, saved as PNG."""
    cv = Canvas(w, h)
    cv.text(w // 2 - len(title) * 4, 10, title)
    for box, p in zip(((95, 50, 430, 455), (555, 50, 885, 455)), panels):
        _panel(cv, box, p)
    cv.save(path)
