"""A small helper for drawing box-and-arrow SVG figures for the notes.

Text supports simple subscripts and superscripts: "z_t", "z_{t+1}", "s^k", "a_{t-1}".
Colours follow the course palette: dark labels, blue for inputs and world quantities, teal for
learned components and outputs, orange for active operations and warnings, purple for losses.
"""

import re
from html import escape
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "docs" / "assets" / "figures"
FONT = "Arial, Helvetica, sans-serif"
INK = "#1f2933"
COLOURS = {
    "blue": ("#2563eb", "#eff6ff"),
    "teal": ("#0f766e", "#ecfdf5"),
    "orange": ("#c2410c", "#fff7ed"),
    "purple": ("#7c3aed", "#f5f3ff"),
    "grey": ("#52606d", "#f5f7fa"),
}


def rich(s):
    """Convert a label with _ and ^ markers into SVG tspans."""
    out = []
    pattern = re.compile(r"([_^])(\{[^}]*\}|.)")
    pos = 0
    for m in pattern.finditer(s):
        out.append(escape(s[pos:m.start()]))
        body = m.group(2)
        if body.startswith("{"):
            body = body[1:-1]
        shift = "sub" if m.group(1) == "_" else "super"
        out.append(f'<tspan baseline-shift="{shift}" font-size="75%">{escape(body)}</tspan>')
        pos = m.end()
    out.append(escape(s[pos:]))
    return "".join(out)


class Fig:
    def __init__(self, name, width, height, title, desc):
        self.name, self.w, self.h = name, width, height
        self.title, self.desc = title, desc
        self.items = []

    def text(self, x, y, s, size=16, anchor="middle", colour=INK, weight="normal", italic=False):
        style = ' font-style="italic"' if italic else ""
        self.items.append(
            f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" fill="{colour}" '
            f'font-weight="{weight}"{style}>{rich(s)}</text>')

    def box(self, x, y, w, h, lines, colour="blue", size=16, dashed=False, bold_first=True):
        stroke, fill = COLOURS[colour]
        dash = ' stroke-dasharray="6 4"' if dashed else ""
        self.items.append(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" fill="{fill}" '
            f'stroke="{stroke}" stroke-width="2"{dash}/>')
        if isinstance(lines, str):
            lines = [lines]
        gap = size * 1.3
        y0 = y + h / 2 - gap * (len(lines) - 1) / 2 + size * 0.35
        for i, line in enumerate(lines):
            weight = "bold" if (i == 0 and bold_first and len(lines) > 1) else "normal"
            self.text(x + w / 2, y0 + i * gap, line, size=size if i == 0 else size - 2,
                      weight=weight)

    def arrow(self, x1, y1, x2, y2, colour="grey", label=None, lx=None, ly=None, dashed=False,
              size=14, anchor="middle"):
        stroke = COLOURS[colour][0]
        dash = ' stroke-dasharray="6 4"' if dashed else ""
        self.items.append(
            f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{stroke}" stroke-width="2.5"'
            f'{dash} marker-end="url(#head-{colour})"/>')
        if label:
            self.text(lx if lx is not None else (x1 + x2) / 2,
                      ly if ly is not None else (y1 + y2) / 2 - 8,
                      label, size=size, colour=stroke, anchor=anchor)

    def path(self, d, colour="grey", dashed=False, head=True, width=2.5):
        stroke = COLOURS[colour][0]
        dash = ' stroke-dasharray="6 4"' if dashed else ""
        mk = f' marker-end="url(#head-{colour})"' if head else ""
        self.items.append(f'<path d="{d}" fill="none" stroke="{stroke}" stroke-width="{width}"'
                          f'{dash}{mk}/>')

    def circle(self, x, y, r, colour="blue", label=None, size=15):
        stroke, fill = COLOURS[colour]
        self.items.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{fill}" stroke="{stroke}" '
                          f'stroke-width="2"/>')
        if label:
            self.text(x, y + size * 0.35, label, size=size)

    def raw(self, s):
        self.items.append(s)

    def save(self):
        OUT.mkdir(parents=True, exist_ok=True)
        markers = "".join(
            f'<marker id="head-{k}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" '
            f'markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" '
            f'fill="{v[0]}"/></marker>' for k, v in COLOURS.items())
        svg = (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.w} {self.h}" '
            f'width="{self.w}" height="{self.h}" role="img" aria-labelledby="t-{self.name} d-{self.name}" '
            f'font-family="{FONT}">\n'
            f'<title id="t-{self.name}">{escape(self.title)}</title>\n'
            f'<desc id="d-{self.name}">{escape(self.desc)}</desc>\n'
            f'<defs>{markers}</defs>\n'
            f'<rect width="{self.w}" height="{self.h}" fill="#ffffff"/>\n'
            + "\n".join(self.items) + "\n</svg>\n")
        (OUT / f"{self.name}.svg").write_text(svg)
        return OUT / f"{self.name}.svg"
