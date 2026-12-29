#!/usr/bin/env python3
"""Generate publication-grade vector PDF diagrams for the CAF-Sign B3 seminar deck.

Style: Top-tier CVPR / ICCV / ICLR conference figures (inspired by SeRV, MoRAE, DiT, ControlNet).
- Real transparent 3D SMPL-X renders from CAF-Sign (full upper-body sequences + zoomed hands).
- Minimalist block labels (no tensor shapes, no implementation notes inside boxes).
- Trapezoid encoders/decoders, stacked Transformer cards, color-coded Dyadic token grids.
- Crisp vector Flame (trainable) and Snowflake (frozen) badges.
- Rendered via SVG -> WeasyPrint -> crisp infinite-resolution vector PDF.
"""

from __future__ import annotations

import base64
import math
from pathlib import Path

import fitz  # PyMuPDF for preview rendering
import weasyprint

BASE_DIR = Path("/home/haipd/SLP/report/SignRAE/B3")
ASSET_DIR = BASE_DIR / "figs" / "assets"
OUT_DIR = BASE_DIR / "figs"
PREVIEW_DIR = Path("/tmp/b3_fig_previews")

OUT_DIR.mkdir(parents=True, exist_ok=True)
PREVIEW_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Color Palette (harmonized with YIRLoDT Orange + crisp 3-tier Dyadic contrast)
# ---------------------------------------------------------------------------
C_INK = "#1E293B"
C_MUTED = "#64748B"
C_ARROW = "#475569"

C_ORANGE = "#D95F02"        # Anchor (deep orange-vermilion)
C_ORANGE_DEEP = "#B44A00"
C_ORANGE_BG = "#FFF5EE"
C_ORANGE_MID = "#FDBA74"

C_GOLD = "#EAB308"          # Midpoint (distinct warm gold-yellow!)
C_GOLD_DARK = "#A16207"
C_GOLD_BG = "#FEFCE8"

C_BLUE = "#2563EB"
C_BLUE_DARK = "#1E40AF"
C_BLUE_BG = "#EFF6FF"
C_ICE = "#0284C7"

C_TEAL = "#0D9488"          # Fine / CL-PCF (deep teal)
C_TEAL_DARK = "#0F766E"
C_TEAL_BG = "#F0FDFA"

C_AMBER = "#D97706"         # Auxiliary warm accent (Duration, R-Hand)
C_AMBER_DARK = "#B45309"
C_AMBER_BG = "#FFFBEB"

C_SLATE = "#475569"
C_SLATE_BORDER = "#94A3B8"

C_RED = "#DC2626"

FONT = "DejaVu Sans, sans-serif"


def load_img_b64(name: str) -> str:
    data = (ASSET_DIR / name).read_bytes()
    return "data:image/png;base64," + base64.b64encode(data).decode("ascii")


IMG_POSES = [load_img_b64(f"pose_t{i}.png") for i in range(4)]
IMG_HERO = load_img_b64("pose_hero_hi.png")
IMG_RHAND = load_img_b64("rhand_hero.png")
IMG_LHAND = load_img_b64("lhand_hero.png")


# ---------------------------------------------------------------------------
# Shared SVG Primitives (paper-grade components & math labels)
# ---------------------------------------------------------------------------
def svg_defs() -> str:
    return f"""
  <defs>
    <marker id="arr" viewBox="0 0 10 10" refX="8.2" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 1 1.6 L 8.8 5 L 1 8.4 z" fill="{C_ARROW}"/>
    </marker>
    <marker id="arr-orange" viewBox="0 0 10 10" refX="8.2" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 1 1.6 L 8.8 5 L 1 8.4 z" fill="{C_ORANGE}"/>
    </marker>
    <marker id="arr-teal" viewBox="0 0 10 10" refX="8.2" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 1 1.6 L 8.8 5 L 1 8.4 z" fill="{C_TEAL_DARK}"/>
    </marker>
    <marker id="arr-red" viewBox="0 0 10 10" refX="8.2" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M 1 1.6 L 8.8 5 L 1 8.4 z" fill="{C_RED}"/>
    </marker>
    <marker id="arr-muted" viewBox="0 0 10 10" refX="8.2" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse">
      <path d="M 1 1.8 L 8.5 5 L 1 8.2 z" fill="{C_MUTED}"/>
    </marker>
    <linearGradient id="grad-orange" x1="0%" y1="0%" x2="0%" y2="100%">
      <stop offset="0%" stop-color="#FFF9F4"/>
      <stop offset="100%" stop-color="#FFEAD8"/>
    </linearGradient>
    <linearGradient id="grad-blue" x1="0%" y1="0%" x2="0%" y2="100%">
      <stop offset="0%" stop-color="#F7FBFF"/>
      <stop offset="100%" stop-color="#E0EEFF"/>
    </linearGradient>
    <linearGradient id="grad-ice" x1="0%" y1="0%" x2="0%" y2="100%">
      <stop offset="0%" stop-color="#F5FBFF"/>
      <stop offset="100%" stop-color="#DEF2FE"/>
    </linearGradient>
    <linearGradient id="grad-teal" x1="0%" y1="0%" x2="0%" y2="100%">
      <stop offset="0%" stop-color="#F3FEFC"/>
      <stop offset="100%" stop-color="#D5F6F0"/>
    </linearGradient>
    <linearGradient id="grad-amber" x1="0%" y1="0%" x2="0%" y2="100%">
      <stop offset="0%" stop-color="#FFFDF5"/>
      <stop offset="100%" stop-color="#FDECC8"/>
    </linearGradient>
    <linearGradient id="grad-slate" x1="0%" y1="0%" x2="0%" y2="100%">
      <stop offset="0%" stop-color="#FFFFFF"/>
      <stop offset="100%" stop-color="#EEF2F7"/>
    </linearGradient>
    <linearGradient id="grad-red" x1="0%" y1="0%" x2="0%" y2="100%">
      <stop offset="0%" stop-color="#FFF5F5"/>
      <stop offset="100%" stop-color="#FEE2E2"/>
    </linearGradient>
  </defs>
"""


def math_x1_hat(cx: float, y: float, prefix: str = "", color: str = C_ORANGE_DEEP, size: float = 10.2) -> str:
    """Crisp vector hat over x_1 (avoids broken Unicode combining circumflex in PDF)."""
    x_pos = cx + (len(prefix) * size * 0.27 if prefix else 0.0)
    out = []
    if prefix:
        out.append(
            f'<text x="{x_pos - 7:.1f}" y="{y:.1f}" text-anchor="end" font-family="{FONT}" font-size="{size}" font-weight="700" fill="{color}">{prefix}</text>'
        )
    out.append(
        f'<text x="{x_pos:.1f}" y="{y:.1f}" text-anchor="middle" font-family="{FONT}" font-size="{size}" font-style="italic" font-weight="700" fill="{color}">x</text>'
    )
    # Crisp vector circumflex hat right above x
    hy = y - size * 0.78
    out.append(
        f'<path d="M {x_pos-3.2:.1f} {hy+2.1:.1f} L {x_pos:.1f} {hy-0.8:.1f} L {x_pos+3.2:.1f} {hy+2.1:.1f}" fill="none" stroke="{color}" stroke-width="1.25" stroke-linecap="round" stroke-linejoin="round"/>'
    )
    out.append(
        f'<text x="{x_pos+5.8:.1f}" y="{y+2.5:.1f}" text-anchor="middle" font-family="{FONT}" font-size="{size*0.72:.1f}" font-weight="700" fill="{color}">1</text>'
    )
    return "\n".join(out)


def math_y_sup(cx: float, y: float, sup: str, prefix: str = "", color: str = C_SLATE, size: float = 10.0) -> str:
    """Crisp italic y^(sup) with optional prefix."""
    y_pos = cx + (len(prefix) * size * 0.25 if prefix else 0.0)
    out = []
    if prefix:
        out.append(
            f'<text x="{y_pos - 6.5:.1f}" y="{y:.1f}" text-anchor="end" font-family="{FONT}" font-size="{size}" font-weight="700" fill="{color}">{prefix}</text>'
        )
    out.append(
        f'<text x="{y_pos:.1f}" y="{y:.1f}" text-anchor="middle" font-family="{FONT}" font-size="{size}" font-style="italic" font-weight="700" fill="{color}">y</text>'
    )
    out.append(
        f'<text x="{y_pos+4.0:.1f}" y="{y-3.8:.1f}" text-anchor="start" font-family="{FONT}" font-size="{size*0.72:.1f}" font-weight="700" fill="{color}">{sup}</text>'
    )
    return "\n".join(out)


def math_z_sub(cx: float, y: float, sub: str, color: str = C_SLATE, size: float = 9.5) -> str:
    """Crisp italic z_{sub} without raw underscores."""
    return (
        f'<text x="{cx:.1f}" y="{y:.1f}" text-anchor="middle" font-family="{FONT}" font-size="{size}" font-weight="700" fill="{color}">'
        f'<tspan font-style="italic">z</tspan><tspan dy="2.5" font-size="{size*0.76:.1f}">{sub}</tspan>'
        f'</text>'
    )


def flame_badge(cx: float, cy: float, r: float = 10.5) -> str:
    """Crisp paper-standard Trainable flame icon inside a soft circular badge."""
    s = r / 10.5
    return f"""
  <g transform="translate({cx:.1f},{cy:.1f})">
    <circle cx="0" cy="0" r="{r:.1f}" fill="#FFF7ED" stroke="#EA580C" stroke-width="1.25"/>
    <g transform="scale({s:.3f}) translate(-12,-12.5)">
      <path d="M12.3 3.2 C12.6 6.4 16.5 8.1 16.5 13.0 C16.5 16.3 14.3 18.9 11.7 19.3 C12.9 18.0 13.0 16.0 11.7 14.6 C11.4 16.4 10.0 17.0 9.6 18.9 C7.9 17.8 7.2 15.6 7.5 13.1 C7.8 10.7 9.4 9.2 9.9 7.2 C10.6 8.3 10.7 9.5 10.5 10.4 C11.5 8.8 11.7 5.7 12.3 3.2 Z" fill="#F97316"/>
      <path d="M12.1 9.6 C12.6 11.6 14.4 12.7 14.3 15.0 C14.2 17.1 12.9 18.4 11.5 18.8 C10.3 18.1 9.6 16.7 9.8 15.1 C10.0 13.7 11.2 12.9 11.6 11.3 C11.9 10.7 12.0 10.1 12.1 9.6 Z" fill="#FACC15"/>
    </g>
  </g>
"""


def snow_badge(cx: float, cy: float, r: float = 10.5) -> str:
    """Crisp paper-standard Frozen blue snowflake icon inside a soft circular badge."""
    arms = []
    arm_len = r * 0.66
    for deg in range(0, 360, 60):
        rad = math.radians(deg)
        x2 = arm_len * math.cos(rad)
        y2 = arm_len * math.sin(rad)
        arms.append(f'<line x1="0" y1="0" x2="{x2:.2f}" y2="{y2:.2f}" stroke="#0284C7" stroke-width="1.45" stroke-linecap="round"/>')
        bx = arm_len * 0.62 * math.cos(rad)
        by = arm_len * 0.62 * math.sin(rad)
        for sgn in (-1, 1):
            brad = rad + sgn * math.radians(42)
            vx = bx + arm_len * 0.30 * math.cos(brad)
            vy = by + arm_len * 0.30 * math.sin(brad)
            arms.append(f'<line x1="{bx:.2f}" y1="{by:.2f}" x2="{vx:.2f}" y2="{vy:.2f}" stroke="#0284C7" stroke-width="1.1" stroke-linecap="round"/>')
    return f"""
  <g transform="translate({cx:.1f},{cy:.1f})">
    <circle cx="0" cy="0" r="{r:.1f}" fill="#F0F9FF" stroke="#0284C7" stroke-width="1.25"/>
    {''.join(arms)}
    <circle cx="0" cy="0" r="1.4" fill="#0369A1"/>
  </g>
"""


def legend_bar(x: float, y: float, items: list[tuple[str, str]]) -> str:
    out = [f'<g transform="translate({x:.1f},{y:.1f})">']
    cx = 0.0
    for kind, label in items:
        if kind == "flame":
            out.append(flame_badge(cx + 8, 0, r=7.8))
            cx += 20
        elif kind == "snow":
            out.append(snow_badge(cx + 8, 0, r=7.8))
            cx += 20
        elif kind.startswith("dot:"):
            col = kind.split(":", 1)[1]
            out.append(f'<rect x="{cx:.1f}" y="-5.2" width="10.4" height="10.4" rx="2.5" fill="{col}"/>')
            cx += 15
        elif kind.startswith("dash:"):
            col = kind.split(":", 1)[1]
            out.append(f'<line x1="{cx:.1f}" y1="0" x2="{cx+16:.1f}" y2="0" stroke="{col}" stroke-width="2" stroke-dasharray="4 2.5"/>')
            cx += 21
        out.append(f'<text x="{cx:.1f}" y="3.8" font-family="{FONT}" font-size="10.2" font-weight="600" fill="{C_SLATE}">{label}</text>')
        cx += len(label) * 6.0 + 18
    out.append("</g>")
    return "\n".join(out)


def text_lines(cx: float, cy: float, lines: list[str], size: float = 12, color: str = C_INK, bold: bool = True, line_h: float = 15) -> str:
    n = len(lines)
    start_y = cy - (n - 1) * line_h / 2.0 + size * 0.35
    weight = "700" if bold else "500"
    parts = []
    for i, ln in enumerate(lines):
        parts.append(
            f'<text x="{cx:.1f}" y="{start_y + i * line_h:.1f}" text-anchor="middle" '
            f'font-family="{FONT}" font-size="{size}" font-weight="{weight}" fill="{color}">{ln}</text>'
        )
    return "\n".join(parts)


def rbox(
    x: float, y: float, w: float, h: float, lines: list[str],
    fill: str, stroke: str, rx: float = 9, stroke_w: float = 1.6,
    dashed: bool = False, double: bool = False,
    badge: str | None = None, text_size: float = 12, text_color: str = C_INK,
    sub_badge: str | None = None,
) -> str:
    dash_attr = ' stroke-dasharray="5 3.5"' if dashed else ""
    parts = [
        f'<rect x="{x+2:.1f}" y="{y+2.5:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" fill="rgba(15,23,42,0.06)"/>',
        f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="{stroke_w}"{dash_attr}/>',
    ]
    if double:
        parts.append(
            f'<rect x="{x+3.5:.1f}" y="{y+3.5:.1f}" width="{w-7:.1f}" height="{h-7:.1f}" rx="{max(rx-2,2)}" fill="none" stroke="{stroke}" stroke-width="0.9" opacity="0.65"/>'
        )
    text_cy = y + h / 2 - (6.5 if sub_badge else 0.0)
    parts.append(text_lines(x + w / 2, text_cy, lines, size=text_size, color=text_color, line_h=text_size + 3.2))
    if sub_badge:
        bw = len(sub_badge) * 5.8 + 14
        parts.append(
            f'<rect x="{x + w - bw - 6:.1f}" y="{y + h - 18:.1f}" width="{bw:.1f}" height="14" rx="7" fill="{stroke}" opacity="0.14"/>'
            f'<text x="{x + w - bw/2 - 6:.1f}" y="{y + h - 7.8:.1f}" text-anchor="middle" font-family="{FONT}" font-size="8.8" font-weight="700" fill="{stroke}">{sub_badge}</text>'
        )
    if badge == "flame":
        parts.append(flame_badge(x + w - 4, y + 4))
    elif badge == "snow":
        parts.append(snow_badge(x + w - 4, y + 4))
    return "\n".join(parts)


def stacked_transformer(
    x: float, y: float, w: float, h: float, lines: list[str],
    fill: str, stroke: str, layers_tag: str = "×28",
    badge: str | None = "flame", dashed: bool = False, text_size: float = 12.5,
) -> str:
    dash_attr = ' stroke-dasharray="5 3.5"' if dashed else ""
    parts = [
        f'<rect x="{x+9:.1f}" y="{y-7:.1f}" width="{w:.1f}" height="{h:.1f}" rx="10" fill="{fill}" stroke="{stroke}" stroke-width="1.1" opacity="0.45"{dash_attr}/>',
        f'<rect x="{x+4.5:.1f}" y="{y-3.5:.1f}" width="{w:.1f}" height="{h:.1f}" rx="10" fill="{fill}" stroke="{stroke}" stroke-width="1.25" opacity="0.72"{dash_attr}/>',
        f'<rect x="{x+1.5:.1f}" y="{y+2.5:.1f}" width="{w:.1f}" height="{h:.1f}" rx="10" fill="rgba(15,23,42,0.06)"/>',
        f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="10" fill="{fill}" stroke="{stroke}" stroke-width="1.8"{dash_attr}/>',
        text_lines(x + w / 2, y + h / 2 - 4, lines, size=text_size, color=C_INK, line_h=text_size + 4),
    ]
    if layers_tag:
        pw = len(layers_tag) * 6.5 + 14
        parts.append(
            f'<rect x="{x + w - pw - 8:.1f}" y="{y + h - 20:.1f}" width="{pw:.1f}" height="15" rx="7.5" fill="{stroke}" opacity="0.16"/>'
            f'<text x="{x + w - pw/2 - 8:.1f}" y="{y + h - 9.2:.1f}" text-anchor="middle" font-family="{FONT}" font-size="9.2" font-weight="700" fill="{stroke}">{layers_tag}</text>'
        )
    if badge == "flame":
        parts.append(flame_badge(x + w - 2, y + 2))
    elif badge == "snow":
        parts.append(snow_badge(x + w - 2, y + 2))
    return "\n".join(parts)


def trapezoid(
    x: float, cy: float, w: float, h_left: float, h_right: float,
    lines: list[str], fill: str, stroke: str,
    badge: str | None = None, dashed: bool = False, text_size: float = 11.5,
) -> str:
    x0, x1 = x, x + w
    yl0, yl1 = cy - h_left / 2, cy + h_left / 2
    yr0, yr1 = cy - h_right / 2, cy + h_right / 2
    pts = f"{x0:.1f},{yl0:.1f} {x1:.1f},{yr0:.1f} {x1:.1f},{yr1:.1f} {x0:.1f},{yl1:.1f}"
    pts_sh = f"{x0+2:.1f},{yl0+2.5:.1f} {x1+2:.1f},{yr0+2.5:.1f} {x1+2:.1f},{yr1+2.5:.1f} {x0+2:.1f},{yl1+2.5:.1f}"
    dash_attr = ' stroke-dasharray="5 3.5"' if dashed else ""
    parts = [
        f'<polygon points="{pts_sh}" fill="rgba(15,23,42,0.06)"/>',
        f'<polygon points="{pts}" fill="{fill}" stroke="{stroke}" stroke-width="1.65" stroke-linejoin="round"{dash_attr}/>',
        text_lines(x + w / 2, cy, lines, size=text_size, color=C_INK, line_h=text_size + 3),
    ]
    bx = x1 - 4 if h_right >= h_left else x0 + w * 0.72
    by = yr0 + 3 if h_right >= h_left else (yl0 + (yr0 - yl0) * 0.72)
    if badge == "flame":
        parts.append(flame_badge(bx, by, r=9.8))
    elif badge == "snow":
        parts.append(snow_badge(bx, by, r=9.8))
    return "\n".join(parts)


def op_circle(cx: float, cy: float, symbol: str = "+", r: float = 11.5, stroke: str = C_TEAL_DARK, fill: str = "#FFFFFF") -> str:
    return (
        f'<circle cx="{cx+1:.1f}" cy="{cy+1.5:.1f}" r="{r:.1f}" fill="rgba(15,23,42,0.08)"/>'
        f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" fill="{fill}" stroke="{stroke}" stroke-width="1.65"/>'
        f'<text x="{cx:.1f}" y="{cy + 4.8:.1f}" text-anchor="middle" font-family="{FONT}" font-size="15" font-weight="700" fill="{stroke}">{symbol}</text>'
    )


def pose_filmstrip(
    x: float, y: float, w: float, h: float,
    indices: list[int] = (0, 1, 2, 3), label: str | None = None,
    border_col: str = "#CBD5E1", show_time_axis: bool = True,
) -> str:
    n = len(indices)
    pad_x = 6
    inner_h = h - (18 if show_time_axis else 6)
    cell_w = (w - 2 * pad_x) / n
    parts = [
        f'<rect x="{x+2:.1f}" y="{y+2.5:.1f}" width="{w:.1f}" height="{h:.1f}" rx="10" fill="rgba(15,23,42,0.05)"/>',
        f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="10" fill="#FFFFFF" stroke="{border_col}" stroke-width="1.35"/>',
    ]
    for i, idx in enumerate(indices):
        ix = x + pad_x + i * cell_w + 1
        iw = cell_w - 2
        iy = y + 4
        ih = inner_h - 4
        parts.append(
            f'<image href="{IMG_POSES[idx]}" x="{ix:.1f}" y="{iy:.1f}" width="{iw:.1f}" height="{ih:.1f}" preserveAspectRatio="xMidYMid meet"/>'
        )
    if show_time_axis:
        ay = y + h - 8.5
        parts.append(
            f'<line x1="{x+14:.1f}" y1="{ay:.1f}" x2="{x+w-24:.1f}" y2="{ay:.1f}" stroke="{C_MUTED}" stroke-width="1.15" marker-end="url(#arr-muted)"/>'
            f'<text x="{x+w-14:.1f}" y="{ay+3.2:.1f}" text-anchor="middle" font-family="{FONT}" font-size="9.5" font-style="italic" font-weight="700" fill="{C_MUTED}">t</text>'
        )
    if label:
        parts.append(
            f'<text x="{x + w/2:.1f}" y="{y - 6:.1f}" text-anchor="middle" font-family="{FONT}" font-size="10.8" font-weight="700" fill="{C_INK}">{label}</text>'
        )
    return "\n".join(parts)


def gp_wave_box(x: float, y: float, w: float, h: float, title: str = "Smooth GP Prior") -> str:
    parts = [
        f'<rect x="{x+2:.1f}" y="{y+2.5:.1f}" width="{w:.1f}" height="{h:.1f}" rx="9" fill="rgba(15,23,42,0.05)"/>',
        f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="9" fill="url(#grad-slate)" stroke="{C_SLATE_BORDER}" stroke-width="1.5"/>',
        f'<text x="{x+w/2:.1f}" y="{y+17:.1f}" text-anchor="middle" font-family="{FONT}" font-size="10.8" font-weight="700" fill="{C_INK}">{title}</text>',
    ]
    wy = y + h * 0.68
    wx0, wx1 = x + 12, x + w - 12
    span = wx1 - wx0
    curves = [
        (0.0, 1.8, 7.5, C_ORANGE, 1.5, 0.85),
        (1.2, 2.3, 6.0, C_TEAL, 1.35, 0.75),
        (2.5, 1.5, 5.5, C_BLUE, 1.25, 0.55),
    ]
    for phase, freq, amp, col, sw, op in curves:
        pts = []
        for k in range(25):
            u = k / 24.0
            px = wx0 + u * span
            py = wy + amp * math.sin(u * math.pi * freq + phase) * math.cos(u * 1.1)
            pts.append(f"{px:.1f},{py:.1f}")
        parts.append(
            f'<polyline points="{" ".join(pts)}" fill="none" stroke="{col}" stroke-width="{sw}" opacity="{op}" stroke-linecap="round"/>'
        )
    return "\n".join(parts)


def dyadic_token_strip(
    x: float, y: float, n_text: int = 4, n_mot: int = 9,
    tok_w: float = 20, tok_h: float = 24, gap: float = 4.5,
    show_noise_bars: bool = False,
) -> tuple[str, float, float, float]:
    """Paper-grade visual token sequence: [Text | SEP | Dyadic Motion A-F-M-F-A...].
    Returns (svg_str, right_edge_x, text_mid_x, mot_mid_x).
    """
    parts = []
    cx = x
    for _ in range(n_text):
        parts.append(
            f'<rect x="{cx:.1f}" y="{y:.1f}" width="{tok_w:.1f}" height="{tok_h:.1f}" rx="4.5" fill="#DBEAFE" stroke="{C_BLUE}" stroke-width="1.3"/>'
        )
        cx += tok_w + gap
    text_mid = x + (n_text * (tok_w + gap) - gap) / 2
    parts.append(f'<text x="{text_mid:.1f}" y="{y - 5.5:.1f}" text-anchor="middle" font-family="{FONT}" font-size="9.5" font-weight="700" fill="{C_BLUE_DARK}">Text Tokens</text>')

    cx += 4
    sep_w = tok_w * 0.9
    parts.append(
        f'<rect x="{cx:.1f}" y="{y:.1f}" width="{sep_w:.1f}" height="{tok_h:.1f}" rx="4.5" fill="#F1F5F9" stroke="{C_SLATE}" stroke-width="1.3"/>'
        f'<text x="{cx + sep_w/2:.1f}" y="{y + tok_h/2 + 3.2:.1f}" text-anchor="middle" font-family="{FONT}" font-size="8.2" font-weight="700" fill="{C_SLATE}">S</text>'
    )
    cx += sep_w + gap + 4

    mot_x0 = cx
    for m in range(n_mot):
        if m % 4 == 0:
            fill, stroke, tcol, tag, frac = "#FED7AA", C_ORANGE, C_ORANGE_DEEP, "A", 0.78
        elif m % 4 == 2:
            fill, stroke, tcol, tag, frac = "#FEF08A", C_GOLD, C_GOLD_DARK, "M", 0.52
        else:
            fill, stroke, tcol, tag, frac = "#CCFBF1", C_TEAL, C_TEAL_DARK, "F", 0.34
        parts.append(
            f'<rect x="{cx:.1f}" y="{y:.1f}" width="{tok_w:.1f}" height="{tok_h:.1f}" rx="4.5" fill="{fill}" stroke="{stroke}" stroke-width="1.35"/>'
            f'<text x="{cx + tok_w/2:.1f}" y="{y + tok_h/2 + 3.4:.1f}" text-anchor="middle" font-family="{FONT}" font-size="9.2" font-weight="700" fill="{tcol}">{tag}</text>'
        )
        if show_noise_bars:
            bh = 10.0 * frac
            parts.append(
                f'<rect x="{cx + 4:.1f}" y="{y - 14 + (10 - bh):.1f}" width="{tok_w - 8:.1f}" height="{bh:.1f}" rx="1.5" fill="{stroke}" opacity="0.88"/>'
            )
        cx += tok_w + gap
    right_edge = cx - gap
    mot_mid = (mot_x0 + right_edge) / 2
    mot_label_y = y - (18 if show_noise_bars else 5.5)
    parts.append(f'<text x="{mot_mid:.1f}" y="{mot_label_y:.1f}" text-anchor="middle" font-family="{FONT}" font-size="9.5" font-weight="700" fill="{C_ORANGE_DEEP}">Dyadic Motion Tokens</text>')

    return "\n".join(parts), right_edge, text_mid, mot_mid


def annotated_3d_proprio_card(x: float, y: float, w: float, h: float, title: str = "3D Proprioceptive State") -> str:
    parts = [
        f'<rect x="{x+2:.1f}" y="{y+2.5:.1f}" width="{w:.1f}" height="{h:.1f}" rx="10" fill="rgba(15,23,42,0.06)"/>',
        f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="10" fill="#FFFFFF" stroke="{C_TEAL}" stroke-width="1.6"/>',
    ]
    im_x, im_y, im_w, im_h = x + 6, y + 20, w - 12, h - 25
    parts.append(
        f'<text x="{x + w/2:.1f}" y="{y + 14.5:.1f}" text-anchor="middle" font-family="{FONT}" font-size="10.2" font-weight="700" fill="{C_TEAL_DARK}">{title}</text>'
    )
    img_aspect = 299.0 / 524.0
    if im_w / im_h > img_aspect:
        fh = im_h
        fw = fh * img_aspect
    else:
        fw = im_w
        fh = fw / img_aspect
    fx = im_x + (im_w - fw) / 2
    fy = im_y + (im_h - fh) / 2
    parts.append(f'<image href="{IMG_HERO}" x="{fx:.1f}" y="{fy:.1f}" width="{fw:.1f}" height="{fh:.1f}"/>')

    def pt(ux: float, uy: float) -> tuple[float, float]:
        return fx + ux * fw, fy + uy * fh

    nose = pt(0.49, 0.165)
    neck = pt(0.49, 0.275)
    r_sh, r_el, r_wr = pt(0.22, 0.35), pt(0.185, 0.59), pt(0.26, 0.425)
    l_sh, l_el, l_wr = pt(0.76, 0.35), pt(0.825, 0.60), pt(0.66, 0.525)
    r_palm = pt(0.29, 0.365)
    l_palm = pt(0.625, 0.465)

    for a, b in [(r_wr, nose), (l_wr, nose), (r_wr, l_wr)]:
        parts.append(f'<line x1="{a[0]:.1f}" y1="{a[1]:.1f}" x2="{b[0]:.1f}" y2="{b[1]:.1f}" stroke="{C_RED}" stroke-width="1.15" stroke-dasharray="3 2" opacity="0.85"/>')

    for chain in [(r_sh, r_el, r_wr), (l_sh, l_el, l_wr)]:
        pstr = " ".join(f"{p[0]:.1f},{p[1]:.1f}" for p in chain)
        parts.append(f'<polyline points="{pstr}" fill="none" stroke="{C_ORANGE}" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round"/>')
        for p in chain:
            parts.append(f'<circle cx="{p[0]:.1f}" cy="{p[1]:.1f}" r="2.7" fill="{C_ORANGE}" stroke="#FFFFFF" stroke-width="0.9"/>')

    for p in (nose, neck):
        parts.append(f'<circle cx="{p[0]:.1f}" cy="{p[1]:.1f}" r="2.8" fill="{C_RED}" stroke="#FFFFFF" stroke-width="0.9"/>')

    for px, py in (r_palm, l_palm):
        parts.append(f'<line x1="{px:.1f}" y1="{py:.1f}" x2="{px+11:.1f}" y2="{py-2:.1f}" stroke="#EF4444" stroke-width="1.5" stroke-linecap="round"/>')
        parts.append(f'<line x1="{px:.1f}" y1="{py:.1f}" x2="{px-2:.1f}" y2="{py-11:.1f}" stroke="#16A34A" stroke-width="1.5" stroke-linecap="round"/>')
        parts.append(f'<line x1="{px:.1f}" y1="{py:.1f}" x2="{px-8:.1f}" y2="{py+6:.1f}" stroke="#2563EB" stroke-width="1.5" stroke-linecap="round"/>')

    tips = [
        pt(0.225, 0.31), pt(0.265, 0.275), pt(0.305, 0.265), pt(0.345, 0.278), pt(0.395, 0.335),
        pt(0.505, 0.48), pt(0.57, 0.40), pt(0.62, 0.39), pt(0.665, 0.405), pt(0.695, 0.44),
    ]
    for tx, ty in tips:
        parts.append(f'<circle cx="{tx:.1f}" cy="{ty:.1f}" r="2.0" fill="{C_TEAL}" stroke="#FFFFFF" stroke-width="0.7"/>')

    return "\n".join(parts)


def write_svg_pdf(svg_body: str, width: float, height: float, out_name: str) -> None:
    html = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8"/>
<style>
  @page {{ size: {width}pt {height}pt; margin: 0; }}
  html, body {{ margin: 0; padding: 0; width: {width}pt; height: {height}pt; overflow: hidden; background: transparent; }}
  svg {{ display: block; width: {width}pt; height: {height}pt; }}
</style>
</head>
<body>
<svg xmlns="http://www.w3.org/2000/svg" width="{width}pt" height="{height}pt" viewBox="0 0 {width} {height}">
{svg_defs()}
{svg_body}
</svg>
</body>
</html>"""
    pdf_path = OUT_DIR / out_name
    weasyprint.HTML(string=html).write_pdf(str(pdf_path))
    doc = fitz.open(str(pdf_path))
    pix = doc[0].get_pixmap(dpi=200)
    pix.save(str(PREVIEW_DIR / out_name.replace(".pdf", ".png")))
    print(f"Generated {pdf_path.name} ({width}x{height} pt -> preview {pix.width}x{pix.height} px)")


# ===========================================================================
# FIGURE 1: Slide 3 -- Task Overview (Text -> CAF-Sign -> Real 3D Sign Sequence + Hands)
# ===========================================================================
def build_fig_task() -> None:
    W, H = 820, 178
    body = []

    body.append(f'<rect x="12" y="20" width="212" height="136" rx="11" fill="rgba(15,23,42,0.05)"/>')
    body.append(f'<rect x="10" y="18" width="212" height="136" rx="11" fill="url(#grad-blue)" stroke="{C_BLUE}" stroke-width="1.6"/>')
    body.append(f'<text x="116" y="40" text-anchor="middle" font-family="{FONT}" font-size="11.5" font-weight="700" fill="{C_BLUE_DARK}">Multilingual Text Input</text>')
    samples = [
        ("DE", '"Morgen regnet es..."', 52),
        ("ZH", '"Jintian tianqi hen hao..."', 82),
        ("EN", '"Welcome to the tutorial..."', 112),
    ]
    for code, txt, sy in samples:
        body.append(f'<rect x="20" y="{sy}" width="26" height="20" rx="5" fill="{C_BLUE}" opacity="0.16"/>')
        body.append(f'<text x="33" y="{sy+13.5}" text-anchor="middle" font-family="{FONT}" font-size="9.0" font-weight="700" fill="{C_BLUE_DARK}">{code}</text>')
        body.append(f'<rect x="50" y="{sy}" width="160" height="20" rx="5" fill="#FFFFFF" stroke="#BFDBFE" stroke-width="1"/>')
        body.append(f'<text x="57" y="{sy+13.5}" font-family="{FONT}" font-size="8.9" font-style="italic" fill="{C_INK}">{txt}</text>')

    body.append(stacked_transformer(266, 34, 150, 108, ["CAF-Sign", "Generator"], "url(#grad-orange)", C_ORANGE, layers_tag="6-Step ODE", badge=None, text_size=13.5))
    body.append(f'<rect x="295" y="148" width="92" height="18" rx="9" fill="{C_ORANGE_BG}" stroke="{C_ORANGE}" stroke-width="1"/>')
    body.append(f'<text x="341" y="160.2" text-anchor="middle" font-family="{FONT}" font-size="9.2" font-weight="700" fill="{C_ORANGE_DEEP}">Gloss-Free</text>')

    body.append(pose_filmstrip(464, 18, 252, 136, indices=[0, 1, 2, 3], label="3D SMPL-X Sign Sequence", border_col=C_TEAL))
    body.append(f'<rect x="728" y="20" width="82" height="136" rx="10" fill="rgba(15,23,42,0.05)"/>')
    body.append(f'<rect x="726" y="18" width="82" height="136" rx="10" fill="#FFFFFF" stroke="{C_AMBER}" stroke-width="1.35"/>')
    body.append(f'<text x="767" y="12" text-anchor="middle" font-family="{FONT}" font-size="10.2" font-weight="700" fill="{C_AMBER_DARK}">Handshape</text>')
    body.append(f'<image href="{IMG_RHAND}" x="735" y="24" width="64" height="58" preserveAspectRatio="xMidYMid meet"/>')
    body.append(f'<line x1="736" y1="86" x2="798" y2="86" stroke="#E2E8F0" stroke-width="1"/>')
    body.append(f'<image href="{IMG_LHAND}" x="735" y="90" width="64" height="58" preserveAspectRatio="xMidYMid meet"/>')

    body.append(f'<line x1="222" y1="86" x2="262" y2="86" stroke="{C_ARROW}" stroke-width="2.1" marker-end="url(#arr)"/>')
    body.append(f'<line x1="421" y1="86" x2="460" y2="86" stroke="{C_ORANGE}" stroke-width="2.1" marker-end="url(#arr-orange)"/>')

    write_svg_pdf("\n".join(body), W, H, "fig_task.pdf")


# ===========================================================================
# FIGURE 2: Slide 6 -- Master Overview of CAF-Sign (CVPR Figure 1 style!)
# ===========================================================================
def build_fig_overview() -> None:
    W, H = 920, 345
    body = []

    body.append(f'<rect x="196" y="12" width="448" height="296" rx="14" fill="#FFFBF7" stroke="{C_ORANGE_MID}" stroke-width="1.3" stroke-dasharray="6 4"/>')
    body.append(f'<text x="210" y="30" font-family="{FONT}" font-size="10.2" font-weight="700" fill="{C_ORANGE_DEEP}">MODULE 2 &amp; 3: DYADIC ANCHOR-FLOW LLM + CL-PCF</text>')

    body.append(f'<rect x="658" y="12" width="252" height="296" rx="14" fill="#F8FBFF" stroke="#93C5FD" stroke-width="1.3" stroke-dasharray="6 4"/>')
    body.append(f'<text x="672" y="30" font-family="{FONT}" font-size="10.2" font-weight="700" fill="{C_BLUE_DARK}">MODULE 1: 6D-SO(3) DECODER</text>')

    body.append(rbox(14, 46, 146, 54, ["Text", "Prompt"], "url(#grad-blue)", C_BLUE, text_size=11.5))
    body.append(rbox(14, 134, 146, 54, ["Duration Field"], "url(#grad-amber)", C_AMBER, badge="flame", text_size=11.5))
    body.append(gp_wave_box(14, 224, 146, 66, title="Smooth GP Prior"))

    tok_svg, tok_r, _, _ = dyadic_token_strip(220, 62, n_text=3, n_mot=7, tok_w=17, tok_h=21, gap=3.5, show_noise_bars=False)
    body.append(tok_svg)

    body.append(stacked_transformer(220, 114, 214, 74, ["Bidirectional Qwen3", "Backbone"], "url(#grad-orange)", C_ORANGE, layers_tag="×28", badge="flame", text_size=12))
    body.append(rbox(488, 120, 138, 62, ["Dyadic Soft", "Re-Anchor"], "url(#grad-amber)", C_AMBER, text_size=11.4, sub_badge="6 steps"))

    body.append(rbox(360, 232, 160, 52, ["CL-PCF Adapter"], "url(#grad-teal)", C_TEAL, badge="flame", text_size=11.5))
    body.append(op_circle(292, 258, symbol="+", r=11.5, stroke=C_TEAL_DARK))

    body.append(trapezoid(678, 151, 94, 48, 84, ["ArmChain", "Decoder"], "url(#grad-ice)", C_ICE, badge="snow", dashed=True, text_size=10.8))
    body.append(rbox(800, 124, 96, 54, ["SMPL-X", "FK"], "url(#grad-blue)", C_BLUE_DARK, double=True, badge="snow", text_size=11))
    body.append(pose_filmstrip(674, 206, 224, 92, indices=[0, 1, 2], label=None, border_col=C_TEAL, show_time_axis=True))

    # Arrows
    body.append(f'<line x1="87" y1="100" x2="87" y2="130" stroke="{C_ARROW}" stroke-width="1.7" marker-end="url(#arr)"/>')
    body.append(f'<line x1="87" y1="188" x2="87" y2="220" stroke="{C_ARROW}" stroke-width="1.7" marker-end="url(#arr)"/>')
    body.append(f'<line x1="160" y1="72" x2="216" y2="72" stroke="{C_ARROW}" stroke-width="1.7" marker-end="url(#arr)"/>')
    body.append(f'<line x1="160" y1="258" x2="276" y2="258" stroke="{C_ARROW}" stroke-width="1.7" marker-end="url(#arr)"/>')
    body.append(f'<line x1="292" y1="246" x2="292" y2="193" stroke="{C_ARROW}" stroke-width="1.7" marker-end="url(#arr)"/>')
    body.append(f'<line x1="327" y1="83" x2="327" y2="105" stroke="{C_ARROW}" stroke-width="1.7" marker-end="url(#arr)"/>')
    body.append(f'<line x1="439" y1="151" x2="484" y2="151" stroke="{C_ORANGE}" stroke-width="1.9" marker-end="url(#arr-orange)"/>')
    body.append(f'<line x1="626" y1="151" x2="674" y2="151" stroke="{C_ORANGE}" stroke-width="1.9" marker-end="url(#arr-orange)"/>')
    body.append(f'<line x1="772" y1="151" x2="796" y2="151" stroke="{C_ARROW}" stroke-width="1.8" marker-end="url(#arr)"/>')
    body.append(f'<line x1="848" y1="178" x2="848" y2="202" stroke="{C_ARROW}" stroke-width="1.8" marker-end="url(#arr)"/>')

    # Clean Euler loop cleanly meeting right edge of Motion Tokens
    body.append(
        f'<path d="M 557 120 L 557 72 L {tok_r + 6:.1f} 72" fill="none" stroke="{C_ORANGE}" stroke-width="1.75" stroke-linejoin="round" marker-end="url(#arr-orange)"/>'
        f'<text x="557" y="64" text-anchor="middle" font-family="{FONT}" font-size="9.5" font-weight="700" fill="{C_ORANGE_DEEP}">ODE Loop</text>'
    )

    body.append(
        f'<line x1="674" y1="258" x2="525" y2="258" stroke="{C_TEAL_DARK}" stroke-width="1.8" stroke-dasharray="5 3" marker-end="url(#arr-teal)"/>'
        f'<text x="598" y="250" text-anchor="middle" font-family="{FONT}" font-size="9.5" font-weight="700" fill="{C_TEAL_DARK}">3D Feedback</text>'
    )
    body.append(f'<line x1="360" y1="258" x2="308" y2="258" stroke="{C_TEAL_DARK}" stroke-width="1.8" stroke-dasharray="5 3" marker-end="url(#arr-teal)"/>')

    body.append(legend_bar(24, 329, [
        ("flame", "Trainable"),
        ("snow", "Frozen"),
        ("dot:" + C_ORANGE, "Anchor"),
        ("dot:" + C_GOLD, "Midpoint"),
        ("dot:" + C_TEAL, "Fine"),
        ("dash:" + C_TEAL_DARK, "Closed-Loop 3D Feedback"),
    ]))

    write_svg_pdf("\n".join(body), W, H, "fig_overview.pdf")


# ===========================================================================
# FIGURE 3: Slide 8 -- ArmChain-KinemaCodec (4-Stream Trapezoid + Real 3D Body & Hands)
# ===========================================================================
def build_fig_codec() -> None:
    W, H = 940, 322
    body = []

    # Left: Real 3D Input Pose + anatomically matched R-Hand (left) and L-Hand (right)
    body.append(f'<rect x="10" y="16" width="124" height="270" rx="11" fill="#FFFFFF" stroke="{C_SLATE_BORDER}" stroke-width="1.3"/>')
    body.append(f'<text x="72" y="10" text-anchor="middle" font-family="{FONT}" font-size="10.5" font-weight="700" fill="{C_INK}">3D Sign Pose</text>')
    body.append(f'<image href="{IMG_HERO}" x="24" y="22" width="96" height="148" preserveAspectRatio="xMidYMid meet"/>')
    body.append(f'<line x1="20" y1="176" x2="124" y2="176" stroke="#E2E8F0" stroke-width="1"/>')

    # R-Hand on left (directly under signer's raised right hand on image left!)
    body.append(f'<rect x="17" y="183" width="52" height="94" rx="7" fill="{C_AMBER_BG}" stroke="{C_AMBER}" stroke-width="1.1"/>')
    body.append(f'<image href="{IMG_RHAND}" x="20" y="190" width="46" height="66" preserveAspectRatio="xMidYMid meet"/>')
    body.append(f'<text x="43" y="271" text-anchor="middle" font-family="{FONT}" font-size="8.5" font-weight="700" fill="{C_AMBER_DARK}">R-Hand</text>')

    # L-Hand on right (directly under signer's left hand on image right!)
    body.append(f'<rect x="75" y="183" width="52" height="94" rx="7" fill="{C_TEAL_BG}" stroke="{C_TEAL}" stroke-width="1.1"/>')
    body.append(f'<image href="{IMG_LHAND}" x="78" y="190" width="46" height="66" preserveAspectRatio="xMidYMid meet"/>')
    body.append(f'<text x="101" y="271" text-anchor="middle" font-family="{FONT}" font-size="8.5" font-weight="700" fill="{C_TEAL_DARK}">L-Hand</text>')

    ys = [48, 114, 180, 246]
    streams = [
        ("Body & Face", "Body Enc", "Body Dec", "url(#grad-slate)", C_SLATE, "#E2E8F0", "body"),
        ("Arm Chain", "Arm Enc", "Arm Dec", "url(#grad-orange)", C_ORANGE, "#FED7AA", "arm"),
        ("Left Hand", "L-Hand Enc", "L-Hand Dec", "url(#grad-teal)", C_TEAL, "#99F6E4", "lh"),
        ("Right Hand", "R-Hand Enc", "R-Hand Dec", "url(#grad-amber)", C_AMBER, "#FDE68A", "rh"),
    ]

    enc_x, enc_w = 176, 98
    for (_, elab, _, grad, col, _, _), cy in zip(streams, ys):
        body.append(trapezoid(enc_x, cy, enc_w, 50, 32, [elab], grad, col, badge="flame", text_size=10.8))
        body.append(f'<line x1="134" y1="{cy}" x2="{enc_x-4}" y2="{cy}" stroke="{col}" stroke-width="1.6" marker-end="url(#arr)"/>')

    body.append(rbox(306, 22, 86, 250, ["Cross-", "Chereme", "Attention"], "url(#grad-orange)", C_ORANGE, badge="flame", text_size=11.2, sub_badge="×2"))
    for (_, _, _, _, col, _, _), cy in zip(streams, ys):
        body.append(f'<line x1="{enc_x+enc_w}" y1="{cy}" x2="302" y2="{cy}" stroke="{col}" stroke-width="1.6" marker-end="url(#arr)"/>')

    lat_x, lat_w = 424, 62
    body.append(f'<text x="{lat_x+lat_w/2}" y="14" text-anchor="middle" font-family="{FONT}" font-size="10.2" font-weight="700" fill="{C_ORANGE_DEEP}">Latent <tspan font-style="italic">z</tspan></text>')
    for idx, (_, _, _, _, col, lat_bg, zsub) in enumerate(streams):
        ly = 30 + idx * 62
        body.append(f'<rect x="{lat_x}" y="{ly}" width="{lat_w}" height="52" rx="7" fill="{lat_bg}" stroke="{col}" stroke-width="1.4"/>')
        for k in range(4):
            body.append(f'<rect x="{lat_x+6+k*13}" y="{ly+10}" width="9.5" height="16" rx="2" fill="#FFFFFF" opacity="0.72" stroke="{col}" stroke-width="0.7"/>')
        body.append(math_z_sub(lat_x + lat_w / 2, ly + 42, zsub, color=col, size=9.4))
        body.append(f'<line x1="392" y1="{ly+26}" x2="{lat_x-4}" y2="{ly+26}" stroke="{col}" stroke-width="1.6" marker-end="url(#arr)"/>')

    body.append(stacked_transformer(520, 26, 86, 242, ["Temporal", "Decoder"], "url(#grad-blue)", C_BLUE, layers_tag="×4", badge="flame", text_size=11.2))
    for idx, (_, _, _, _, col, _, _) in enumerate(streams):
        ly = 30 + idx * 62 + 26
        body.append(f'<line x1="{lat_x+lat_w}" y1="{ly}" x2="516" y2="{ly}" stroke="{col}" stroke-width="1.6" marker-end="url(#arr)"/>')

    dec_x, dec_w = 644, 98
    for (_, _, dlab, grad, col, _, _), cy in zip(streams, ys):
        body.append(trapezoid(dec_x, cy, dec_w, 32, 50, [dlab], grad, col, badge="flame", text_size=10.8))
        body.append(f'<line x1="611" y1="{cy}" x2="{dec_x-4}" y2="{cy}" stroke="{col}" stroke-width="1.6" marker-end="url(#arr)"/>')

    # Anatomically exact hierarchical conditioning: Body -> Arm, and Arm -> {L-Hand, R-Hand} (parallel branch!)
    c_mid = dec_x + dec_w * 0.42
    c_br = dec_x - 14  # clean vertical bus just left of L-Hand / R-Hand decoders!
    body.append(f'<line x1="{c_mid:.1f}" y1="69" x2="{c_mid:.1f}" y2="91" stroke="{C_TEAL_DARK}" stroke-width="1.5" stroke-dasharray="3 2" marker-end="url(#arr-teal)"/>')
    # From Arm Dec bottom -> branch cleanly to L-Hand Dec (top) and R-Hand Dec (left-side bus)
    body.append(f'<line x1="{c_mid:.1f}" y1="135" x2="{c_mid:.1f}" y2="157" stroke="{C_TEAL_DARK}" stroke-width="1.5" stroke-dasharray="3 2" marker-end="url(#arr-teal)"/>')
    body.append(
        f'<path d="M {c_mid:.1f} 145 L {c_br:.1f} 145 L {c_br:.1f} 254 L {dec_x-4:.1f} 254" fill="none" stroke="{C_TEAL_DARK}" stroke-width="1.5" stroke-dasharray="3 2" stroke-linejoin="round" marker-end="url(#arr-teal)"/>'
    )

    body.append(rbox(770, 56, 66, 182, ["SMPL-X", "FK"], "url(#grad-blue)", C_BLUE_DARK, double=True, badge="snow", text_size=10.8))
    for (_, _, _, _, col, _, _), cy in zip(streams, ys):
        body.append(f'<line x1="{dec_x+dec_w}" y1="{cy}" x2="766" y2="{cy}" stroke="{col}" stroke-width="1.5" marker-end="url(#arr)"/>')

    body.append(f'<rect x="854" y="42" width="76" height="210" rx="10" fill="#FFFFFF" stroke="{C_TEAL}" stroke-width="1.4"/>')
    body.append(f'<text x="892" y="34" text-anchor="middle" font-family="{FONT}" font-size="9.8" font-weight="700" fill="{C_TEAL_DARK}">3D Recon</text>')
    body.append(f'<image href="{IMG_HERO}" x="859" y="54" width="66" height="186" preserveAspectRatio="xMidYMid meet"/>')
    body.append(f'<line x1="836" y1="147" x2="850" y2="147" stroke="{C_ARROW}" stroke-width="1.8" marker-end="url(#arr)"/>')

    body.append(legend_bar(24, 306, [
        ("flame", "Trainable"),
        ("snow", "Differentiable Frozen Physics"),
        ("dash:" + C_TEAL_DARK, "Hierarchical Conditioning (Body → Arm → {L, R} Hands)"),
    ]))

    write_svg_pdf("\n".join(body), W, H, "fig_codec.pdf")


# ===========================================================================
# FIGURE 4: Slide 10 -- Continuous Anchor-GET (CA-GET, exact forward/backward dataflow!)
# ===========================================================================
def build_fig_caget() -> None:
    W, H = 880, 240
    body = []

    body.append(pose_filmstrip(10, 92, 114, 96, indices=[0, 1], label="3D Pose X", border_col=C_SLATE_BORDER, show_time_axis=False))
    body.append(trapezoid(156, 140, 102, 76, 46, ["Encoder", "E"], "url(#grad-orange)", C_ORANGE, badge="flame", text_size=12))

    # Anchor Mixing
    body.append(f'<rect x="292" y="104" width="122" height="72" rx="10" fill="rgba(15,23,42,0.05)"/>')
    body.append(f'<rect x="290" y="102" width="122" height="72" rx="10" fill="url(#grad-amber)" stroke="{C_AMBER}" stroke-width="1.5"/>')
    body.append(f'<text x="351" y="122" text-anchor="middle" font-family="{FONT}" font-size="11" font-weight="700" fill="{C_INK}">Anchor Mixing</text>')
    for m in range(5):
        tx = 304 + m * 19.5
        if m % 2 == 0:
            body.append(f'<rect x="{tx:.1f}" y="134" width="15.5" height="24" rx="3.5" fill="#FDBA74" stroke="{C_ORANGE}" stroke-width="1.2"/>')
            body.append(f'<text x="{tx+7.7:.1f}" y="149.5" text-anchor="middle" font-family="{FONT}" font-size="8.5" font-weight="700" fill="{C_ORANGE_DEEP}">A</text>')
        else:
            body.append(f'<rect x="{tx:.1f}" y="134" width="15.5" height="24" rx="3.5" fill="#E2E8F0" stroke="{C_SLATE_BORDER}" stroke-width="1.1" stroke-dasharray="2 1.5"/>')
            body.append(f'<text x="{tx+7.7:.1f}" y="149.5" text-anchor="middle" font-family="{FONT}" font-size="8.5" font-weight="700" fill="{C_MUTED}">ε</text>')

    body.append(stacked_transformer(448, 104, 114, 70, ["Flow LLM", "G"], "url(#grad-ice)", C_ICE, layers_tag="×28", badge="snow", dashed=True, text_size=11.5))
    body.append(trapezoid(596, 140, 98, 46, 76, ["Decoder", "D"], "url(#grad-ice)", C_ICE, badge="snow", dashed=True, text_size=11.5))
    body.append(rbox(728, 108, 140, 64, ["3D FK Loss", "vs. GT Pose"], "url(#grad-red)", C_RED, text_size=11.5))

    # Top branch (100% correct forward flow!): z -> Shared Frozen Decoder D -> Recon & Drift Loss
    body.append(trapezoid(364, 42, 92, 32, 52, ["Decoder", "D (Shared)"], "url(#grad-ice)", C_ICE, badge="snow", dashed=True, text_size=9.5))
    body.append(rbox(506, 20, 178, 44, ["Recon + Drift Loss"], "url(#grad-red)", C_RED, text_size=11))

    # Forward arrows
    body.append(f'<line x1="124" y1="140" x2="152" y2="140" stroke="{C_ARROW}" stroke-width="1.8" marker-end="url(#arr)"/>')
    body.append(f'<line x1="258" y1="140" x2="286" y2="140" stroke="{C_ORANGE}" stroke-width="1.8" marker-end="url(#arr-orange)"/>')
    body.append(f'<text x="272" y="131" text-anchor="middle" font-family="{FONT}" font-size="10" font-style="italic" font-weight="700" fill="{C_ORANGE_DEEP}">z</text>')
    body.append(f'<line x1="412" y1="140" x2="444" y2="140" stroke="{C_ARROW}" stroke-width="1.8" marker-end="url(#arr)"/>')
    body.append(f'<line x1="566" y1="140" x2="592" y2="140" stroke="{C_ARROW}" stroke-width="1.8" marker-end="url(#arr)"/>')
    body.append(f'<line x1="694" y1="140" x2="724" y2="140" stroke="{C_ARROW}" stroke-width="1.8" marker-end="url(#arr)"/>')

    # Top branch forward arrows: z -> Shared D -> Recon+Drift Loss
    body.append(f'<path d="M 272 140 L 272 42 L 360 42" fill="none" stroke="{C_ARROW}" stroke-width="1.6" stroke-linejoin="round" marker-end="url(#arr)"/>')
    body.append(f'<line x1="456" y1="42" x2="502" y2="42" stroke="{C_ARROW}" stroke-width="1.6" marker-end="url(#arr)"/>')

    # Exact Continuous Gradient backprop ONLY to Encoder E!
    body.append(
        f'<path d="M 798 172 L 798 208 L 207 208 L 207 180" fill="none" stroke="{C_RED}" stroke-width="2.2" stroke-dasharray="6 3.5" stroke-linejoin="round" marker-end="url(#arr-red)"/>'
        f'<rect x="385" y="197" width="234" height="20" rx="10" fill="#FFFFFF" stroke="{C_RED}" stroke-width="1.1"/>'
        f'<text x="502" y="210.5" text-anchor="middle" font-family="{FONT}" font-size="9.8" font-weight="700" fill="{C_RED}">Exact Continuous Gradient (No STE)</text>'
    )

    body.append(legend_bar(14, 229, [("flame", "Updated (Encoder Only)"), ("snow", "Frozen (Input-Grad Only)")]))

    write_svg_pdf("\n".join(body), W, H, "fig_caget.pdf")


# ===========================================================================
# FIGURE 5: Slide 11 -- Dyadic Schedule Curve + Visual 9-Token Denoising Grid
# ===========================================================================
def build_fig_schedule() -> None:
    W, H = 880, 238
    body = []

    px0, py0, pw, ph = 54, 28, 390, 158
    body.append(f'<rect x="{px0}" y="{py0}" width="{pw}" height="{ph}" rx="6" fill="#FAFBFD" stroke="#E2E8F0" stroke-width="1"/>')
    body.append(f'<text x="{px0+pw/2}" y="16" text-anchor="middle" font-family="{FONT}" font-size="11.2" font-weight="700" fill="{C_INK}">(a) Staggered Noise-Progress Schedule</text>')

    for frac in (0.25, 0.5, 0.75, 1.0):
        gy = py0 + ph * (1.0 - frac)
        body.append(f'<line x1="{px0}" y1="{gy:.1f}" x2="{px0+pw}" y2="{gy:.1f}" stroke="#E2E8F0" stroke-width="0.9"/>')
    for frac in (0.0, 0.5, 1.0):
        gy = py0 + ph * (1.0 - frac)
        body.append(f'<text x="{px0-8}" y="{gy+3.5:.1f}" text-anchor="end" font-family="{FONT}" font-size="9.5" fill="{C_MUTED}">{frac:.1f}</text>')
    for k in range(7):
        gx = px0 + pw * (k / 6.0)
        body.append(f'<line x1="{gx:.1f}" y1="{py0}" x2="{gx:.1f}" y2="{py0+ph}" stroke="#E2E8F0" stroke-width="0.9"/>')
        body.append(f'<text x="{gx:.1f}" y="{py0+ph+15}" text-anchor="middle" font-family="{FONT}" font-size="9.5" fill="{C_MUTED}">k={k}</text>')

    body.append(f'<line x1="{px0}" y1="{py0+ph}" x2="{px0+pw+6}" y2="{py0+ph}" stroke="{C_INK}" stroke-width="1.3"/>')
    body.append(f'<line x1="{px0}" y1="{py0+ph}" x2="{px0}" y2="{py0-6}" stroke="{C_INK}" stroke-width="1.3"/>')
    body.append(f'<text x="{px0+pw/2}" y="{py0+ph+30}" text-anchor="middle" font-family="{FONT}" font-size="10" font-weight="700" fill="{C_SLATE}">ODE Step k</text>')
    body.append(f'<text x="18" y="{py0+ph/2}" text-anchor="middle" transform="rotate(-90 18 {py0+ph/2})" font-family="{FONT}" font-size="10" font-weight="700" fill="{C_SLATE}">Progress t</text>')

    sched = [
        (0.00, 0.00, 0.00),
        (0.35, 0.22, 0.16),
        (0.65, 0.48, 0.36),
        (0.85, 0.74, 0.64),
        (0.95, 0.90, 0.85),
        (0.98, 0.97, 0.95),
        (1.00, 1.00, 1.00),
    ]

    def xy(k: int, val: float) -> tuple[float, float]:
        return px0 + pw * (k / 6.0), py0 + ph * (1.0 - val)

    u0, u1 = xy(0, 0.0), xy(6, 1.0)
    body.append(f'<line x1="{u0[0]:.1f}" y1="{u0[1]:.1f}" x2="{u1[0]:.1f}" y2="{u1[1]:.1f}" stroke="{C_SLATE_BORDER}" stroke-width="1.5" stroke-dasharray="4 3"/>')

    # Distinct colors: Anchor = Orange, Midpoint = Warm Gold, Fine = Teal
    curves = [
        (0, C_ORANGE, 2.6, 3.8),
        (1, C_GOLD, 2.2, 3.2),
        (2, C_TEAL, 2.1, 3.2),
    ]
    for ci, col, sw, cr in curves:
        pts = [xy(k, sched[k][ci]) for k in range(7)]
        pstr = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
        body.append(f'<polyline points="{pstr}" fill="none" stroke="{col}" stroke-width="{sw}" stroke-linecap="round" stroke-linejoin="round"/>')
        for x, y in pts:
            body.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{cr}" fill="{col}" stroke="#FFFFFF" stroke-width="1"/>')

    xa, ya = xy(2, 0.65)
    xf, yf = xy(2, 0.36)
    body.append(f'<line x1="{xa:.1f}" y1="{ya+5:.1f}" x2="{xf:.1f}" y2="{yf-5:.1f}" stroke="{C_ORANGE_DEEP}" stroke-width="1.6"/>')
    body.append(f'<rect x="{xa-64:.1f}" y="{ya+6:.1f}" width="58" height="17" rx="4" fill="#FFFFFF" stroke="{C_ORANGE}" stroke-width="1"/>')
    body.append(f'<text x="{xa-35:.1f}" y="{ya+17.5:.1f}" text-anchor="middle" font-family="{FONT}" font-size="9.2" font-weight="700" fill="{C_ORANGE_DEEP}">Δt = +0.29</text>')

    lx, ly = px0 + pw - 142, py0 + ph - 58
    body.append(f'<rect x="{lx}" y="{ly}" width="136" height="54" rx="6" fill="#FFFFFF" opacity="0.95" stroke="#E2E8F0" stroke-width="1"/>')
    for idx, (col, lbl, dsh) in enumerate([
        (C_ORANGE, "Anchor (640 ms)", ""),
        (C_GOLD, "Midpoint (320 ms)", ""),
        (C_TEAL, "Fine (160 ms)", ""),
        (C_SLATE_BORDER, "Uniform Baseline", ' stroke-dasharray="3 2"'),
    ]):
        ry = ly + 11 + idx * 11.5
        body.append(f'<line x1="{lx+8}" y1="{ry:.1f}" x2="{lx+24}" y2="{ry:.1f}" stroke="{col}" stroke-width="2.4"{dsh}/>')
        body.append(f'<text x="{lx+29}" y="{ry+3.2:.1f}" font-family="{FONT}" font-size="8.6" font-weight="600" fill="{C_INK}">{lbl}</text>')

    # --- Right Panel: 9-Token Progressive Denoising Grid ---
    rx0, ry0 = 492, 28
    scales = [0, 2, 1, 2, 0, 2, 1, 2, 0]
    tags = ["A", "F", "M", "F", "A", "F", "M", "F", "A"]
    cols = [C_ORANGE, C_GOLD, C_TEAL]
    hdr_cols = [C_ORANGE_DEEP, C_GOLD_DARK, C_TEAL_DARK]
    cell_w, cell_h, cgap, rgap = 32, 22, 4.5, 6.5
    grid_w = 9 * cell_w + 8 * cgap
    grid_x0 = rx0 + 40
    grid_cx = grid_x0 + grid_w / 2

    body.append(f'<text x="{grid_cx:.1f}" y="16" text-anchor="middle" font-family="{FONT}" font-size="11.2" font-weight="700" fill="{C_INK}">(b) Soft Re-Anchoring Across Tokens</text>')

    for j, (sc, tg) in enumerate(zip(scales, tags)):
        cx = grid_x0 + j * (cell_w + cgap)
        body.append(f'<text x="{cx+cell_w/2:.1f}" y="{ry0+10}" text-anchor="middle" font-family="{FONT}" font-size="9.6" font-weight="700" fill="{hdr_cols[sc]}">{tg}</text>')

    rows_k = [0, 1, 2, 4, 6]
    for ri, k in enumerate(rows_k):
        ry = ry0 + 18 + ri * (cell_h + rgap)
        body.append(f'<text x="{grid_x0-8:.1f}" y="{ry+14.5:.1f}" text-anchor="end" font-family="{FONT}" font-size="9.5" font-weight="700" fill="{C_SLATE}">k={k}</text>')
        for j, sc in enumerate(scales):
            val = sched[k][sc]
            cx = grid_x0 + j * (cell_w + cgap)
            body.append(f'<rect x="{cx:.1f}" y="{ry:.1f}" width="{cell_w}" height="{cell_h}" rx="4" fill="#E2E8F0" stroke="#CBD5E1" stroke-width="0.9"/>')
            if val > 0:
                op = 0.22 + 0.78 * val
                body.append(f'<rect x="{cx:.1f}" y="{ry:.1f}" width="{cell_w}" height="{cell_h}" rx="4" fill="{cols[sc]}" opacity="{op:.2f}"/>')
            # Ensure crisp contrast on bright Gold cells!
            if sc == 1:
                tcol = "#422006" if val >= 0.35 else C_SLATE
            else:
                tcol = "#FFFFFF" if val >= 0.55 else C_SLATE
            body.append(f'<text x="{cx+cell_w/2:.1f}" y="{ry+14.5:.1f}" text-anchor="middle" font-family="{FONT}" font-size="8.6" font-weight="700" fill="{tcol}">{val:.2f}</text>')

    body.append(
        f'<text x="{grid_cx:.1f}" y="{ry0+178}" text-anchor="middle" font-family="{FONT}" font-size="9.3" font-weight="600" fill="{C_MUTED}">'
        f'k=0: shared noise (t=0)  →  k=1..5: anchors lead (t&lt;1)  →  k=6: done'
        f'</text>'
    )

    write_svg_pdf("\n".join(body), W, H, "fig_schedule.pdf")


# ===========================================================================
# FIGURE 6: Slide 12 -- Dyadic Staggered Anchor-Flow LLM (100% exact CL-PCF sum + planar!)
# ===========================================================================
def build_fig_flow_llm() -> None:
    W, H = 880, 336
    body = []

    # Row 1: Text -> Duration Field -> Smooth GP Prior (aligned cleanly over Motion Tokens!)
    body.append(rbox(16, 14, 150, 50, ["Text", "Prompt"], "url(#grad-blue)", C_BLUE, text_size=11.5))
    body.append(rbox(226, 14, 158, 50, ["Duration Field"], "url(#grad-amber)", C_AMBER, badge="flame", text_size=11.5))
    body.append(gp_wave_box(436, 10, 174, 58, title="Smooth GP Prior"))

    # Row 2: Contiguous Token Sequence [Text | SEP | Dyadic Motion Tokens]
    tok_svg, tok_r, text_mid, mot_mid = dyadic_token_strip(192, 118, n_text=4, n_mot=9, tok_w=22, tok_h=26, gap=4.5, show_noise_bars=True)
    body.append(tok_svg)

    # Row 3: 28L Bidirectional Qwen3 Backbone
    body.append(stacked_transformer(178, 184, 466, 70, ["Bidirectional Qwen3 Backbone"], "url(#grad-orange)", C_ORANGE, layers_tag="×28", badge="flame", text_size=13))
    body.append(
        f'<line x1="202" y1="240" x2="262" y2="240" stroke="{C_ORANGE_DEEP}" stroke-width="1.3" marker-start="url(#arr-orange)" marker-end="url(#arr-orange)"/>'
        f'<text x="270" y="243.5" font-family="{FONT}" font-size="9.2" font-weight="600" fill="{C_ORANGE_DEEP}">Full Bidirectional Attention</text>'
    )

    # Row 4: AdaLN Head
    body.append(rbox(316, 276, 190, 44, ["AdaLN Head"], "url(#grad-teal)", C_TEAL, badge="flame", text_size=12))

    # Right Column: Euler Soft Re-Anchoring Step
    body.append(rbox(698, 186, 164, 66, ["Euler Soft", "Re-Anchoring"], "url(#grad-blue)", C_BLUE, text_size=11.8, sub_badge="6 steps"))

    # Left: CL-PCF Adapter (solid border = Trainable, dashed arrow = 3D feedback signal!)
    body.append(rbox(16, 194, 114, 50, ["CL-PCF", "Adapter"], "url(#grad-teal)", C_TEAL, badge="flame", dashed=False, text_size=11))

    # --- 100% Planar Non-Crossing Arrows ---
    body.append(f'<line x1="166" y1="39" x2="222" y2="39" stroke="{C_ARROW}" stroke-width="1.7" marker-end="url(#arr)"/>')
    body.append(f'<line x1="384" y1="39" x2="432" y2="39" stroke="{C_ARROW}" stroke-width="1.7" marker-end="url(#arr)"/>')
    body.append(f'<text x="408" y="32" text-anchor="middle" font-family="{FONT}" font-size="10" font-style="italic" font-weight="700" fill="{C_SLATE}">M</text>')

    # Text -> Text Tokens
    body.append(f'<path d="M 91 64 L 91 131 L 188 131" fill="none" stroke="{C_ARROW}" stroke-width="1.7" stroke-linejoin="round" marker-end="url(#arr)"/>')
    # GP Prior -> Dyadic Motion Tokens (crisp shaft!)
    body.append(f'<line x1="{mot_mid:.1f}" y1="68" x2="{mot_mid:.1f}" y2="87" stroke="{C_ARROW}" stroke-width="1.7" marker-end="url(#arr)"/>')
    body.append(f'<text x="{mot_mid+26:.1f}" y="81" font-family="{FONT}" font-size="9.2" font-weight="700" fill="{C_SLATE}">t = 0</text>')

    # Token strip -> Qwen3
    body.append(f'<line x1="{text_mid:.1f}" y1="144" x2="{text_mid:.1f}" y2="176" stroke="{C_ARROW}" stroke-width="1.7" marker-end="url(#arr)"/>')
    body.append(f'<line x1="315" y1="144" x2="315" y2="176" stroke="{C_ARROW}" stroke-width="1.7" marker-end="url(#arr)"/>')
    body.append(f'<line x1="{mot_mid:.1f}" y1="144" x2="{mot_mid:.1f}" y2="176" stroke="{C_ARROW}" stroke-width="1.7" marker-end="url(#arr)"/>')

    # CL-PCF dashed teal conditioning into Qwen3
    body.append(f'<line x1="130" y1="219" x2="174" y2="219" stroke="{C_TEAL_DARK}" stroke-width="1.9" stroke-dasharray="4.5 2.5" marker-end="url(#arr-teal)"/>')
    body.append(f'<text x="151" y="211" text-anchor="middle" font-family="{FONT}" font-size="8.8" font-weight="700" fill="{C_TEAL_DARK}">+ 3D</text>')

    # Qwen3 -> AdaLN Head
    body.append(f'<line x1="411" y1="254" x2="411" y2="272" stroke="{C_ARROW}" stroke-width="1.8" marker-end="url(#arr)"/>')

    # AdaLN Head -> Euler Soft Re-Anchoring -> clean loop touching Motion Token right edge!
    body.append(f'<path d="M 506 298 L 780 298 L 780 257" fill="none" stroke="{C_ORANGE}" stroke-width="1.9" stroke-linejoin="round" marker-end="url(#arr-orange)"/>')
    body.append(math_x1_hat(676, 290, prefix="Clean Estimate", color=C_ORANGE_DEEP, size=10.0))

    body.append(f'<path d="M 780 186 L 780 131 L {tok_r + 8:.1f} 131" fill="none" stroke="{C_ORANGE}" stroke-width="1.9" stroke-linejoin="round" marker-end="url(#arr-orange)"/>')
    body.append(math_y_sup(698, 124, "(k+1)", prefix="Next State", color=C_ORANGE_DEEP, size=10.0))

    body.append(legend_bar(16, 323, [("flame", "Trainable"), ("dot:" + C_ORANGE, "Anchor"), ("dot:" + C_GOLD, "Midpoint"), ("dot:" + C_TEAL, "Fine")]))

    write_svg_pdf("\n".join(body), W, H, "fig_flow_llm.pdf")


# ===========================================================================
# FIGURE 7: Slide 14 -- CL-PCF (Closed-Loop 3D Proprioceptive Feedback)
# ===========================================================================
def build_fig_clpcf() -> None:
    W, H = 880, 268
    body = []

    body.append(stacked_transformer(152, 24, 148, 66, ["Qwen3", "Step k − 1"], "url(#grad-orange)", C_ORANGE, layers_tag="×28", badge="flame", text_size=11.8))
    body.append(trapezoid(346, 57, 108, 46, 76, ["ArmChain", "Decoder"], "url(#grad-ice)", C_ICE, badge="snow", dashed=True, text_size=11))
    body.append(rbox(492, 29, 100, 56, ["SMPL-X", "FK"], "url(#grad-blue)", C_BLUE_DARK, double=True, badge="snow", text_size=11.5))
    body.append(annotated_3d_proprio_card(640, 14, 224, 224, title="3D Proprioceptive State"))

    body.append(rbox(14, 162, 100, 54, ["Text", "Prompt"], "url(#grad-blue)", C_BLUE, text_size=11.5))
    body.append(stacked_transformer(152, 156, 148, 66, ["Qwen3", "Step k"], "url(#grad-orange)", C_ORANGE, layers_tag="×28", badge="flame", text_size=11.8))
    body.append(op_circle(346, 189, symbol="+", r=12.5, stroke=C_TEAL_DARK))
    body.append(rbox(406, 158, 162, 62, ["CL-PCF Adapter"], "url(#grad-teal)", C_TEAL, badge="flame", text_size=11.8, sub_badge="Zero-Init"))

    # Top forward pipeline
    body.append(f'<line x1="304" y1="57" x2="342" y2="57" stroke="{C_ORANGE}" stroke-width="1.9" marker-end="url(#arr-orange)"/>')
    body.append(math_x1_hat(321, 48, prefix="", color=C_ORANGE_DEEP, size=10.5))
    body.append(f'<line x1="454" y1="57" x2="488" y2="57" stroke="{C_ARROW}" stroke-width="1.8" marker-end="url(#arr)"/>')
    body.append(f'<line x1="592" y1="57" x2="636" y2="57" stroke="{C_ARROW}" stroke-width="1.8" marker-end="url(#arr)"/>')

    # Latent progression from Step k-1 -> Step k
    body.append(f'<line x1="226" y1="90" x2="226" y2="148" stroke="{C_ARROW}" stroke-width="1.8" marker-end="url(#arr)"/>')
    body.append(math_y_sup(240, 124, "(k)", prefix="", color=C_SLATE, size=10.5))

    # Text -> Qwen3 Step k
    body.append(f'<line x1="114" y1="189" x2="148" y2="189" stroke="{C_ARROW}" stroke-width="1.8" marker-end="url(#arr)"/>')

    # Closed-loop 3D feedback
    body.append(f'<line x1="640" y1="189" x2="572" y2="189" stroke="{C_TEAL_DARK}" stroke-width="2.0" stroke-dasharray="5 3" marker-end="url(#arr-teal)"/>')
    body.append(f'<text x="606" y="180" text-anchor="middle" font-family="{FONT}" font-size="9.2" font-weight="700" fill="{C_TEAL_DARK}">3D Cue</text>')

    body.append(f'<line x1="406" y1="189" x2="363" y2="189" stroke="{C_TEAL_DARK}" stroke-width="2.0" stroke-dasharray="5 3" marker-end="url(#arr-teal)"/>')
    body.append(f'<line x1="333" y1="189" x2="305" y2="189" stroke="{C_TEAL_DARK}" stroke-width="2.0" stroke-dasharray="5 3" marker-end="url(#arr-teal)"/>')

    body.append(legend_bar(16, 255, [
        ("flame", "Trainable"),
        ("snow", "Frozen"),
        ("dot:" + C_ORANGE, "Arm Chain"),
        ("dot:" + C_RED, "Body Landmarks"),
        ("dot:" + C_TEAL, "Fingertips & Palm SO(3)"),
    ]))

    write_svg_pdf("\n".join(body), W, H, "fig_clpcf.pdf")


def main() -> None:
    build_fig_task()
    build_fig_overview()
    build_fig_codec()
    build_fig_caget()
    build_fig_schedule()
    build_fig_flow_llm()
    build_fig_clpcf()
    print("All 7 refined paper-grade vector PDF figures generated successfully!")


if __name__ == "__main__":
    main()
