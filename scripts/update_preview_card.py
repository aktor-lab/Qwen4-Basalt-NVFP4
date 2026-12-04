#!/usr/bin/env python3
"""Deterministic preview-banner renderer for Qwen4-35B-A3B NVFP4 on Basalt.

Equal collaborators:
  - Lasse (Maxrio9 / @lasse_ai)
  - Niklas Lenz (Nipale-ai / @niklaslenz_ai)

Reads verified benchmark receipts, model metadata, and equal collaborator
attribution directly from ENGINE_PIN.json and renders a crisp 1280x640
dark-mode Blackwell preview banner using native libcairo + libpangocairo
via ctypes (zero third-party Python packages, zero network calls).
"""

from __future__ import annotations

import argparse
import ctypes
import ctypes.util
import hashlib
import json
import math
import re
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

WIDTH = 1280
HEIGHT = 640

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PIN = REPO_ROOT / "ENGINE_PIN.json"
DEFAULT_OUT = REPO_ROOT / "assets" / "preview-banner.png"
DEFAULT_BACKDROP = REPO_ROOT / "assets" / "social-preview.png"

CAIRO_FORMAT_ARGB32 = 0
CAIRO_OPERATOR_OVER = 2
CAIRO_OPERATOR_DEST_IN = 8
PANGO_ALIGN_LEFT = 0
PANGO_ALIGN_CENTER = 1
PANGO_ALIGN_RIGHT = 2

_PRIVATE_PATTERNS = (
    re.compile(r"\b100\.(?:\d{1,3})\.(?:\d{1,3})\.(?:\d{1,3})\b"),
    re.compile(r"\b192\.168\.(?:\d{1,3})\.(?:\d{1,3})\b"),
    re.compile(r"(?:/home/|/mnt/|/srv/|/Users/)"),
)


@dataclass(frozen=True)
class TierCard:
    key: str
    title: str
    headline: str
    unit: str
    line1: str
    line2: str
    accent_rgb: tuple[float, float, float]


@dataclass(frozen=True)
class BannerModel:
    model_title: str
    quant_tag: str
    collaborators: str
    hero_speed: str
    hero_badge: str
    status_badge: str
    tiers: tuple[TierCard, ...]


def _fmt_num(value: Any, decimals: int = 2) -> str:
    if isinstance(value, (list, tuple)) and len(value) == 2:
        return f"{float(value[0]):.{decimals}f}–{float(value[1]):.{decimals}f}"
    if isinstance(value, (int, float)):
        return f"{float(value):.{decimals}f}"
    return str(value)


def _fmt_compact_k(value: float) -> str:
    if value >= 1000:
        return f"{value / 1000.0:.1f}K"
    return f"{value:.0f}"


def _max_num(value: Any) -> float:
    if isinstance(value, (list, tuple)) and value:
        return max(float(v) for v in value)
    return float(value)


def _format_collaborators(pin: dict[str, Any]) -> str:
    authors = pin.get("authors") or []
    handles = (pin.get("git_attribution") or {}).get("github_handles") or []
    formatted: list[str] = []
    for idx, author in enumerate(authors):
        gh = handles[idx] if idx < len(handles) else None
        match = re.match(r"^(.+?)\s*\((@[^)]+)\)\s*$", str(author).strip())
        if match and gh:
            name, x_handle = match.group(1).strip(), match.group(2).strip()
            formatted.append(f"{name} ({gh} / {x_handle})")
        elif gh:
            formatted.append(f"{author} ({gh})")
        else:
            formatted.append(str(author))
    if not formatted:
        return "Lasse (Maxrio9 / @lasse_ai) · Niklas Lenz (Nipale-ai / @niklaslenz_ai)"
    return " · ".join(formatted)


def parse_engine_pin(pin_path: Path) -> BannerModel:
    pin = json.loads(pin_path.read_text(encoding="utf-8"))
    weights = pin.get("weights") or {}
    model_id = str(weights.get("model_id") or "Qwen4-35B-A3B-NVFP4")
    if model_id.endswith("-NVFP4"):
        model_title = model_id[: -len("-NVFP4")]
        quant_tag = "NVFP4"
    else:
        model_title = model_id
        quant_tag = "NVFP4"

    verified = (pin.get("receipts") or {}).get("verified_release") or {}
    required_keys = (
        "rtx5090_32gb",
        "rtxpro6000_96gb",
        "rtxpro4500_32gb",
        "dgx_spark_gb10",
        "rtx5060ti_16gb",
    )
    missing = [k for k in required_keys if k not in verified]
    if missing:
        raise ValueError(f"ENGINE_PIN.json missing verified_release keys: {', '.join(missing)}")

    r5090 = verified["rtx5090_32gb"]
    r6000 = verified["rtxpro6000_96gb"]
    r4500 = verified["rtxpro4500_32gb"]
    rspark = verified["dgx_spark_gb10"]
    r5060 = verified["rtx5060ti_16gb"]

    all_stock = all(str(verified[k].get("clocks", "")).lower() == "stock" for k in required_keys)
    all_bit_exact = all("bit-exact" in str(verified[k].get("greedy_parity", "")).lower() for k in required_keys)

    status_parts: list[str] = []
    if all_stock:
        status_parts.append("STOCK CLOCKS")
    if all_bit_exact:
        status_parts.append("BIT-EXACT GREEDY PARITY")
    status_parts.append(f"{len(required_keys)} VERIFIED BLACKWELL TIERS")
    status_badge = " · ".join(status_parts)

    hero_val = float(r5090.get("c1_8k_dflash2_direct_int8_tok_s") or r5090["c1_8k_dflash2_ram_int8_tok_s"])
    hero_speed = f"{hero_val:.2f}"
    hero_badge = "RTX 5090 · DFlash2 8K c=1"

    r6000_c8_peak = _max_num(r6000["c8_8k_agg_tok_s"])
    r6000_prefill = float(r6000.get("prefill_tok_s") or 0)
    r6000_prefill_str = f"Prefill {_fmt_compact_k(r6000_prefill)}" if r6000_prefill > 0 else f"c=4: {_fmt_num(r6000['c4_8k_agg_tok_s'], 1)}"

    spark_headline = rspark.get("c1_8k_dflash2_solo_tok_s") or rspark["c1_8k_dflash2_tok_s"]

    tiers = (
        TierCard(
            key="rtx5090_32gb",
            title="RTX 5090 32 GB",
            headline=f"{hero_val:.2f}",
            unit="tok/s",
            line1=f"8K c=1 · c=4: {_fmt_num(r5090['c4_8k_agg_tok_s'])} · c=8: {_fmt_num(r5090['c8_8k_agg_tok_s'])}",
            line2=f"512K: {_fmt_num(r5090['c1_512k_tok_s'])} · {_fmt_num(r5090['peak_vram_gib_8k'], 1)} GiB",
            accent_rgb=(0.66, 0.50, 1.00),
        ),
        TierCard(
            key="rtxpro6000_96gb",
            title="RTX PRO 6000 96 GB",
            headline=_fmt_num(r6000["c1_8k_dflash2_tok_s"]),
            unit="tok/s",
            line1=f"8K c=1 · c=8: {r6000_c8_peak:.2f}",
            line2=f"{r6000_prefill_str} · {_fmt_num(r6000['peak_vram_gib_8k'], 1)} GiB",
            accent_rgb=(0.56, 0.62, 1.00),
        ),
        TierCard(
            key="rtxpro4500_32gb",
            title="RTX PRO 4500 32 GB",
            headline=_fmt_num(r4500["c1_8k_dflash2_t16_tok_s"]),
            unit="tok/s",
            line1=f"8K c=1 · c=4: {_fmt_num(r4500['c4_8k_decode_tok_s'])}",
            line2=f"32K: {_fmt_num(r4500['c1_32k_dflash2_tok_s'])} · {_fmt_num(r4500['peak_vram_gib_8k'], 1)} GiB",
            accent_rgb=(0.48, 0.72, 1.00),
        ),
        TierCard(
            key="dgx_spark_gb10",
            title="DGX Spark GB10 121 GiB",
            headline=_fmt_num(spark_headline),
            unit="tok/s",
            line1=f"Solo 8K c=1 · Bal: {_fmt_num(rspark['c1_8k_dflash2_tok_s'])} · c=8: {_fmt_num(rspark['c8_8k_agg_tok_s'])}",
            line2=f"DFlash2 sm_121 · ≤{_fmt_num(rspark['max_power_w'], 1)} W · 128K: {_fmt_num(rspark['c1_128k_dflash2_tok_s'])}",
            accent_rgb=(0.40, 0.84, 0.76),
        ),
        TierCard(
            key="rtx5060ti_16gb",
            title="RTX 5060 Ti 16 GB",
            headline=_fmt_num(r5060["c1_8k_mtp_tok_s"]),
            unit="tok/s",
            line1=f"8K MTP · 128K: {_fmt_num(r5060['c1_128k_mtp_tok_s'])} · c=4: {_fmt_num(r5060['c4_8k_mtp_agg_tok_s'])}",
            line2=f"Built-in MTP (--spec 8) · ≤{_fmt_num(r5060['peak_vram_gib'], 1)} GiB VRAM",
            accent_rgb=(0.82, 0.56, 1.00),
        ),
    )

    model = BannerModel(
        model_title=model_title,
        quant_tag=quant_tag,
        collaborators=_format_collaborators(pin),
        hero_speed=hero_speed,
        hero_badge=hero_badge,
        status_badge=status_badge,
        tiers=tiers,
    )
    _validate_public_clean(model)
    return model


def _validate_public_clean(model: BannerModel) -> None:
    fields = [
        model.model_title,
        model.quant_tag,
        model.collaborators,
        model.hero_speed,
        model.hero_badge,
        model.status_badge,
    ]
    for tier in model.tiers:
        fields.extend([tier.title, tier.headline, tier.unit, tier.line1, tier.line2])
    joined = "\n".join(fields)
    for pat in _PRIVATE_PATTERNS:
        m = pat.search(joined)
        if m:
            raise ValueError(f"Refusing to render private string into public card: {m.group(0)!r}")


class _PangoRectangle(ctypes.Structure):
    _fields_ = [
        ("x", ctypes.c_int),
        ("y", ctypes.c_int),
        ("width", ctypes.c_int),
        ("height", ctypes.c_int),
    ]


class _CairoPango:
    def __init__(self) -> None:
        cairo_name = ctypes.util.find_library("cairo") or "libcairo.so.2"
        pango_name = ctypes.util.find_library("pango-1.0") or "libpango-1.0.so.0"
        pangocairo_name = ctypes.util.find_library("pangocairo-1.0") or "libpangocairo-1.0.so.0"
        gobject_name = ctypes.util.find_library("gobject-2.0") or "libgobject-2.0.so.0"

        self.cairo = ctypes.CDLL(cairo_name)
        self.pango = ctypes.CDLL(pango_name)
        self.pangocairo = ctypes.CDLL(pangocairo_name)
        self.gobject = ctypes.CDLL(gobject_name)

        c = self.cairo
        c.cairo_image_surface_create.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int]
        c.cairo_image_surface_create.restype = ctypes.c_void_p
        c.cairo_image_surface_create_from_png.argtypes = [ctypes.c_char_p]
        c.cairo_image_surface_create_from_png.restype = ctypes.c_void_p
        c.cairo_image_surface_get_width.argtypes = [ctypes.c_void_p]
        c.cairo_image_surface_get_width.restype = ctypes.c_int
        c.cairo_image_surface_get_height.argtypes = [ctypes.c_void_p]
        c.cairo_image_surface_get_height.restype = ctypes.c_int
        c.cairo_surface_status.argtypes = [ctypes.c_void_p]
        c.cairo_surface_status.restype = ctypes.c_int
        c.cairo_surface_write_to_png.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        c.cairo_surface_write_to_png.restype = ctypes.c_int
        c.cairo_surface_destroy.argtypes = [ctypes.c_void_p]

        c.cairo_create.argtypes = [ctypes.c_void_p]
        c.cairo_create.restype = ctypes.c_void_p
        c.cairo_destroy.argtypes = [ctypes.c_void_p]
        c.cairo_save.argtypes = [ctypes.c_void_p]
        c.cairo_restore.argtypes = [ctypes.c_void_p]
        c.cairo_set_operator.argtypes = [ctypes.c_void_p, ctypes.c_int]
        c.cairo_set_source_rgb.argtypes = [ctypes.c_void_p, ctypes.c_double, ctypes.c_double, ctypes.c_double]
        c.cairo_set_source_rgba.argtypes = [
            ctypes.c_void_p,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
        ]
        c.cairo_set_source.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        c.cairo_set_source_surface.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_double, ctypes.c_double]
        c.cairo_paint.argtypes = [ctypes.c_void_p]
        c.cairo_paint_with_alpha.argtypes = [ctypes.c_void_p, ctypes.c_double]
        c.cairo_mask.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        c.cairo_rectangle.argtypes = [
            ctypes.c_void_p,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
        ]
        c.cairo_clip.argtypes = [ctypes.c_void_p]
        c.cairo_new_path.argtypes = [ctypes.c_void_p]
        c.cairo_new_sub_path.argtypes = [ctypes.c_void_p]
        c.cairo_close_path.argtypes = [ctypes.c_void_p]
        c.cairo_move_to.argtypes = [ctypes.c_void_p, ctypes.c_double, ctypes.c_double]
        c.cairo_line_to.argtypes = [ctypes.c_void_p, ctypes.c_double, ctypes.c_double]
        c.cairo_arc.argtypes = [
            ctypes.c_void_p,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
        ]
        c.cairo_fill.argtypes = [ctypes.c_void_p]
        c.cairo_fill_preserve.argtypes = [ctypes.c_void_p]
        c.cairo_stroke.argtypes = [ctypes.c_void_p]
        c.cairo_set_line_width.argtypes = [ctypes.c_void_p, ctypes.c_double]

        c.cairo_pattern_create_linear.argtypes = [
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
        ]
        c.cairo_pattern_create_linear.restype = ctypes.c_void_p
        c.cairo_pattern_create_radial.argtypes = [
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
        ]
        c.cairo_pattern_create_radial.restype = ctypes.c_void_p
        c.cairo_pattern_add_color_stop_rgba.argtypes = [
            ctypes.c_void_p,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
        ]
        c.cairo_pattern_destroy.argtypes = [ctypes.c_void_p]

        p = self.pango
        p.pango_font_description_from_string.argtypes = [ctypes.c_char_p]
        p.pango_font_description_from_string.restype = ctypes.c_void_p
        p.pango_font_description_free.argtypes = [ctypes.c_void_p]
        p.pango_layout_set_font_description.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        p.pango_layout_set_text.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int]
        p.pango_layout_set_alignment.argtypes = [ctypes.c_void_p, ctypes.c_int]
        p.pango_layout_get_pixel_extents.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(_PangoRectangle),
            ctypes.POINTER(_PangoRectangle),
        ]

        pc = self.pangocairo
        pc.pango_cairo_create_layout.argtypes = [ctypes.c_void_p]
        pc.pango_cairo_create_layout.restype = ctypes.c_void_p
        pc.pango_cairo_show_layout.argtypes = [ctypes.c_void_p, ctypes.c_void_p]

        self.gobject.g_object_unref.argtypes = [ctypes.c_void_p]


def _rounded_rect(c: ctypes.CDLL, cr: ctypes.c_void_p, x: float, y: float, w: float, h: float, r: float) -> None:
    r = min(r, w / 2.0, h / 2.0)
    c.cairo_new_sub_path(cr)
    c.cairo_arc(cr, x + w - r, y + r, r, -math.pi / 2.0, 0.0)
    c.cairo_arc(cr, x + w - r, y + h - r, r, 0.0, math.pi / 2.0)
    c.cairo_arc(cr, x + r, y + h - r, r, math.pi / 2.0, math.pi)
    c.cairo_arc(cr, x + r, y + r, r, math.pi, 1.5 * math.pi)
    c.cairo_close_path(cr)


def _measure_text(
    cp: _CairoPango,
    cr: ctypes.c_void_p,
    text: str,
    font_desc: str,
) -> tuple[int, int]:
    layout = cp.pangocairo.pango_cairo_create_layout(cr)
    desc = cp.pango.pango_font_description_from_string(font_desc.encode("utf-8"))
    cp.pango.pango_layout_set_font_description(layout, desc)
    raw = text.encode("utf-8")
    cp.pango.pango_layout_set_text(layout, raw, len(raw))
    ink = _PangoRectangle()
    logical = _PangoRectangle()
    cp.pango.pango_layout_get_pixel_extents(layout, ctypes.byref(ink), ctypes.byref(logical))
    cp.pango.pango_font_description_free(desc)
    cp.gobject.g_object_unref(layout)
    return logical.width, logical.height


def _draw_text(
    cp: _CairoPango,
    cr: ctypes.c_void_p,
    x: float,
    y: float,
    text: str,
    font_desc: str,
    rgba: tuple[float, float, float, float],
    align: int = PANGO_ALIGN_LEFT,
) -> tuple[int, int]:
    layout = cp.pangocairo.pango_cairo_create_layout(cr)
    desc = cp.pango.pango_font_description_from_string(font_desc.encode("utf-8"))
    cp.pango.pango_layout_set_font_description(layout, desc)
    cp.pango.pango_layout_set_alignment(layout, align)
    raw = text.encode("utf-8")
    cp.pango.pango_layout_set_text(layout, raw, len(raw))
    ink = _PangoRectangle()
    logical = _PangoRectangle()
    cp.pango.pango_layout_get_pixel_extents(layout, ctypes.byref(ink), ctypes.byref(logical))

    cp.cairo.cairo_save(cr)
    cp.cairo.cairo_set_source_rgba(cr, *rgba)
    cp.cairo.cairo_move_to(cr, x, y)
    cp.pangocairo.pango_cairo_show_layout(cr, layout)
    cp.cairo.cairo_restore(cr)

    cp.pango.pango_font_description_free(desc)
    cp.gobject.g_object_unref(layout)
    return logical.width, logical.height


def _draw_small_emblem(cp: _CairoPango, cr: ctypes.c_void_p, cx: float, cy: float, radius: float) -> None:
    c = cp.cairo
    c.cairo_save(cr)
    # 6-point stylized crystal icon matching the Basalt NVFP4 pill mark
    for i in range(6):
        angle = i * (math.pi / 3.0) - math.pi / 6.0
        x1 = cx + math.cos(angle) * radius * 0.42
        y1 = cy + math.sin(angle) * radius * 0.42
        x2 = cx + math.cos(angle + 0.35) * radius
        y2 = cy + math.sin(angle + 0.35) * radius
        x3 = cx + math.cos(angle + 0.85) * radius * 0.82
        y3 = cy + math.sin(angle + 0.85) * radius * 0.82
        c.cairo_move_to(cr, x1, y1)
        c.cairo_line_to(cr, x2, y2)
        c.cairo_line_to(cr, x3, y3)
        c.cairo_close_path(cr)
        if i % 2 == 0:
            c.cairo_set_source_rgba(cr, 0.78, 0.68, 1.0, 0.95)
        else:
            c.cairo_set_source_rgba(cr, 0.56, 0.44, 0.96, 0.85)
        c.cairo_fill(cr)
    c.cairo_restore(cr)


def _draw_fallback_crystal(cp: _CairoPango, cr: ctypes.c_void_p) -> None:
    c = cp.cairo
    cx, cy = 1005.0, 325.0
    # Outer violet bloom
    glow = c.cairo_pattern_create_radial(cx, cy, 30.0, cx, cy, 260.0)
    c.cairo_pattern_add_color_stop_rgba(glow, 0.0, 0.54, 0.30, 0.98, 0.45)
    c.cairo_pattern_add_color_stop_rgba(glow, 0.55, 0.36, 0.16, 0.82, 0.18)
    c.cairo_pattern_add_color_stop_rgba(glow, 1.0, 0.10, 0.05, 0.30, 0.0)
    c.cairo_set_source(cr, glow)
    c.cairo_paint(cr)
    c.cairo_pattern_destroy(glow)

    # Geometric hexagonal crystal blades
    for i in range(6):
        a = i * (math.pi / 3.0) - math.pi / 6.0
        pts = [
            (cx + math.cos(a) * 58.0, cy + math.sin(a) * 58.0),
            (cx + math.cos(a + 0.28) * 182.0, cy + math.sin(a + 0.28) * 182.0),
            (cx + math.cos(a + 0.72) * 158.0, cy + math.sin(a + 0.72) * 158.0),
            (cx + math.cos(a + 0.92) * 62.0, cy + math.sin(a + 0.92) * 62.0),
        ]
        c.cairo_move_to(cr, pts[0][0], pts[0][1])
        for px, py in pts[1:]:
            c.cairo_line_to(cr, px, py)
        c.cairo_close_path(cr)
        c.cairo_set_source_rgba(cr, 0.52, 0.38, 0.96, 0.42 if i % 2 == 0 else 0.28)
        c.cairo_fill_preserve(cr)
        c.cairo_set_source_rgba(cr, 0.86, 0.80, 1.0, 0.65)
        c.cairo_set_line_width(cr, 2.0)
        c.cairo_stroke(cr)


def _draw_backdrop(cp: _CairoPango, cr: ctypes.c_void_p, backdrop_path: Path | None) -> None:
    c = cp.cairo

    # Base dark-mode ultraviolet gradient matching the Blackwell Flagship palette
    bg = c.cairo_pattern_create_linear(0.0, 0.0, WIDTH, HEIGHT)
    c.cairo_pattern_add_color_stop_rgba(bg, 0.00, 0.039, 0.035, 0.125, 1.0)
    c.cairo_pattern_add_color_stop_rgba(bg, 0.48, 0.055, 0.043, 0.185, 1.0)
    c.cairo_pattern_add_color_stop_rgba(bg, 0.82, 0.140, 0.080, 0.365, 1.0)
    c.cairo_pattern_add_color_stop_rgba(bg, 1.00, 0.205, 0.095, 0.440, 1.0)
    c.cairo_set_source(cr, bg)
    c.cairo_paint(cr)
    c.cairo_pattern_destroy(bg)

    # Subtle ambient radial glow on the right behind the crystal
    rad = c.cairo_pattern_create_radial(1030.0, 310.0, 40.0, 1030.0, 310.0, 460.0)
    c.cairo_pattern_add_color_stop_rgba(rad, 0.0, 0.44, 0.22, 0.85, 0.42)
    c.cairo_pattern_add_color_stop_rgba(rad, 0.6, 0.24, 0.12, 0.58, 0.16)
    c.cairo_pattern_add_color_stop_rgba(rad, 1.0, 0.04, 0.03, 0.12, 0.0)
    c.cairo_set_source(cr, rad)
    c.cairo_paint(cr)
    c.cairo_pattern_destroy(rad)

    # Composite the right-side 3D translucent Qwen crystal emblem from social-preview.png
    # when available, shifted +32px right with smooth 2D alpha feathering (left + top) so
    # there is zero visible seam against the ultraviolet backdrop.
    composited = False
    if backdrop_path is not None and backdrop_path.is_file():
        src = c.cairo_image_surface_create_from_png(str(backdrop_path).encode("utf-8"))
        if src and c.cairo_surface_status(src) == 0:
            sw = c.cairo_image_surface_get_width(src)
            sh = c.cairo_image_surface_get_height(src)
            if sw == WIDTH and sh == HEIGHT:
                layer = c.cairo_image_surface_create(CAIRO_FORMAT_ARGB32, WIDTH, HEIGHT)
                lcr = c.cairo_create(layer)
                try:
                    c.cairo_rectangle(lcr, 770.0, 92.0, WIDTH - 770.0, HEIGHT - 92.0)
                    c.cairo_clip(lcr)
                    c.cairo_set_source_surface(lcr, src, 32.0, 0.0)
                    c.cairo_paint(lcr)

                    # Feather left edge (x=770..845) so zero old card border or seam appears
                    c.cairo_set_operator(lcr, CAIRO_OPERATOR_DEST_IN)
                    hmask = c.cairo_pattern_create_linear(770.0, 0.0, 845.0, 0.0)
                    c.cairo_pattern_add_color_stop_rgba(hmask, 0.0, 0.0, 0.0, 0.0, 0.0)
                    c.cairo_pattern_add_color_stop_rgba(hmask, 1.0, 0.0, 0.0, 0.0, 1.0)
                    c.cairo_set_source(lcr, hmask)
                    c.cairo_paint(lcr)
                    c.cairo_pattern_destroy(hmask)

                    # Feather top edge (y=92..152) so the top pill bar blends seamlessly
                    vmask = c.cairo_pattern_create_linear(0.0, 92.0, 0.0, 152.0)
                    c.cairo_pattern_add_color_stop_rgba(vmask, 0.0, 0.0, 0.0, 0.0, 0.0)
                    c.cairo_pattern_add_color_stop_rgba(vmask, 1.0, 0.0, 0.0, 0.0, 1.0)
                    c.cairo_set_source(lcr, vmask)
                    c.cairo_paint(lcr)
                    c.cairo_pattern_destroy(vmask)
                finally:
                    c.cairo_destroy(lcr)

                c.cairo_save(cr)
                c.cairo_set_source_surface(cr, layer, 0.0, 0.0)
                c.cairo_paint(cr)
                c.cairo_restore(cr)
                c.cairo_surface_destroy(layer)
                composited = True
        if src:
            c.cairo_surface_destroy(src)

    if not composited:
        _draw_fallback_crystal(cp, cr)


def _draw_pill(
    cp: _CairoPango,
    cr: ctypes.c_void_p,
    x: float,
    y: float,
    w: float,
    h: float,
    fill_rgba: tuple[float, float, float, float],
    stroke_rgba: tuple[float, float, float, float],
    line_width: float = 1.25,
) -> None:
    c = cp.cairo
    _rounded_rect(c, cr, x, y, w, h, h / 2.0)
    c.cairo_set_source_rgba(cr, *fill_rgba)
    c.cairo_fill_preserve(cr)
    c.cairo_set_source_rgba(cr, *stroke_rgba)
    c.cairo_set_line_width(cr, line_width)
    c.cairo_stroke(cr)


def _draw_tier_card(
    cp: _CairoPango,
    cr: ctypes.c_void_p,
    x: float,
    y: float,
    w: float,
    h: float,
    tier: TierCard,
    headline_pt: int,
) -> None:
    c = cp.cairo
    # Card surface with subtle vertical tint
    _rounded_rect(c, cr, x, y, w, h, 16.0)
    grad = c.cairo_pattern_create_linear(x, y, x, y + h)
    c.cairo_pattern_add_color_stop_rgba(grad, 0.0, 0.11, 0.085, 0.255, 0.86)
    c.cairo_pattern_add_color_stop_rgba(grad, 1.0, 0.075, 0.058, 0.195, 0.90)
    c.cairo_set_source(cr, grad)
    c.cairo_fill_preserve(cr)
    c.cairo_pattern_destroy(grad)

    c.cairo_set_source_rgba(cr, 0.56, 0.48, 0.88, 0.36)
    c.cairo_set_line_width(cr, 1.2)
    c.cairo_stroke(cr)

    # Top accent hairline bar
    ar, ag, ab = tier.accent_rgb
    _rounded_rect(c, cr, x + 16.0, y + 1.0, 44.0, 3.0, 1.5)
    c.cairo_set_source_rgba(cr, ar, ag, ab, 0.95)
    c.cairo_fill(cr)

    pad_x = x + 16.0
    # Card tier title
    _draw_text(
        cp,
        cr,
        pad_x,
        y + 13.0,
        tier.title,
        "DejaVu Sans Bold 10.5",
        (0.78, 0.76, 0.94, 0.96),
    )

    # Primary tok/s figure + unit
    num_w, num_h = _draw_text(
        cp,
        cr,
        pad_x,
        y + 34.0,
        tier.headline,
        f"DejaVu Sans Bold {headline_pt}",
        (1.0, 1.0, 1.0, 1.0),
    )
    _draw_text(
        cp,
        cr,
        pad_x + num_w + 5.0,
        y + 34.0 + max(0, num_h - 19),
        tier.unit,
        "DejaVu Sans Bold 10.5",
        (ar, ag, ab, 0.98),
    )

    # Secondary verified lines (auto-fit to card width to prevent any right-edge clipping)
    max_text_w = w - 30.0
    l1_pt = 9.2
    while l1_pt > 7.4 and _measure_text(cp, cr, tier.line1, f"DejaVu Sans {l1_pt:.1f}")[0] > max_text_w:
        l1_pt -= 0.3
    _draw_text(
        cp,
        cr,
        pad_x,
        y + 72.0,
        tier.line1,
        f"DejaVu Sans {l1_pt:.1f}",
        (0.84, 0.84, 0.94, 0.92),
    )
    l2_pt = 8.8
    while l2_pt > 7.4 and _measure_text(cp, cr, tier.line2, f"DejaVu Sans {l2_pt:.1f}")[0] > max_text_w:
        l2_pt -= 0.3
    _draw_text(
        cp,
        cr,
        pad_x,
        y + 92.0,
        tier.line2,
        f"DejaVu Sans {l2_pt:.1f}",
        (0.66, 0.67, 0.84, 0.88),
    )


def render_banner_bytes(model: BannerModel, backdrop_path: Path | None) -> bytes:
    cp = _CairoPango()
    c = cp.cairo
    surface = c.cairo_image_surface_create(CAIRO_FORMAT_ARGB32, WIDTH, HEIGHT)
    cr = c.cairo_create(surface)

    try:
        _draw_backdrop(cp, cr, backdrop_path)

        # ── Top bar (y = 32..74) ────────────────────────────────────────────
        # Left pill: BASALT NVFP4 · BLACKWELL
        left_label = f"BASALT {model.quant_tag}  ·  BLACKWELL"
        lw, lh = _measure_text(cp, cr, left_label, "DejaVu Sans Bold 10.5")
        left_pill_w = lw + 62.0
        _draw_pill(
            cp,
            cr,
            54.0,
            32.0,
            left_pill_w,
            40.0,
            (0.14, 0.11, 0.34, 0.78),
            (0.56, 0.48, 0.90, 0.42),
        )
        _draw_small_emblem(cp, cr, 78.0, 52.0, 11.5)
        _draw_text(
            cp,
            cr,
            98.0,
            32.0 + (40.0 - lh) / 2.0,
            left_label,
            "DejaVu Sans Bold 10.5",
            (0.92, 0.91, 1.0, 0.96),
        )

        # Right pill: equal collaborator attribution
        collab_font = "DejaVu Sans 10.2"
        cw, ch = _measure_text(cp, cr, model.collaborators, collab_font)
        collab_pill_w = cw + 40.0
        collab_x = WIDTH - 54.0 - collab_pill_w
        _draw_pill(
            cp,
            cr,
            collab_x,
            32.0,
            collab_pill_w,
            40.0,
            (0.11, 0.09, 0.28, 0.76),
            (0.54, 0.46, 0.88, 0.40),
        )
        _draw_text(
            cp,
            cr,
            collab_x + 20.0,
            32.0 + (40.0 - ch) / 2.0,
            model.collaborators,
            collab_font,
            (0.92, 0.92, 1.0, 0.95),
        )

        # ── Hero section (y = 94..274) ──────────────────────────────────────
        _draw_text(
            cp,
            cr,
            54.0,
            94.0,
            model.model_title,
            "DejaVu Sans Bold 44",
            (1.0, 1.0, 1.0, 1.0),
        )

        # Hero metric + glowing violet pill
        hw, hh = _draw_text(
            cp,
            cr,
            54.0,
            168.0,
            model.hero_speed,
            "DejaVu Sans Bold 29",
            (1.0, 1.0, 1.0, 1.0),
        )
        uw, uh = _draw_text(
            cp,
            cr,
            54.0 + hw + 10.0,
            168.0 + max(0, hh - 32),
            "tok/s",
            "DejaVu Sans Bold 22",
            (0.76, 0.66, 1.0, 0.98),
        )

        pill_x = 54.0 + hw + 10.0 + uw + 20.0
        bw, bh = _measure_text(cp, cr, model.hero_badge, "DejaVu Sans Bold 10.5")
        pill_w = bw + 32.0
        pill_h = 34.0
        pill_y = 178.0

        # Soft violet glow behind hero pill
        _rounded_rect(c, cr, pill_x - 3.0, pill_y - 3.0, pill_w + 6.0, pill_h + 6.0, (pill_h + 6.0) / 2.0)
        c.cairo_set_source_rgba(cr, 0.52, 0.34, 0.98, 0.28)
        c.cairo_fill(cr)

        pill_grad = c.cairo_pattern_create_linear(pill_x, pill_y, pill_x + pill_w, pill_y)
        c.cairo_pattern_add_color_stop_rgba(pill_grad, 0.0, 0.36, 0.32, 0.94, 0.95)
        c.cairo_pattern_add_color_stop_rgba(pill_grad, 1.0, 0.54, 0.32, 0.96, 0.95)
        _rounded_rect(c, cr, pill_x, pill_y, pill_w, pill_h, pill_h / 2.0)
        c.cairo_set_source(cr, pill_grad)
        c.cairo_fill(cr)
        c.cairo_pattern_destroy(pill_grad)
        _draw_text(
            cp,
            cr,
            pill_x + 16.0,
            pill_y + (pill_h - bh) / 2.0,
            model.hero_badge,
            "DejaVu Sans Bold 10.5",
            (0.98, 0.98, 1.0, 1.0),
        )

        # Stock-clock / bit-exact greedy parity badge row (y = 232..264)
        sw, sh = _measure_text(cp, cr, model.status_badge, "DejaVu Sans Bold 9.2")
        status_w = sw + 44.0
        _draw_pill(
            cp,
            cr,
            54.0,
            232.0,
            status_w,
            30.0,
            (0.08, 0.20, 0.22, 0.72),
            (0.28, 0.84, 0.68, 0.52),
            line_width=1.1,
        )
        # Emerald verified dot
        c.cairo_arc(cr, 72.0, 247.0, 4.5, 0.0, 2.0 * math.pi)
        c.cairo_set_source_rgba(cr, 0.30, 0.92, 0.72, 1.0)
        c.cairo_fill(cr)
        _draw_text(
            cp,
            cr,
            85.0,
            232.0 + (30.0 - sh) / 2.0,
            model.status_badge,
            "DejaVu Sans Bold 9.2",
            (0.84, 0.98, 0.93, 0.96),
        )

        # ── 5-Tier Blackwell Bento Grid (y = 282..546, X-safe y <= 565) ─────
        grid_x = 54.0
        grid_w = 702.0
        gap = 14.0
        card_h = 124.0

        # Row 1: 3 cards (RTX 5090, RTX PRO 6000, RTX PRO 4500)
        row1_w = (grid_w - 2.0 * gap) / 3.0
        row1_y = 282.0
        for i in range(3):
            cx = grid_x + i * (row1_w + gap)
            _draw_tier_card(cp, cr, cx, row1_y, row1_w, card_h, model.tiers[i], headline_pt=19)

        # Row 2: 2 wider cards (DGX Spark GB10, RTX 5060 Ti 16 GB)
        row2_w = (grid_w - gap) / 2.0
        row2_y = row1_y + card_h + gap
        for j in range(2):
            cx = grid_x + j * (row2_w + gap)
            _draw_tier_card(cp, cr, cx, row2_y, row2_w, card_h, model.tiers[3 + j], headline_pt=19)

        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
            tmp_path = Path(tmp.name)
        try:
            rc = c.cairo_surface_write_to_png(surface, str(tmp_path).encode("utf-8"))
            if rc != 0:
                raise RuntimeError(f"cairo_surface_write_to_png failed with status {rc}")
            return tmp_path.read_bytes()
        finally:
            tmp_path.unlink(missing_ok=True)
    finally:
        c.cairo_destroy(cr)
        c.cairo_surface_destroy(surface)


def _print_summary(model: BannerModel, pin_path: Path) -> None:
    print(f"Source pin: {pin_path}")
    print(f"Model: {model.model_title} ({model.quant_tag})")
    print(f"Collaborators: {model.collaborators}")
    print(f"Hero: {model.hero_speed} tok/s ({model.hero_badge})")
    print(f"Badge: {model.status_badge}")
    for tier in model.tiers:
        print(f"  - {tier.title}: {tier.headline} {tier.unit} | {tier.line1} | {tier.line2}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Deterministically render assets/preview-banner.png from ENGINE_PIN.json."
    )
    parser.add_argument(
        "--pin",
        type=Path,
        default=DEFAULT_PIN,
        help=f"Path to ENGINE_PIN.json (default: {DEFAULT_PIN.name})",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT,
        help=f"Output PNG path (default: assets/{DEFAULT_OUT.name})",
    )
    parser.add_argument(
        "--backdrop",
        type=Path,
        default=DEFAULT_BACKDROP,
        help="Optional 1280x640 backdrop PNG for the right-side 3D crystal artwork.",
    )
    parser.add_argument(
        "--no-backdrop",
        action="store_true",
        help="Render using the pure-Cairo vector crystal fallback without loading a backdrop PNG.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Print parsed numbers and verify --out matches the deterministic render (exit 1 if stale).",
    )
    args = parser.parse_args(argv)

    model = parse_engine_pin(args.pin)
    backdrop = None if args.no_backdrop else args.backdrop
    rendered = render_banner_bytes(model, backdrop)
    rendered_sha = hashlib.sha256(rendered).hexdigest()

    if args.check:
        _print_summary(model, args.pin)
        if not args.out.is_file():
            print(f"CHECK FAILED: {args.out} does not exist.")
            return 1
        existing_sha = hashlib.sha256(args.out.read_bytes()).hexdigest()
        if existing_sha != rendered_sha:
            print(f"CHECK FAILED: {args.out} is out of date.")
            print(f"  existing sha256: {existing_sha}")
            print(f"  expected sha256: {rendered_sha}")
            return 1
        print(f"CHECK OK: {args.out} is up to date (sha256={rendered_sha[:16]}, {len(rendered)} bytes).")
        return 0

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(rendered)
    _print_summary(model, args.pin)
    print(f"Wrote {args.out} ({len(rendered)} bytes, sha256={rendered_sha[:16]})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
