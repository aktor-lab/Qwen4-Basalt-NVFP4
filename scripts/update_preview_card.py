#!/usr/bin/env python3
"""Deterministic Polar Studio preview-banner renderer for Qwen4-35B-A3B NVFP4 on Basalt.

Equal collaborators:
  - Lasse (Maxrio9 / @lasse_ai)
  - Niklas Lenz (Nipale-ai / @niklaslenz_ai)

Renders live verified benchmark numbers from `ENGINE_PIN.json` onto the clean
Polar Studio master artwork (`assets/preview-banner-polar-studio.png`) using
native libcairo + libpangocairo via ctypes (zero third-party Python packages,
zero network calls). Text is set in the vendored OFL Space Grotesk
(`assets/fonts/`), registered with fontconfig at runtime.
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
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Any

WIDTH = 1280
HEIGHT = 640

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PIN = REPO_ROOT / "ENGINE_PIN.json"
DEFAULT_OUT = REPO_ROOT / "assets" / "preview-banner.png"
DEFAULT_BACKDROP = REPO_ROOT / "assets" / "preview-banner-polar-studio.png"

PANGO_ALIGN_LEFT = 0

_PRIVATE_PATTERNS = (
    re.compile(r"\b100\.(?:\d{1,3})\.(?:\d{1,3})\.(?:\d{1,3})\b"),
    re.compile(r"\b192\.168\.(?:\d{1,3})\.(?:\d{1,3})\b"),
    re.compile(r"/(?:home|mnt|Users)/"),
    re.compile(r"\bMaxrio9\b"),
)

# Polar Studio palette (see aktor-lab/.github/brand/BRAND.md)
INK_BLACK = (10, 10, 12)        # #0A0A0C
INK_CHARCOAL = (74, 77, 85)     # #4A4D55
INK_MUTED = (118, 122, 132)     # #767A84
SURFACE_WHITE = (255, 255, 255) # #FFFFFF
HAIRLINE = (209, 211, 217)      # #D1D3D9
SIGNAL_ORANGE = (255, 77, 0)    # #FF4D00

HARDWARE_PILLS = ("PRO 6000", "RTX 5090", "PRO 4500", "16 GB", "DGX SPARK")
COLLAB_LINE = "Lasse (@lasse_ai) · Niklas Lenz (@niklaslenz_ai) · Every number with a receipt"


@dataclass(frozen=True)
class StatCard:
    key: str
    headline: str
    subline: str


@dataclass(frozen=True)
class BannerModel:
    model_title: str
    hero_speed: str
    hero_unit: str
    hero_pill_label: str
    cards: tuple[StatCard, StatCard, StatCard]


def _fmt_1dp(value: Any) -> str:
    return str(Decimal(str(value)).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def _fmt_tok_s(value: float) -> str:
    return f"{value:,.0f}" if value >= 1000 else f"{value:.1f}"


def parse_engine_pin(pin_path: Path) -> BannerModel:
    pin = json.loads(pin_path.read_text(encoding="utf-8"))
    weights = pin.get("weights") or {}
    model_id = str(weights.get("model_id") or "Qwen4-35B-A3B-NVFP4")
    model_title = model_id[: -len("-NVFP4")] if model_id.endswith("-NVFP4") else model_id

    verified = (pin.get("receipts") or {}).get("verified_release") or {}
    required_keys = (
        "rtx5090_32gb",
        "rtxpro6000_96gb",
        "dgx_spark_gb10",
        "rtx5060ti_16gb",
    )
    missing = [k for k in required_keys if k not in verified]
    if missing:
        raise ValueError(f"ENGINE_PIN.json missing verified_release keys: {', '.join(missing)}")

    r5090 = verified["rtx5090_32gb"]
    r6000 = verified["rtxpro6000_96gb"]
    rspark = verified["dgx_spark_gb10"]
    r5060 = verified["rtx5060ti_16gb"]

    # Hero: latest verified lossless greedy (T=0) c=1 8K bundled DF2 prose rate
    # on RTX PRO 6000 (pinned RC5 a012d6df + Pack B-Q6K abb82cb5, stock 600 W, 704/704 exact).
    r6000_rc5 = (r6000.get("rc5_a012d6df_qualify") or {}).get("df2_c1_stream_tok_s") or {}
    r6000_bq6k = (r6000.get("bq6k_default_pack_qualify") or {}).get("c1_df2_stream_tok_s") or {}
    if r6000_rc5.get("prose") is not None:
        hero_val = float(r6000_rc5["prose"])
        hero_pill_label = "PRO 6000 · prose greedy 8K"
    elif r6000_bq6k.get("prose") is not None:
        hero_val = float(r6000_bq6k["prose"])
        hero_pill_label = "PRO 6000 · prose greedy 8K"
    else:
        hero_val = float(
            r5090.get("c1_8k_dflash2_direct_int8_tok_s")
            or r5090.get("c1_8k_dflash2_ram_int8_tok_s")
            or r5090["c1_8k_dflash2_tok_s"]
        )
        hero_pill_label = "RTX 5090 · DFlash2 HTTP 8K"
    hero_speed = f"{hero_val:.1f}"

    # Card 1: RTX 5090 pinned 63b439c9 on Pack B-Q6K (abb82cb5)
    r5090_bq6k = (r5090.get("bq6k_63b439c9_qualify") or {}).get("df2_c1_stream_tok_s") or {}
    r5090_rc3 = (r5090.get("rc3_vs_d3ddafb4") or {}).get("dflash2_c1_stream_tok_s") or {}
    if r5090_bq6k.get("prose") is not None:
        card1 = StatCard(
            key="rtx5090_32gb",
            headline=f"{_fmt_1dp(r5090_bq6k['prose'])} tok/s",
            subline="RTX 5090 · prose greedy 8K",
        )
    elif r5090_rc3.get("conv") is not None:
        conv_val = r5090_rc3["conv"]
        r5090_conv = float(conv_val[-1] if isinstance(conv_val, (list, tuple)) else conv_val)
        card1 = StatCard(
            key="rtx5090_32gb",
            headline=f"{r5090_conv:.1f} tok/s",
            subline="RTX 5090 · conv greedy 8K",
        )
    else:
        r6000_c64 = float(r6000["c64_8k_decode_tok_s"])
        card1 = StatCard(
            key="rtxpro6000_96gb",
            headline=f"{_fmt_tok_s(r6000_c64)} tok/s",
            subline="PRO 6000 · c=64 decode",
        )

    # Card 2: 16 GB pinned ea100a1e + ac2ea854 repin server-side c=1 8K DF2 generation rate
    r5060_repin = r5060.get("repin_ea100a1e_c1_server_gen_tok_s") or {}
    if r5060_repin.get("prose") is not None and r5060_repin.get("code") is not None:
        card2 = StatCard(
            key="rtx5060ti_16gb",
            headline=f"{float(r5060_repin['prose']):.1f} / {float(r5060_repin['code']):.1f}",
            subline="16 GB · prose / code gen",
        )
    else:
        r5060_wl = r5060.get("c1_8k_dflash2_decode_by_workload_tok_s") or {}
        card2 = StatCard(
            key="rtx5060ti_16gb",
            headline=f"{float(r5060_wl['prose']):.1f} / {float(r5060_wl['code']):.1f}",
            subline="16 GB · prose / code gen",
        )

    # Card 3: DGX Spark GB10 pinned RC5 48f559942 + Pack B-Q6K bundled DF2 c=1 8K greedy T=0
    spark_rc5 = (rspark.get("rc5_48f559942_qualify") or {}).get("c1_stream_tok_s") or {}
    spark_rc4 = (rspark.get("rc4_7847797f0_qualify") or {}).get("c1_stream_tok_s") or {}
    spark_bq6k = (rspark.get("bq6k_bundled_df2_verify") or {}).get("c1_stream_tok_s") or {}
    if spark_rc5.get("prose") is not None and spark_rc5.get("code") is not None:
        spark_c1 = spark_rc5
    elif spark_rc4.get("prose") is not None and spark_rc4.get("code") is not None:
        spark_c1 = spark_rc4
    else:
        spark_c1 = spark_bq6k
    if spark_c1.get("prose") is not None and spark_c1.get("code") is not None:
        card3 = StatCard(
            key="dgx_spark_gb10",
            headline=f"{_fmt_1dp(spark_c1['prose'])} / {_fmt_1dp(spark_c1['code'])}",
            subline="DGX Spark · prose / code",
        )
    else:
        spark_solo = float(rspark.get("c1_8k_dflash2_solo_tok_s") or rspark["c1_8k_dflash2_tok_s"])
        card3 = StatCard(
            key="dgx_spark_gb10",
            headline=f"{spark_solo:.1f} tok/s",
            subline="DGX Spark · greedy 8K",
        )

    model = BannerModel(
        model_title=model_title,
        hero_speed=hero_speed,
        hero_unit="tok/s",
        hero_pill_label=hero_pill_label,
        cards=(card1, card2, card3),
    )
    _validate_public_clean(model)
    return model


def _validate_public_clean(model: BannerModel) -> None:
    fields = [
        model.model_title,
        model.hero_speed,
        model.hero_unit,
        model.hero_pill_label,
        COLLAB_LINE,
        *HARDWARE_PILLS,
    ]
    for card in model.cards:
        fields.extend([card.headline, card.subline])
    joined = "\n".join(fields)
    for pat in _PRIVATE_PATTERNS:
        m = pat.search(joined)
        if m:
            raise ValueError(f"Refusing to render private/disallowed string into public card: {m.group(0)!r}")


@dataclass(frozen=True)
class TextStyle:
    weight: str
    px: float
    tracking: float

    def font_desc(self, scale: float = 1.0) -> str:
        return f"{FONT_FAMILY} {self.weight} {self.px * scale:.2f}px"


FONT_FAMILY = "Space Grotesk"
FONT_DIR = REPO_ROOT / "assets" / "fonts"
FONT_FILES = (
    "SpaceGrotesk-Regular.ttf",
    "SpaceGrotesk-Medium.ttf",
    "SpaceGrotesk-Bold.ttf",
)

EYEBROW_STYLE = TextStyle("Bold", 15.0, 2.1)
TITLE_STYLE = TextStyle("Bold", 62.0, -1.6)
HERO_NUM_STYLE = TextStyle("Bold", 54.0, -1.2)
HERO_UNIT_STYLE = TextStyle("Medium", 36.0, -0.4)
HERO_PILL_STYLE = TextStyle("Bold", 14.5, 0.9)
CARD_LABEL_STYLE = TextStyle("Bold", 11.5, 1.4)
CARD_HEAD_STYLE = TextStyle("Bold", 26.5, -0.4)
CARD_SUB_STYLE = TextStyle("Medium", 13.5, 0.1)
HW_PILL_STYLE = TextStyle("Bold", 12.5, 1.1)
CREDIT_STYLE = TextStyle("Medium", 13.5, 0.15)


class _PangoRectangle(ctypes.Structure):
    _fields_ = [
        ("x", ctypes.c_int),
        ("y", ctypes.c_int),
        ("width", ctypes.c_int),
        ("height", ctypes.c_int),
    ]


class _CairoPango:
    def __init__(self) -> None:
        cairo_lib = ctypes.util.find_library("cairo")
        pango_lib = ctypes.util.find_library("pango-1.0")
        pangocairo_lib = ctypes.util.find_library("pangocairo-1.0")
        gobject_lib = ctypes.util.find_library("gobject-2.0")
        fc_lib = ctypes.util.find_library("fontconfig")
        if not all((cairo_lib, pango_lib, pangocairo_lib, gobject_lib, fc_lib)):
            raise RuntimeError("Missing native Cairo/Pango/fontconfig shared libraries")

        self.cairo = ctypes.CDLL(cairo_lib)
        self.pango = ctypes.CDLL(pango_lib)
        self.pangocairo = ctypes.CDLL(pangocairo_lib)
        self.gobject = ctypes.CDLL(gobject_lib)
        self.fc = ctypes.CDLL(fc_lib)
        self._bind()
        self._load_fonts()
        self.font_options = self.cairo.cairo_font_options_create()
        self.cairo.cairo_font_options_set_antialias(self.font_options, 2)  # GRAY
        self.cairo.cairo_font_options_set_hint_style(self.font_options, 1)  # NONE
        self.cairo.cairo_font_options_set_hint_metrics(self.font_options, 1)  # OFF

    def _bind(self) -> None:
        c = self.cairo
        p = self.pango
        pc = self.pangocairo
        g = self.gobject
        f = self.fc
        vp = ctypes.c_void_p
        d = ctypes.c_double
        i = ctypes.c_int

        f.FcConfigGetCurrent.restype = vp
        f.FcConfigAppFontAddFile.argtypes = [vp, ctypes.c_char_p]
        f.FcConfigAppFontAddFile.restype = i

        c.cairo_image_surface_create_from_png.argtypes = [ctypes.c_char_p]
        c.cairo_image_surface_create_from_png.restype = vp
        c.cairo_surface_status.argtypes = [vp]
        c.cairo_surface_status.restype = i
        c.cairo_image_surface_get_width.argtypes = [vp]
        c.cairo_image_surface_get_width.restype = i
        c.cairo_image_surface_get_height.argtypes = [vp]
        c.cairo_image_surface_get_height.restype = i
        c.cairo_surface_destroy.argtypes = [vp]
        c.cairo_surface_write_to_png.argtypes = [vp, ctypes.c_char_p]
        c.cairo_surface_write_to_png.restype = i

        c.cairo_create.argtypes = [vp]
        c.cairo_create.restype = vp
        c.cairo_destroy.argtypes = [vp]
        c.cairo_save.argtypes = [vp]
        c.cairo_restore.argtypes = [vp]
        c.cairo_set_source_rgba.argtypes = [vp, d, d, d, d]
        c.cairo_set_line_width.argtypes = [vp, d]
        c.cairo_move_to.argtypes = [vp, d, d]
        c.cairo_line_to.argtypes = [vp, d, d]
        c.cairo_rectangle.argtypes = [vp, d, d, d, d]
        c.cairo_new_sub_path.argtypes = [vp]
        c.cairo_arc.argtypes = [vp, d, d, d, d, d]
        c.cairo_close_path.argtypes = [vp]
        c.cairo_fill.argtypes = [vp]
        c.cairo_fill_preserve.argtypes = [vp]
        c.cairo_stroke.argtypes = [vp]
        c.cairo_new_path.argtypes = [vp]
        c.cairo_font_options_create.restype = vp
        c.cairo_font_options_set_antialias.argtypes = [vp, i]
        c.cairo_font_options_set_hint_style.argtypes = [vp, i]
        c.cairo_font_options_set_hint_metrics.argtypes = [vp, i]

        pc.pango_cairo_create_layout.argtypes = [vp]
        pc.pango_cairo_create_layout.restype = vp
        pc.pango_cairo_show_layout.argtypes = [vp, vp]
        pc.pango_cairo_context_set_font_options.argtypes = [vp, vp]

        p.pango_layout_get_context.argtypes = [vp]
        p.pango_layout_get_context.restype = vp
        p.pango_layout_context_changed.argtypes = [vp]
        p.pango_font_description_from_string.argtypes = [ctypes.c_char_p]
        p.pango_font_description_from_string.restype = vp
        p.pango_font_description_free.argtypes = [vp]
        p.pango_layout_set_font_description.argtypes = [vp, vp]
        p.pango_layout_set_text.argtypes = [vp, ctypes.c_char_p, i]
        p.pango_layout_set_alignment.argtypes = [vp, i]
        p.pango_layout_get_extents.argtypes = [
            vp,
            ctypes.POINTER(_PangoRectangle),
            ctypes.POINTER(_PangoRectangle),
        ]
        p.pango_layout_get_baseline.argtypes = [vp]
        p.pango_layout_get_baseline.restype = i
        p.pango_attr_list_new.restype = vp
        p.pango_attr_list_insert.argtypes = [vp, vp]
        p.pango_attr_list_unref.argtypes = [vp]
        p.pango_attr_letter_spacing_new.argtypes = [i]
        p.pango_attr_letter_spacing_new.restype = vp
        p.pango_layout_set_attributes.argtypes = [vp, vp]
        g.g_object_unref.argtypes = [vp]

    def _load_fonts(self) -> None:
        cfg = self.fc.FcConfigGetCurrent()
        for fname in FONT_FILES:
            fpath = FONT_DIR / fname
            if not fpath.is_file():
                raise FileNotFoundError(f"Vendored font missing: {fpath}")
            if not self.fc.FcConfigAppFontAddFile(cfg, str(fpath).encode("utf-8")):
                raise RuntimeError(f"fontconfig failed to register {fpath}")

    def layout(self, cr: int, text: str, style: TextStyle) -> int:
        lay = self.pangocairo.pango_cairo_create_layout(cr)
        ctx = self.pango.pango_layout_get_context(lay)
        self.pangocairo.pango_cairo_context_set_font_options(ctx, self.font_options)
        self.pango.pango_layout_context_changed(lay)
        desc = self.pango.pango_font_description_from_string(style.font_desc().encode("utf-8"))
        self.pango.pango_layout_set_font_description(lay, desc)
        self.pango.pango_font_description_free(desc)
        self.pango.pango_layout_set_alignment(lay, PANGO_ALIGN_LEFT)
        if style.tracking != 0.0:
            attrs = self.pango.pango_attr_list_new()
            attr = self.pango.pango_attr_letter_spacing_new(int(round(style.tracking * 1024)))
            self.pango.pango_attr_list_insert(attrs, attr)
            self.pango.pango_layout_set_attributes(lay, attrs)
            self.pango.pango_attr_list_unref(attrs)
        encoded = text.encode("utf-8")
        self.pango.pango_layout_set_text(lay, encoded, len(encoded))
        return lay


@dataclass(frozen=True)
class _Ink:
    ink_x: float
    ink_y: float
    ink_w: float
    ink_h: float
    log_w: float
    baseline: float


def _extents(cp: _CairoPango, lay: int) -> _Ink:
    ink = _PangoRectangle()
    log = _PangoRectangle()
    cp.pango.pango_layout_get_extents(lay, ctypes.byref(ink), ctypes.byref(log))
    base = cp.pango.pango_layout_get_baseline(lay)
    return _Ink(
        ink.x / 1024.0,
        ink.y / 1024.0,
        ink.width / 1024.0,
        ink.height / 1024.0,
        log.width / 1024.0,
        base / 1024.0,
    )


def _rgb(color: tuple[int, int, int]) -> tuple[float, float, float]:
    return (color[0] / 255.0, color[1] / 255.0, color[2] / 255.0)


def _round_rect(c: Any, cr: int, x: float, y: float, w: float, h: float, r: float) -> None:
    r = min(r, w / 2.0, h / 2.0)
    c.cairo_new_path(cr)
    c.cairo_new_sub_path(cr)
    c.cairo_arc(cr, x + w - r, y + r, r, -math.pi / 2.0, 0.0)
    c.cairo_arc(cr, x + w - r, y + h - r, r, 0.0, math.pi / 2.0)
    c.cairo_arc(cr, x + r, y + h - r, r, math.pi / 2.0, math.pi)
    c.cairo_arc(cr, x + r, y + r, r, math.pi, 3.0 * math.pi / 2.0)
    c.cairo_close_path(cr)


def _draw_text(
    cp: _CairoPango,
    cr: int,
    text: str,
    style: TextStyle,
    ink_left: float,
    baseline_y: float,
    rgb: tuple[int, int, int],
    max_w: float | None = None,
) -> _Ink:
    if max_w is not None:
        style = _fit_style(cp, cr, text, style, max_w)
    lay = cp.layout(cr, text, style)
    e = _extents(cp, lay)
    ox = ink_left - e.ink_x
    oy = baseline_y - e.baseline
    c = cp.cairo
    c.cairo_save(cr)
    c.cairo_set_source_rgba(cr, *_rgb(rgb), 1.0)
    c.cairo_move_to(cr, ox, oy)
    cp.pangocairo.pango_cairo_show_layout(cr, lay)
    c.cairo_restore(cr)
    cp.gobject.g_object_unref(lay)
    return e


def _fit_style(cp: _CairoPango, cr: int, text: str, style: TextStyle, max_w: float) -> TextStyle:
    scale = 1.0
    while scale > 0.72:
        trial = TextStyle(style.weight, style.px * scale, style.tracking)
        lay = cp.layout(cr, text, trial)
        w = _extents(cp, lay).ink_w
        cp.gobject.g_object_unref(lay)
        if w <= max_w:
            return trial
        scale -= 0.02
    return TextStyle(style.weight, style.px * 0.72, style.tracking)


def _measure(cp: _CairoPango, cr: int, text: str, style: TextStyle) -> _Ink:
    lay = cp.layout(cr, text, style)
    e = _extents(cp, lay)
    cp.gobject.g_object_unref(lay)
    return e


def draw_polar_studio_layer(cp: _CairoPango, cr: int, model: BannerModel) -> None:
    c = cp.cairo
    x_left = 58.0

    # 1. Eyebrow with Signal Orange square indicator
    c.cairo_save(cr)
    c.cairo_set_source_rgba(cr, *_rgb(SIGNAL_ORANGE), 1.0)
    c.cairo_rectangle(cr, x_left, 56.0, 12.0, 12.0)
    c.cairo_fill(cr)
    c.cairo_restore(cr)
    _draw_text(
        cp,
        cr,
        "AKTOR LAB // BASALT NVFP4 · BLACKWELL",
        EYEBROW_STYLE,
        x_left + 22.0,
        68.0,
        INK_CHARCOAL,
    )

    # 2. Primary Model Headline
    _draw_text(cp, cr, model.model_title, TITLE_STYLE, x_left, 148.0, INK_BLACK, max_w=620.0)

    # 3. Hero Speed Figure + Signal Orange Pill Badge
    e_num = _draw_text(cp, cr, model.hero_speed, HERO_NUM_STYLE, x_left, 224.0, INK_BLACK)
    unit_x = x_left + e_num.ink_w + 10.0
    e_unit = _draw_text(cp, cr, model.hero_unit, HERO_UNIT_STYLE, unit_x, 224.0, INK_CHARCOAL)

    pill_x = unit_x + e_unit.ink_w + 22.0
    pill_h = 34.0
    pill_y = 194.0
    pill_txt_e = _measure(cp, cr, model.hero_pill_label, HERO_PILL_STYLE)
    pill_w = pill_txt_e.ink_w + 28.0
    if pill_x + pill_w > 690.0:
        pill_w = max(140.0, 690.0 - pill_x)

    c.cairo_save(cr)
    _round_rect(c, cr, pill_x, pill_y, pill_w, pill_h, 17.0)
    c.cairo_set_source_rgba(cr, *_rgb(SIGNAL_ORANGE), 1.0)
    c.cairo_fill(cr)
    c.cairo_restore(cr)

    fit_pill = _fit_style(cp, cr, model.hero_pill_label, HERO_PILL_STYLE, pill_w - 22.0)
    e_pl = _measure(cp, cr, model.hero_pill_label, fit_pill)
    _draw_text(
        cp,
        cr,
        model.hero_pill_label,
        fit_pill,
        pill_x + (pill_w - e_pl.ink_w) / 2.0,
        pill_y + 22.5,
        SURFACE_WHITE,
    )

    # Subtle 1px Swiss hairline divider
    c.cairo_save(cr)
    c.cairo_set_source_rgba(cr, *_rgb(HAIRLINE), 0.95)
    c.cairo_set_line_width(cr, 1.0)
    c.cairo_move_to(cr, x_left, 258.0)
    c.cairo_line_to(cr, 680.0, 258.0)
    c.cairo_stroke(cr)
    c.cairo_restore(cr)

    # 4. Three Swiss Polar Studio Telemetry Cards
    card_w = 198.0
    card_h = 116.0
    card_gap = 14.0
    card_y = 282.0
    card_indices = ("01 // 32 GB", "02 // 16 GB", "03 // SM_121")

    for idx, card in enumerate(model.cards):
        cx = x_left + idx * (card_w + card_gap)
        c.cairo_save(cr)
        _round_rect(c, cr, cx, card_y, card_w, card_h, 10.0)
        c.cairo_set_source_rgba(cr, *_rgb(SURFACE_WHITE), 0.92)
        c.cairo_fill_preserve(cr)
        c.cairo_set_source_rgba(cr, *_rgb(HAIRLINE), 1.0)
        c.cairo_set_line_width(cr, 1.0)
        c.cairo_stroke(cr)
        # Top-left precision tick bar
        c.cairo_set_source_rgba(cr, *_rgb(INK_BLACK), 1.0)
        c.cairo_rectangle(cr, cx + 16.0, card_y, 26.0, 2.5)
        c.cairo_fill(cr)
        c.cairo_restore(cr)

        _draw_text(cp, cr, card_indices[idx], CARD_LABEL_STYLE, cx + 16.0, card_y + 26.0, INK_MUTED)
        _draw_text(
            cp,
            cr,
            card.headline,
            CARD_HEAD_STYLE,
            cx + 16.0,
            card_y + 68.0,
            INK_BLACK,
            max_w=card_w - 30.0,
        )
        _draw_text(
            cp,
            cr,
            card.subline,
            CARD_SUB_STYLE,
            cx + 16.0,
            card_y + 96.0,
            INK_CHARCOAL,
            max_w=card_w - 30.0,
        )

    # 5. Hardware Tier Pills (strictly above X-safe bottom clearance y <= 548)
    px = x_left
    py = 426.0
    ph = 32.0
    for i_p, label in enumerate(HARDWARE_PILLS):
        e_hw = _measure(cp, cr, label, HW_PILL_STYLE)
        pw = e_hw.ink_w + 26.0
        c.cairo_save(cr)
        _round_rect(c, cr, px, py, pw, ph, 16.0)
        if i_p == 0:
            c.cairo_set_source_rgba(cr, *_rgb(INK_BLACK), 1.0)
            c.cairo_fill(cr)
            txt_rgb = SURFACE_WHITE
        else:
            c.cairo_set_source_rgba(cr, *_rgb(SURFACE_WHITE), 0.90)
            c.cairo_fill_preserve(cr)
            c.cairo_set_source_rgba(cr, *_rgb(HAIRLINE), 1.0)
            c.cairo_set_line_width(cr, 1.0)
            c.cairo_stroke(cr)
            txt_rgb = INK_BLACK
        c.cairo_restore(cr)
        _draw_text(cp, cr, label, HW_PILL_STYLE, px + (pw - e_hw.ink_w) / 2.0, py + 21.0, txt_rgb)
        px += pw + 10.0

    # 6. Collaborator & Receipt Credit Line (ends at y ~ 505, well inside X-safe zone)
    _draw_text(cp, cr, COLLAB_LINE, CREDIT_STYLE, x_left, 502.0, INK_MUTED, max_w=640.0)


def render_banner_bytes(model: BannerModel, backdrop_path: Path | None) -> bytes:
    source_path = backdrop_path or DEFAULT_BACKDROP
    if not source_path.is_file():
        raise FileNotFoundError(f"Master Polar Studio backdrop not found: {source_path}")

    cp = _CairoPango()
    c = cp.cairo

    surface = c.cairo_image_surface_create_from_png(str(source_path).encode("utf-8"))
    if c.cairo_surface_status(surface) != 0:
        c.cairo_surface_destroy(surface)
        raise RuntimeError(f"Failed to load PNG backdrop: {source_path}")

    w = c.cairo_image_surface_get_width(surface)
    h = c.cairo_image_surface_get_height(surface)
    if (w, h) != (WIDTH, HEIGHT):
        c.cairo_surface_destroy(surface)
        raise ValueError(f"Expected {WIDTH}x{HEIGHT} backdrop, got {w}x{h}")

    cr = c.cairo_create(surface)
    try:
        draw_polar_studio_layer(cp, cr, model)

        with tempfile.NamedTemporaryFile(suffix=".png", delete=False, dir=DEFAULT_OUT.parent) as tmp:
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
    print(f"Model: {model.model_title}")
    print(f"Hero: {model.hero_speed} {model.hero_unit} ({model.hero_pill_label})")
    for card in model.cards:
        print(f"  - {card.key}: {card.headline} | {card.subline}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Deterministically update assets/preview-banner.png from ENGINE_PIN.json (Polar Studio layout)."
    )
    parser.add_argument("--pin", type=Path, default=DEFAULT_PIN, help=f"Path to ENGINE_PIN.json (default: {DEFAULT_PIN.name})")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help=f"Output PNG path (default: assets/{DEFAULT_OUT.name})")
    parser.add_argument("--backdrop", type=Path, default=DEFAULT_BACKDROP, help=f"Master 1280x640 Polar Studio PNG backdrop (default: assets/{DEFAULT_BACKDROP.name}).")
    parser.add_argument("--check", action="store_true", help="Print parsed numbers and verify --out matches the deterministic render (exit 1 if stale).")
    args = parser.parse_args(argv)

    model = parse_engine_pin(args.pin)
    rendered = render_banner_bytes(model, args.backdrop)
    rendered_sha = hashlib.sha256(rendered).hexdigest()

    if args.check:
        _print_summary(model, args.pin)
        if not args.out.is_file():
            print(f"CHECK FAILED: {args.out} does not exist.")
            return 1
        existing_sha = hashlib.sha256(args.out.read_bytes()).hexdigest()
        if existing_sha != rendered_sha:
            print(f"CHECK FAILED: {args.out} is out of date.")
            return 1
        print(f"CHECK OK: {args.out} is up to date (sha256={rendered_sha[:16]}, {len(rendered)} bytes).")
        return 0

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(rendered)
    _print_summary(model, args.pin)
    print(f"Wrote {args.out} ({len(rendered)} bytes, sha256={rendered_sha[:16]})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
