#!/usr/bin/env python3
"""Deterministic pixel-faithful preview-banner updater for Qwen4-35B-A3B NVFP4 on Basalt.

Equal collaborators:
  - Lasse (Maxrio9 / @lasse_ai)
  - Niklas Lenz (Nipale-ai / @niklaslenz_ai)

Preserves the original Ultraviolet 3-card + 5-pill master artwork
(`assets/preview-banner-cat-b-ultraviolet.png`) pixel-for-pixel in all static
regions (header pills, title, glowing hero pill border/glow, 3D Qwen crystal,
card borders, and bottom 5 hardware pills), and updates only the live benchmark
numbers and the hero pill label from `ENGINE_PIN.json` using native libcairo + libpangocairo via ctypes (zero
third-party Python packages, zero network calls). Text is set in the vendored
OFL Space Grotesk (`assets/fonts/`), registered with fontconfig at runtime.
"""

from __future__ import annotations

import argparse
import ctypes
import ctypes.util
import hashlib
import json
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
DEFAULT_BACKDROP = REPO_ROOT / "assets" / "preview-banner-cat-b-ultraviolet.png"

CAIRO_FORMAT_ARGB32 = 0
PANGO_ALIGN_LEFT = 0

_PRIVATE_PATTERNS = (
    re.compile(r"\b100\.(?:\d{1,3})\.(?:\d{1,3})\.(?:\d{1,3})\b"),
    re.compile(r"\b192\.168\.(?:\d{1,3})\.(?:\d{1,3})\b"),
    re.compile(r"/(?:home|mnt|Users)/"),
    re.compile(r"\bMaxrio9\b"),
)

# Exact card bounding boxes measured from preview-banner-cat-b-ultraviolet.png
_CARD_BOXES: tuple[tuple[int, int, int, int], ...] = (
    (65, 337, 273, 462),
    (286, 337, 495, 462),
    (508, 337, 716, 462),
)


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


def _max_num(value: Any) -> float:
    if isinstance(value, (list, tuple)) and value:
        return max(float(v) for v in value)
    return float(value)


def _fmt_1dp(value: Any) -> str:
    return str(Decimal(str(value)).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def _fmt_tok_s(value: float) -> str:
    # 4+ digit rates drop the decimal and use a thousands separator ("1,155") so the
    # card headline keeps the same glyph count, and Space Grotesk size, as "712.3".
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
        hero_pill_label = MASTER_PILL_LABEL
    hero_speed = f"{hero_val:.1f}"

    # Card 1: RTX 5090 pinned 63b439c9 on Pack B-Q6K (abb82cb5), 450 W, greedy T=0,
    # 896/896 wire + 12/12 HTTP exact (prose c=1); falls back to RC3 96d5198d conv on 85d2c8607e.
    r5090_bq6k = (r5090.get("bq6k_63b439c9_qualify") or {}).get("df2_c1_stream_tok_s") or {}
    r5090_rc3 = (r5090.get("rc3_vs_d3ddafb4") or {}).get("dflash2_c1_stream_tok_s") or {}
    if r5090_bq6k.get("prose") is not None:
        card1 = StatCard(
            key="rtx5090_32gb",
            headline=f"{_fmt_1dp(r5090_bq6k['prose'])} tok/s",
            subline="5090 · prose greedy 8K",
        )
    elif r5090_rc3.get("conv") is not None:
        conv_val = r5090_rc3["conv"]
        r5090_conv = float(conv_val[-1] if isinstance(conv_val, (list, tuple)) else conv_val)
        card1 = StatCard(
            key="rtx5090_32gb",
            headline=f"{r5090_conv:.1f} tok/s",
            subline="5090 · conv greedy 8K",
        )
    else:
        r6000_c64 = float(r6000["c64_8k_decode_tok_s"])
        card1 = StatCard(
            key="rtxpro6000_96gb",
            headline=f"{_fmt_tok_s(r6000_c64)} tok/s",
            subline="PRO 6000 · c=64 decode",
        )

    # Card 2: 16 GB pinned ea100a1e + ac2ea854 repin server-side c=1 8K DF2 generation
    # rate (prose / code, greedy T=0, 180 W, 48/48 identical).
    r5060_repin = r5060.get("repin_ea100a1e_c1_server_gen_tok_s") or {}
    if r5060_repin.get("prose") is not None and r5060_repin.get("code") is not None:
        card2 = StatCard(
            key="rtx5060ti_16gb",
            headline=f"{float(r5060_repin['prose']):.1f} / {float(r5060_repin['code']):.1f}",
            subline="16 GB · prose/code greedy",
        )
    else:
        r5060_wl = r5060.get("c1_8k_dflash2_decode_by_workload_tok_s") or {}
        card2 = StatCard(
            key="rtx5060ti_16gb",
            headline=f"{float(r5060_wl['prose']):.1f} / {float(r5060_wl['code']):.1f}",
            subline="16 GB · prose/code greedy",
        )

    # Card 3: DGX Spark GB10 pinned RC5 48f559942 + Pack B-Q6K bundled DF2 c=1 8K greedy T=0
    # (prose / code, 2,200 MHz GPU clock limit, 576/576 exact parity); fallback to RC4 / B-Q6K verify.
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
            subline="Spark · prose/code greedy",
        )
    else:
        spark_solo = float(rspark.get("c1_8k_dflash2_solo_tok_s") or rspark["c1_8k_dflash2_tok_s"])
        card3 = StatCard(
            key="dgx_spark_gb10",
            headline=f"{spark_solo:.1f} tok/s",
            subline="Spark · greedy 8K",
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
    """A Space Grotesk text style calibrated against the original master artwork."""

    weight: str  # Pango weight word, e.g. "Bold", "Medium", "Regular"
    px: float  # absolute pixel size
    tracking: float  # extra letter-spacing in px (Pango letter_spacing attr)

    def font_desc(self, scale: float = 1.0) -> str:
        return f"{FONT_FAMILY} {self.weight} {self.px * scale:.2f}px"


FONT_FAMILY = "Space Grotesk"
FONT_DIR = REPO_ROOT / "assets" / "fonts"
FONT_FILES = (
    "SpaceGrotesk-Regular.ttf",
    "SpaceGrotesk-Medium.ttf",
    "SpaceGrotesk-Bold.ttf",
)

# Styles calibrated by minimising per-pixel error against the original strings
# ("428.6 tok/s", "478 tok/s", "PRO 6000 · c=8 agg", ...) in the master PNG.
HERO_STYLE = TextStyle("Bold", 60.5, -0.7)
CARD_HEAD_STYLE = TextStyle("Bold", 30.75, -0.1)
CARD_SUB_STYLE = TextStyle("Medium", 16.25, 0.2)
# The master pill label is set in a monospace face; Space Grotesk Bold with wide
# tracking matches its cap height (237..248 px), ink coverage and 258 px ink
# width ("RTX 5090 · DFlash2 HTTP 8K") when re-rendered.
PILL_STYLE = TextStyle("Bold", 16.25, 1.75)

# Colours sampled from fully-covered glyph pixels of the master PNG.
# The whole hero line ("<num> tok/s") carries one horizontal white -> lavender
# -> violet gradient across its ink box. Stops are a quadratic fit (mean abs
# residual < 2/255) to the brightest pixel of every column of "428.6 tok/s".
HERO_GRAD_STOPS: tuple[tuple[float, tuple[int, int, int]], ...] = (
    (0.0, (253, 252, 255)),
    (0.2, (244, 242, 255)),
    (0.4, (232, 227, 255)),
    (0.6, (216, 206, 254)),
    (0.8, (197, 180, 254)),
    (1.0, (174, 149, 253)),
)
CARD_HEAD_RGB = (255, 255, 255)
CARD_SUB_RGB = (228, 221, 255)
PILL_RGB = (255, 255, 255)

# Ink geometry of the master artwork.
HERO_INK_LEFT = 66.5
HERO_BASELINE = 264.5
HERO_MAX_RIGHT = 390.0  # keep clear of the glowing hero pill at x=405
CARD_INK_INSET = 16.0
CARD_INK_RIGHT_INSET = 12.0  # card 3 subline in the master ends 16 px from the border
CARD_HEAD_BASELINE = 395.5
CARD_SUB_BASELINE = 426.0

# Text areas that are erased and rebuilt with a Coons-patch fill from their borders.
HERO_CLEAR_BOX = (61, 214, 396, 280)
# Glowing hero pill: body spans x 405..696, y 224..263 (radius ~20 px); the old
# label ink spans x 422..679, y 237..249. The clear box sits wholly inside the
# flat pill body, so its Coons patch samples only the pill's own violet
# gradient and the border, rounded caps and outer glow stay untouched.
PILL_CLEAR_BOX = (416, 232, 686, 254)
PILL_CENTER_X = 550.5
# Label already rendered pixel-perfect in the master backdrop pill.
MASTER_PILL_LABEL = "RTX 5090 · DFlash2 HTTP 8K"
PILL_BASELINE = 249.0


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
            raise RuntimeError(
                "Missing native Cairo/Pango/fontconfig shared libraries "
                f"(cairo={cairo_lib}, pango={pango_lib}, pangocairo={pangocairo_lib}, "
                f"gobject={gobject_lib}, fontconfig={fc_lib})"
            )

        self.cairo = ctypes.CDLL(cairo_lib)
        self.pango = ctypes.CDLL(pango_lib)
        self.pangocairo = ctypes.CDLL(pangocairo_lib)
        self.gobject = ctypes.CDLL(gobject_lib)
        self.fc = ctypes.CDLL(fc_lib)
        self._bind()
        self._load_fonts()
        self.font_options = self.cairo.cairo_font_options_create()
        # Unhinted grayscale AA with fractional metrics: matches the smooth
        # browser-style rasterisation of the master artwork and keeps the
        # output independent of host fontconfig hinting preferences.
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
        c.cairo_image_surface_get_stride.argtypes = [vp]
        c.cairo_image_surface_get_stride.restype = i
        c.cairo_image_surface_get_data.argtypes = [vp]
        c.cairo_image_surface_get_data.restype = vp
        c.cairo_surface_flush.argtypes = [vp]
        c.cairo_surface_mark_dirty.argtypes = [vp]
        c.cairo_surface_destroy.argtypes = [vp]
        c.cairo_surface_write_to_png.argtypes = [vp, ctypes.c_char_p]
        c.cairo_surface_write_to_png.restype = i

        c.cairo_create.argtypes = [vp]
        c.cairo_create.restype = vp
        c.cairo_destroy.argtypes = [vp]
        c.cairo_save.argtypes = [vp]
        c.cairo_restore.argtypes = [vp]
        c.cairo_set_source_rgba.argtypes = [vp, d, d, d, d]
        c.cairo_set_source.argtypes = [vp, vp]
        c.cairo_move_to.argtypes = [vp, d, d]
        c.cairo_pattern_create_linear.argtypes = [d, d, d, d]
        c.cairo_pattern_create_linear.restype = vp
        c.cairo_pattern_add_color_stop_rgb.argtypes = [vp, d, d, d, d]
        c.cairo_pattern_destroy.argtypes = [vp]
        c.cairo_font_options_create.restype = vp
        c.cairo_font_options_destroy.argtypes = [vp]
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
        p.pango_layout_get_pixel_extents.argtypes = [
            vp,
            ctypes.POINTER(_PangoRectangle),
            ctypes.POINTER(_PangoRectangle),
        ]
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
        p.pango_layout_get_unknown_glyphs_count.argtypes = [vp]
        p.pango_layout_get_unknown_glyphs_count.restype = i
        p.pango_font_family_get_name.argtypes = [vp]
        p.pango_font_family_get_name.restype = ctypes.c_char_p
        p.pango_font_map_list_families.argtypes = [
            vp,
            ctypes.POINTER(ctypes.POINTER(vp)),
            ctypes.POINTER(i),
        ]
        pc.pango_cairo_font_map_get_default.restype = vp

        g.g_object_unref.argtypes = [vp]
        g.g_free = getattr(g, "g_free", None) or ctypes.CDLL(ctypes.util.find_library("glib-2.0")).g_free
        g.g_free.argtypes = [vp]

    def _load_fonts(self) -> None:
        """Register the vendored OFL Space Grotesk files with fontconfig (no system install)."""
        config = self.fc.FcConfigGetCurrent()
        for name in FONT_FILES:
            path = FONT_DIR / name
            if not path.is_file():
                raise FileNotFoundError(f"Missing vendored font: {path}")
            if not self.fc.FcConfigAppFontAddFile(config, str(path).encode("utf-8")):
                raise RuntimeError(f"fontconfig refused to load {path}")
        fmap = self.pangocairo.pango_cairo_font_map_get_default()
        fams = ctypes.POINTER(ctypes.c_void_p)()
        n = ctypes.c_int()
        self.pango.pango_font_map_list_families(fmap, ctypes.byref(fams), ctypes.byref(n))
        names = {self.pango.pango_font_family_get_name(fams[k]).decode() for k in range(n.value)}
        self.gobject.g_free(fams)
        if FONT_FAMILY not in names:
            raise RuntimeError(f"Pango cannot see {FONT_FAMILY!r} after fontconfig registration")

    def layout(self, cr: int, text: str, style: TextStyle) -> int:
        p = self.pango
        lay = self.pangocairo.pango_cairo_create_layout(cr)
        self.pangocairo.pango_cairo_context_set_font_options(p.pango_layout_get_context(lay), self.font_options)
        p.pango_layout_context_changed(lay)
        desc = p.pango_font_description_from_string(style.font_desc().encode("utf-8"))
        p.pango_layout_set_font_description(lay, desc)
        p.pango_font_description_free(desc)
        if style.tracking:
            attrs = p.pango_attr_list_new()
            p.pango_attr_list_insert(attrs, p.pango_attr_letter_spacing_new(int(round(style.tracking * 1024))))
            p.pango_layout_set_attributes(lay, attrs)
            p.pango_attr_list_unref(attrs)
        p.pango_layout_set_alignment(lay, PANGO_ALIGN_LEFT)
        raw = text.encode("utf-8")
        p.pango_layout_set_text(lay, raw, len(raw))
        if p.pango_layout_get_unknown_glyphs_count(lay):
            raise RuntimeError(f"{FONT_FAMILY} is missing glyphs for {text!r}")
        return lay


@dataclass(frozen=True)
class _Ink:
    """Ink and logical extents (float px) plus baseline offset of a Pango layout."""

    ink_x: float
    ink_y: float
    ink_w: float
    ink_h: float
    log_w: float
    baseline: float


def _extents(cp: _CairoPango, lay: int) -> _Ink:
    ink = _PangoRectangle()
    logical = _PangoRectangle()
    cp.pango.pango_layout_get_extents(lay, ctypes.byref(ink), ctypes.byref(logical))
    s = 1024.0
    return _Ink(
        ink.x / s,
        ink.y / s,
        ink.width / s,
        ink.height / s,
        logical.width / s,
        cp.pango.pango_layout_get_baseline(lay) / s,
    )


def _coons_fill(
    data: ctypes.Array[ctypes.c_ubyte],
    stride: int,
    box: tuple[int, int, int, int],
    band: int = 2,
    sides: bool = True,
) -> None:
    """Rebuild a text box from its clean border pixels via a bilinear Coons patch.

    The four border curves (row above, row below, column left, column right,
    each averaged over ``band`` pixels outward to suppress noise) are blended
    with transfinite interpolation, so the per-pixel ultraviolet glow, vignette
    and glass-card sheen continue smoothly through the erased area with no
    visible patch edge. With ``sides=False`` only the top and bottom border
    rows are blended (per-column vertical interpolation), which suits wide,
    short boxes whose side borders touch an unrelated light source.
    """
    x0, y0, x1, y1 = box
    w = x1 - x0
    h = y1 - y0

    def px(x: int, y: int) -> tuple[float, float, float]:
        o = y * stride + x * 4
        return float(data[o]), float(data[o + 1]), float(data[o + 2])

    def avg(points: list[tuple[int, int]]) -> tuple[float, float, float]:
        acc = [0.0, 0.0, 0.0]
        for x, y in points:
            v = px(x, y)
            acc[0] += v[0]
            acc[1] += v[1]
            acc[2] += v[2]
        n = float(len(points))
        return acc[0] / n, acc[1] / n, acc[2] / n

    top = [avg([(x, y0 - k) for k in range(band)]) for x in range(x0, x1 + 1)]
    bot = [avg([(x, y1 + k) for k in range(band)]) for x in range(x0, x1 + 1)]
    left = [avg([(x0 - k, y) for k in range(band)]) for y in range(y0, y1 + 1)]
    right = [avg([(x1 + k, y) for k in range(band)]) for y in range(y0, y1 + 1)]
    c00, c10, c01, c11 = top[0], top[-1], bot[0], bot[-1]

    for j in range(1, h):
        v = j / h
        row = (y0 + j) * stride
        lj = left[j]
        rj = right[j]
        for i in range(1, w):
            u = i / w
            ti = top[i]
            bi = bot[i]
            o = row + (x0 + i) * 4
            for ch in range(3):
                if not sides:
                    val = (1 - v) * ti[ch] + v * bi[ch]
                    data[o + ch] = 0 if val < 0 else 255 if val > 255 else int(val + 0.5)
                    continue
                val = (
                    (1 - v) * ti[ch]
                    + v * bi[ch]
                    + (1 - u) * lj[ch]
                    + u * rj[ch]
                    - (
                        (1 - u) * (1 - v) * c00[ch]
                        + u * (1 - v) * c10[ch]
                        + (1 - u) * v * c01[ch]
                        + u * v * c11[ch]
                    )
                )
                data[o + ch] = 0 if val < 0 else 255 if val > 255 else int(val + 0.5)
            data[o + 3] = 255


def _card_clear_box(card: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    x0, y0, x1, y1 = card
    return (x0 + 9, y0 + 22, x1 - 9, y1 - 20)


def _rgb(c: tuple[int, int, int]) -> tuple[float, float, float]:
    return c[0] / 255.0, c[1] / 255.0, c[2] / 255.0


def _draw(
    cp: _CairoPango,
    cr: int,
    lay: int,
    ink_left: float,
    baseline_y: float,
    rgb: tuple[int, int, int] | None = None,
    gradient: tuple[float, float, tuple[tuple[float, tuple[int, int, int]], ...]] | None = None,
) -> _Ink:
    """Draw a layout so its ink starts at ``ink_left`` and its baseline sits on ``baseline_y``."""
    e = _extents(cp, lay)
    ox = ink_left - e.ink_x
    oy = baseline_y - e.baseline
    c = cp.cairo
    c.cairo_save(cr)
    pattern = None
    if gradient is not None:
        gx0, gx1, stops = gradient
        pattern = c.cairo_pattern_create_linear(gx0, 0.0, gx1, 0.0)
        for offset, stop_rgb in stops:
            c.cairo_pattern_add_color_stop_rgb(pattern, offset, *_rgb(stop_rgb))
        c.cairo_set_source(cr, pattern)
    else:
        assert rgb is not None
        c.cairo_set_source_rgba(cr, *_rgb(rgb), 1.0)
    c.cairo_move_to(cr, ox, oy)
    cp.pangocairo.pango_cairo_show_layout(cr, lay)
    c.cairo_restore(cr)
    if pattern is not None:
        c.cairo_pattern_destroy(pattern)
    return e


def _fit_style(cp: _CairoPango, cr: int, text: str, style: TextStyle, max_w: float) -> TextStyle:
    """Shrink a style in 1% steps (never below 80%) until its ink fits ``max_w``."""
    scale = 1.0
    while scale > 0.8:
        trial = TextStyle(style.weight, style.px * scale, style.tracking)
        lay = cp.layout(cr, text, trial)
        w = _extents(cp, lay).ink_w
        cp.gobject.g_object_unref(lay)
        if w <= max_w:
            return trial
        scale -= 0.01
    return TextStyle(style.weight, style.px * 0.8, style.tracking)


def _draw_pill_label(cp: _CairoPango, cr: int, model: BannerModel) -> None:
    g = cp.gobject
    px0, py0, px1, py1 = PILL_CLEAR_BOX
    pill = _fit_style(cp, cr, model.hero_pill_label, PILL_STYLE, float(px1 - px0 - 6))
    lay = cp.layout(cr, model.hero_pill_label, pill)
    e = _extents(cp, lay)
    ink_left = PILL_CENTER_X - e.ink_w / 2.0
    ink_top = PILL_BASELINE - e.baseline + e.ink_y
    if ink_top < py0 + 1 or ink_top + e.ink_h > py1 - 1:
        raise RuntimeError(f"Hero pill label {model.hero_pill_label!r} overflows the pill clear box")
    _draw(cp, cr, lay, ink_left, PILL_BASELINE, rgb=PILL_RGB)
    g.g_object_unref(lay)


def draw_text_layer(cp: _CairoPango, cr: int, model: BannerModel) -> None:
    """Draw hero line and the three stat cards onto an already-cleaned surface."""
    g = cp.gobject
    # Hero: "<num> tok/s" — the space advance comes from the font itself.
    hero = _fit_style(cp, cr, f"{model.hero_speed} {model.hero_unit}", HERO_STYLE, HERO_MAX_RIGHT - HERO_INK_LEFT)
    lay_num = cp.layout(cr, model.hero_speed, hero)
    lay_num_sp = cp.layout(cr, f"{model.hero_speed} ", hero)
    lay_unit = cp.layout(cr, model.hero_unit, hero)
    origin = HERO_INK_LEFT - _extents(cp, lay_num).ink_x
    e_unit = _extents(cp, lay_unit)
    unit_ink_left = origin + _extents(cp, lay_num_sp).log_w + e_unit.ink_x
    grad = (HERO_INK_LEFT, unit_ink_left + e_unit.ink_w, HERO_GRAD_STOPS)
    _draw(cp, cr, lay_num, HERO_INK_LEFT, HERO_BASELINE, gradient=grad)
    _draw(cp, cr, lay_unit, unit_ink_left, HERO_BASELINE, gradient=grad)
    for lay in (lay_num, lay_num_sp, lay_unit):
        g.g_object_unref(lay)

    # Hero pill label, centred on the pill on the master's baseline. The master
    # label is kept as-is (its pixels were never erased).
    if model.hero_pill_label != MASTER_PILL_LABEL:
        _draw_pill_label(cp, cr, model)

    for (x0, _y0, x1, _y1), card in zip(_CARD_BOXES, model.cards):
        left = float(x0) + CARD_INK_INSET
        max_w = float(x1 - x0) - CARD_INK_INSET - CARD_INK_RIGHT_INSET
        for text, style, base, rgb in (
            (card.headline, CARD_HEAD_STYLE, CARD_HEAD_BASELINE, CARD_HEAD_RGB),
            (card.subline, CARD_SUB_STYLE, CARD_SUB_BASELINE, CARD_SUB_RGB),
        ):
            lay = cp.layout(cr, text, _fit_style(cp, cr, text, style, max_w))
            _draw(cp, cr, lay, left, base, rgb=rgb)
            g.g_object_unref(lay)


def render_banner_bytes(model: BannerModel, backdrop_path: Path | None) -> bytes:
    source_path = backdrop_path or DEFAULT_BACKDROP
    if not source_path.is_file():
        raise FileNotFoundError(f"Master ultraviolet backdrop not found: {source_path}")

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
        c.cairo_surface_flush(surface)
        stride = c.cairo_image_surface_get_stride(surface)
        data_ptr = c.cairo_image_surface_get_data(surface)
        data = (ctypes.c_ubyte * (stride * h)).from_address(data_ptr)

        # Erase the old hero number/unit and card text, rebuilding each area
        # from its surrounding clean pixels (glowing hero pill, card borders,
        # corner radii and every other static region stay untouched).
        # The hero box's right edge sits in the hero pill's glow, so it is
        # rebuilt column-by-column from the rows above and below only.
        _coons_fill(data, stride, HERO_CLEAR_BOX, sides=False)
        if model.hero_pill_label != MASTER_PILL_LABEL:
            _coons_fill(data, stride, PILL_CLEAR_BOX)
        for card_box in _CARD_BOXES:
            _coons_fill(data, stride, _card_clear_box(card_box))
        c.cairo_surface_mark_dirty(surface)

        draw_text_layer(cp, cr, model)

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
        description="Deterministically update assets/preview-banner.png from ENGINE_PIN.json (Ultraviolet layout)."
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
        help=f"Master 1280x640 Ultraviolet PNG backdrop (default: assets/{DEFAULT_BACKDROP.name}).",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Print parsed numbers and verify --out matches the deterministic render (exit 1 if stale).",
    )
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
    sys.exit(main())
