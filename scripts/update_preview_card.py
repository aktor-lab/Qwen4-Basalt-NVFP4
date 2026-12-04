#!/usr/bin/env python3
"""Deterministic pixel-faithful preview-banner updater for Qwen4-35B-A3B NVFP4 on Basalt.

Equal collaborators:
  - Lasse (Maxrio9 / @lasse_ai)
  - Niklas Lenz (Nipale-ai / @niklaslenz_ai)

Preserves the original Ultraviolet 3-card + 5-pill master artwork
(`assets/preview-banner-cat-b-ultraviolet.png`) pixel-for-pixel in all static
regions (header pills, title, glowing hero pill, 3D Qwen crystal, card borders,
and bottom 5 hardware pills), and updates only the live benchmark numbers from
`ENGINE_PIN.json` using native libcairo + libpangocairo via ctypes (zero
third-party Python packages, zero network calls).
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
    re.compile(r"(?:/home/|/mnt/|/srv/|/Users/)"),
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

    hero_val = float(
        r5090.get("c1_8k_dflash2_direct_int8_tok_s")
        or r5090.get("c1_8k_dflash2_ram_int8_tok_s")
        or r5090["c1_8k_dflash2_tok_s"]
    )
    hero_speed = f"{hero_val:.1f}"

    if r6000.get("c8_8k_decode_agg_tok_s") is not None:
        r6000_headline = f"{float(r6000['c8_8k_decode_agg_tok_s']):.1f} tok/s"
        r6000_subline = "PRO 6000 · c=8 decode"
    else:
        r6000_headline = f"{_max_num(r6000['c8_8k_agg_tok_s']):.1f} tok/s"
        r6000_subline = "PRO 6000 · c=8 agg"

    r5060_peak = _max_num(r5060["c1_8k_mtp_tok_s"])
    r5060_vram = float(r5060["peak_vram_gib"])
    card2 = StatCard(
        key="rtx5060ti_16gb",
        headline="16 GB · 128K",
        subline=f"{r5060_peak:.1f} tok/s · <={r5060_vram:.1f} GB",
    )

    spark_solo = float(rspark.get("c1_8k_dflash2_solo_tok_s") or rspark["c1_8k_dflash2_tok_s"])
    spark_bal = float(rspark["c1_8k_dflash2_tok_s"])
    card3 = StatCard(
        key="dgx_spark_gb10",
        headline=f"{spark_solo:.1f} tok/s",
        subline=f"DGX Spark · {spark_bal:.1f} bal",
    )

    model = BannerModel(
        model_title=model_title,
        hero_speed=hero_speed,
        hero_unit="tok/s",
        hero_pill_label="RTX 5090 · DFlash2 HTTP 8K",
        cards=(
            StatCard(
                key="rtxpro6000_96gb",
                headline=r6000_headline,
                subline=r6000_subline,
            ),
            card2,
            card3,
        ),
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
        if not all((cairo_lib, pango_lib, pangocairo_lib, gobject_lib)):
            raise RuntimeError(
                "Missing native Cairo/Pango shared libraries "
                f"(cairo={cairo_lib}, pango={pango_lib}, pangocairo={pangocairo_lib}, gobject={gobject_lib})"
            )

        self.cairo = ctypes.CDLL(cairo_lib)
        self.pango = ctypes.CDLL(pango_lib)
        self.pangocairo = ctypes.CDLL(pangocairo_lib)
        self.gobject = ctypes.CDLL(gobject_lib)
        self._bind()

    def _bind(self) -> None:
        c = self.cairo
        p = self.pango
        pc = self.pangocairo
        g = self.gobject
        vp = ctypes.c_void_p
        d = ctypes.c_double
        i = ctypes.c_int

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
        c.cairo_move_to.argtypes = [vp, d, d]

        pc.pango_cairo_create_layout.argtypes = [vp]
        pc.pango_cairo_create_layout.restype = vp
        pc.pango_cairo_show_layout.argtypes = [vp, vp]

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
        p.pango_layout_get_baseline.argtypes = [vp]
        p.pango_layout_get_baseline.restype = i

        g.g_object_unref.argtypes = [vp]


def _clear_rect_interpolated(
    data: ctypes.Array[ctypes.c_ubyte],
    stride: int,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    sample_top_y: int,
    sample_bot_y: int,
) -> None:
    """Erase a text box by vertically interpolating clean background rows above and below."""
    span = float(max(1, sample_bot_y - sample_top_y))
    for y in range(y0, y1 + 1):
        t = (y - sample_top_y) / span
        if t < 0.0:
            t = 0.0
        elif t > 1.0:
            t = 1.0
        inv = 1.0 - t
        row_off = y * stride
        top_off = sample_top_y * stride
        bot_off = sample_bot_y * stride
        for x in range(x0, x1 + 1):
            xo = x * 4
            dst = row_off + xo
            src_t = top_off + xo
            src_b = bot_off + xo
            data[dst] = int(round(data[src_t] * inv + data[src_b] * t))
            data[dst + 1] = int(round(data[src_t + 1] * inv + data[src_b + 1] * t))
            data[dst + 2] = int(round(data[src_t + 2] * inv + data[src_b + 2] * t))
            data[dst + 3] = 255


def _measure_layout(
    cp: _CairoPango,
    cr: int,
    text: str,
    font_desc: str,
) -> tuple[_PangoRectangle, _PangoRectangle, float]:
    layout = cp.pangocairo.pango_cairo_create_layout(cr)
    desc = cp.pango.pango_font_description_from_string(font_desc.encode("utf-8"))
    cp.pango.pango_layout_set_font_description(layout, desc)
    raw = text.encode("utf-8")
    cp.pango.pango_layout_set_text(layout, raw, len(raw))
    ink = _PangoRectangle()
    logical = _PangoRectangle()
    cp.pango.pango_layout_get_pixel_extents(layout, ctypes.byref(ink), ctypes.byref(logical))
    baseline = cp.pango.pango_layout_get_baseline(layout) / 1024.0
    cp.pango.pango_font_description_free(desc)
    cp.gobject.g_object_unref(layout)
    return ink, logical, baseline


def _draw_text_at_baseline(
    cp: _CairoPango,
    cr: int,
    x: float,
    baseline_y: float,
    text: str,
    font_desc: str,
    rgba: tuple[float, float, float, float],
) -> tuple[_PangoRectangle, _PangoRectangle]:
    layout = cp.pangocairo.pango_cairo_create_layout(cr)
    desc = cp.pango.pango_font_description_from_string(font_desc.encode("utf-8"))
    cp.pango.pango_layout_set_font_description(layout, desc)
    cp.pango.pango_layout_set_alignment(layout, PANGO_ALIGN_LEFT)
    raw = text.encode("utf-8")
    cp.pango.pango_layout_set_text(layout, raw, len(raw))
    ink = _PangoRectangle()
    logical = _PangoRectangle()
    cp.pango.pango_layout_get_pixel_extents(layout, ctypes.byref(ink), ctypes.byref(logical))
    baseline = cp.pango.pango_layout_get_baseline(layout) / 1024.0
    cp.cairo.cairo_save(cr)
    cp.cairo.cairo_set_source_rgba(cr, *rgba)
    cp.cairo.cairo_move_to(cr, x, baseline_y - baseline)
    cp.pangocairo.pango_cairo_show_layout(cr, layout)
    cp.cairo.cairo_restore(cr)
    cp.pango.pango_font_description_free(desc)
    cp.gobject.g_object_unref(layout)
    return ink, logical


def _fit_font(
    cp: _CairoPango,
    cr: int,
    text: str,
    family_weight: str,
    start_pt: float,
    max_width: float,
    min_pt: float = 9.0,
) -> str:
    pt = start_pt
    while pt >= min_pt:
        font_desc = f"{family_weight} {pt:.1f}"
        ink, logical, _ = _measure_layout(cp, cr, text, font_desc)
        if max(ink.width, logical.width) <= max_width:
            return font_desc
        pt -= 0.4
    return f"{family_weight} {min_pt:.1f}"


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

        # 1. Clear ONLY the hero speed text ("428.6 tok/s") while leaving the
        #    glowing purple pill ("RTX 5090 · DFlash2 HTTP 8K") starting at x=405 untouched.
        _clear_rect_interpolated(
            data,
            stride,
            x0=60,
            y0=214,
            x1=394,
            y1=278,
            sample_top_y=210,
            sample_bot_y=282,
        )

        # 2. Clear ONLY the interior text area of each of the 3 stat cards while
        #    leaving every card border, corner radius, and outer backdrop untouched.
        for x0, y0, x1, y1 in _CARD_BOXES:
            _clear_rect_interpolated(
                data,
                stride,
                x0=x0 + 8,
                y0=y0 + 14,
                x1=x1 - 8,
                y1=y1 - 14,
                sample_top_y=y0 + 12,
                sample_bot_y=y1 - 12,
            )

        c.cairo_surface_mark_dirty(surface)

        # ── Draw updated Hero speed line (baseline y = 265 matches original) ──
        hero_max_w = 322.0  # x=66 .. x=388 (17px breathing room before pill at x=405)
        hero_pt = 42.0
        while hero_pt >= 32.0:
            num_font = f"DejaVu Sans Bold {hero_pt:.1f}"
            unit_font = f"DejaVu Sans Bold {hero_pt:.1f}"
            _, num_log, _ = _measure_layout(cp, cr, model.hero_speed, num_font)
            _, unit_log, _ = _measure_layout(cp, cr, model.hero_unit, unit_font)
            if num_log.width + 14.0 + unit_log.width <= hero_max_w:
                break
            hero_pt -= 0.5

        _, num_log = _draw_text_at_baseline(
            cp,
            cr,
            66.0,
            265.0,
            model.hero_speed,
            num_font,
            (1.0, 1.0, 1.0, 1.0),
        )
        _draw_text_at_baseline(
            cp,
            cr,
            66.0 + num_log.width + 14.0,
            265.0,
            model.hero_unit,
            unit_font,
            (196 / 255.0, 178 / 255.0, 255 / 255.0, 1.0),
        )

        # ── Draw updated 3 roomy 2-line stat cards ───────────────────────────
        for (x0, _y0, x1, _y1), card in zip(_CARD_BOXES, model.cards):
            text_x = float(x0 + 16)
            max_w = float((x1 - x0) - 32)
            head_font = _fit_font(cp, cr, card.headline, "DejaVu Sans Bold", 20.5, max_w, min_pt=15.0)
            sub_font = _fit_font(cp, cr, card.subline, "DejaVu Sans", 12.0, max_w, min_pt=9.5)

            _draw_text_at_baseline(
                cp,
                cr,
                text_x,
                396.0,
                card.headline,
                head_font,
                (1.0, 1.0, 1.0, 1.0),
            )
            _draw_text_at_baseline(
                cp,
                cr,
                text_x,
                427.0,
                card.subline,
                sub_font,
                (224 / 255.0, 217 / 255.0, 255 / 255.0, 0.96),
            )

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
