# Preview Banners (`assets/`) — Polar Studio Brand System

Equal collaborators: **Lasse (`@lasse_ai`)** & **Niklas Lenz (`@niklaslenz_ai`)**.

All preview cards are `1280×640` PNGs aligned to the **[Aktor Lab Polar Studio Brand System](https://github.com/aktor-lab/.github/blob/main/brand/BRAND.md)** (`#F4F4F6` alabaster, `#0A0A0C` forged carbon, `#FF4D00` Signal Orange), rendered with X-safe bottom clearance (`y <= 548px`) and zero `Maxrio9` image branding:

- **`preview-banner.png`** — Primary live-numbers README hero banner embedded at the top of `README.md`, deterministically rendered from `ENGINE_PIN.json` onto `preview-banner-polar-studio.png` via `python3 scripts/update_preview_card.py` (verify freshness with `python3 scripts/update_preview_card.py --check`). Text is set in the vendored [Space Grotesk](https://github.com/floriankarsten/space-grotesk) (`assets/fonts/`, SIL OFL 1.1 — see `assets/fonts/SpaceGrotesk-OFL.txt`), registered with fontconfig at render time with zero third-party Python dependencies.
- **`preview-banner-polar-studio.png`** — Clean text-free Polar Studio `1280×640` architectural master backdrop used by `scripts/update_preview_card.py`.
- **`social-preview.png`** — Dedicated **evergreen, number-free, oversized mobile-first** Polar Studio card built specifically for **GitHub Repository Settings → General → Social preview** (`< 1 MB`, `y <= 548px` bottom clearance so X's bottom-left `github.com` pill never overlaps text, readable down to `380px` mobile width).
- **`preview-banner-cat-b-ultraviolet.png`** & **`preview-banner-cat-a-inkling-qwen.png`** — Archived earlier banner explorations kept for provenance.

## GitHub Social Preview Setup

Upload **`assets/social-preview.png`** (`1280×640` PNG, `< 1 MB`) under **GitHub Repository Settings → General → Social preview** so links to `https://github.com/aktor-lab/Qwen4-Basalt-NVFP4` render cleanly across GitHub, X (desktop & mobile), and Discord without going stale as benchmark numbers improve.
