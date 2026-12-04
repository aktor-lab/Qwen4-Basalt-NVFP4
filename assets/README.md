# Preview Banners (`assets/`)

Equal collaborators: **Lasse (`@lasse_ai`)** & **Niklas Lenz (`@niklaslenz_ai`)**.

All preview cards are `1280×640` PNGs rendered with X-safe bottom clearance (`y <= 565px`) and zero `Maxrio9` image branding:

- **`social-preview.png`** — Dedicated **evergreen, number-free, oversized mobile-first** card built specifically for **GitHub Repository Settings → General → Social preview** (under 1 MB, `y <= 548px` bottom clearance so X's bottom-left `github.com` pill never overlaps text, and readable down to `380px` mobile width).
- **`preview-banner.png`** — Primary live-numbers README hero banner embedded at Line 1 of `README.md`, deterministically rendered from `ENGINE_PIN.json` via `python3 scripts/update_preview_card.py` (verify freshness with `python3 scripts/update_preview_card.py --check`). Text is set in the vendored [Space Grotesk](https://github.com/floriankarsten/space-grotesk) (`assets/fonts/`, SIL OFL 1.1 — see `assets/fonts/SpaceGrotesk-OFL.txt`), the same typeface as the Ultraviolet master, registered with fontconfig at render time so no system font install is needed.
- **`preview-banner-cat-b-ultraviolet.png`** — Category B `#1` overall winner (Ultraviolet Flagship dark card with verified live DFlash2 + MTP stock-clock numbers).
- **`preview-banner-cat-a-inkling-qwen.png`** — Category A `#1` winner (Inkling Lavender Cloud light card with verified live DFlash2 + MTP stock-clock numbers).

## GitHub Social Preview Setup

Upload **`assets/social-preview.png`** (`1280×640` PNG, `< 1 MB`) under **GitHub Repository Settings → General → Social preview** so links to `https://github.com/Maxrio9/Qwen4-Basalt-NVFP4` render cleanly across GitHub, X (desktop & mobile), and Discord without going stale as benchmark numbers improve.
