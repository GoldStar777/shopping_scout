# Wardrobe Scout — Design System Specification

## 1. Aesthetic Direction & Mode
- **Mode:** Light Mode Only (`color-scheme: light`). Dark-mode media queries (`prefers-color-scheme: dark`), dark-theme toggles, and `dark:` utility overrides are strictly prohibited.
- **Visual Direction:** Contemporary Menswear Editorial combined with High-Craft Utility — warm archival paper surfaces, crisp hairline geometry, quiet editorial serif titles, and high-precision tabular numeric readouts.
- **Single Visual Anchor:** Every page view establishes exactly one primary visual anchor (e.g., the primary deal feed, wardrobe collection grid, or active specimen showcase) rather than competing hero banners.

---

## 2. Colour Palette & `--ws-*` Surface Tokens

All UI surfaces, ink values, borders, and semantic badges must reference the canonical `--ws-*` CSS variables defined in [`app/static/css/design_tokens.css`](app/static/css/design_tokens.css).

### Surfaces, Hairlines & Ink
| Token | Hex / Value | Role |
| :--- | :--- | :--- |
| `--ws-bg-canvas` | `#FAF8F5` | Warm archival off-white page canvas |
| `--ws-bg-surface` | `#FFFFFF` | Pure white resting card, table, and modal surface |
| `--ws-bg-subtle` | `#F3EFEA` | Subtle stone-tinted secondary panels, filter bars, image frames |
| `--ws-border` | `#E5E0D8` | Crisp `1px` hairline structural border on cards, dividers, and inputs |
| `--ws-border-strong` | `#D6CFC4` | Hover border and interactive control outline |
| `--ws-ink-primary` | `#18181B` | Deep charcoal primary headings, product titles, and prices |
| `--ws-ink-secondary` | `#57534E` | Muted slate-taupe body copy, labels, and metadata |
| `--ws-ink-muted` | `#78716C` | Captions and secondary notes (WCAG AA compliant on `#FFFFFF`) |

### Single Action Accent — Savile Navy
Savile Navy is the **sole action accent colour** across buttons, active navigation states, links, checkboxes, and focus indicators. Do not introduce secondary brand accents (purple, indigo, neon cyan, or multi-stop gradients).

| Token | Hex / Value | Role |
| :--- | :--- | :--- |
| `--ws-accent` | `#1B2A4A` | Savile Navy primary CTA fill, active nav pill, focus ring |
| `--ws-accent-hover` | `#111C33` | Savile Navy darkened hover/active press state |
| `--ws-accent-soft` | `#EEF1F6` | Soft tinted background for selected chips and subtle highlights |
| `--ws-accent-ink` | `#FFFFFF` | High-contrast ink on Savile Navy fills |

### Semantic Status Badge Tokens
Reserved **strictly for small status pills and inline semantic badges** (`9999px` pill radius). Never flood full cards or large containers with semantic hues.

| Semantic State | Background Token | Ink Token | Border Token |
| :--- | :--- | :--- | :--- |
| **Unicorn** (High G + High D) | `--ws-badge-unicorn-bg: #EEF6F2` | `--ws-badge-unicorn-ink: #1E4D3B` | `--ws-badge-unicorn-border: #C8DFD4` |
| **Grail** (High G) | `--ws-badge-grail-bg: #EEF1F6` | `--ws-badge-grail-ink: #1B2A4A` | `--ws-badge-grail-border: #C9D3E3` |
| **Steal** (High D) | `--ws-badge-steal-bg: #FAF3E3` | `--ws-badge-steal-ink: #7C4A03` | `--ws-badge-steal-border: #E7D5AE` |
| **Danger / OOS / Avoid** | `--ws-badge-danger-bg: #FDF2F4` | `--ws-badge-danger-ink: #881337` | `--ws-badge-danger-border: #F2CDD5` |
| **Neutral / Context** | `--ws-badge-neutral-bg: #F3EFEA` | `--ws-badge-neutral-ink: #57534E` | `--ws-badge-neutral-border: #E5E0D8` |

---

## 3. Typography (2 Fonts Maximum)

### Font Families
- **Editorial Display (`--ws-font-display`):** `'Newsreader', Georgia, serif` — reserved for page titles, editorial section headers, and serif specimen statements.
- **UI & Tabular Data (`--ws-font-sans`):** `'Plus Jakarta Sans', system-ui, -apple-system, sans-serif` — used for navigation, buttons, form controls, card titles, tables, badges, prices, percentages, and scores.
- **Strictly Banned Fonts:** `Inter`, `Roboto`, `Arial`, and `Space Grotesk` must **never** appear in any CSS rule, Tailwind config, or HTML template.
- **Tabular Numerals:** All monetary values (`£`), RRP comparisons, discount percentages, `G`/`D`/`VfM` scores, and garment measurements must apply `font-variant-numeric: tabular-nums` (`.ws-tabular`).

### 7-Step Type Ramp (Exact Sizes Only)
Do not invent arbitrary pixel sizes outside these 7 steps:

| Token | Size | Line Height | Font Family | Role |
| :--- | :--- | :--- | :--- | :--- |
| `--ws-text-12` | `12px` | `16px` (`1.333`) | `Plus Jakarta Sans` | Status pills, metadata captions, table headers, helper hints |
| `--ws-text-13` | `13px` | `18px` (`1.385`) | `Plus Jakarta Sans` | Compact buttons, secondary descriptions, match-reason notes |
| `--ws-text-14` | `14px` | `20px` (`1.429`) | `Plus Jakarta Sans` | Standard body copy, form inputs, navigation links, card titles |
| `--ws-text-16` | `16px` | `24px` (`1.500`) | `Plus Jakarta Sans` | Lead UI prose, prominent garment titles, drawer titles |
| `--ws-text-20` | `20px` | `28px` (`1.400`) | `Newsreader` / `Plus Jakarta Sans` | Section subheadings, modal titles, tabular price figures |
| `--ws-text-28` | `28px` | `34px` (`1.214`) | `Newsreader` | Major section headings and editorial callouts |
| `--ws-text-36` | `36px` | `42px` (`1.167`) | `Newsreader` | Primary page titles (single H1 per view) |

---

## 4. Strict Geometry, Elevation & Spacing Scales

### 3 Corner Radii
| Token | Value | Permitted Components |
| :--- | :--- | :--- |
| `--ws-radius-control` | `6px` | Buttons, text inputs, selects, textareas, checkboxes, compact toolbars |
| `--ws-radius-card` | `12px` | Garment cards, secondary stone panels, modals, popovers, drawers, image frames |
| `--ws-radius-pill` | `9999px` | Bucket pills (`Unicorn`, `Grail`, `Steal`), soft context tags, nav counters |

### 1 Shadow Rule
- **Resting Cards & Panels (`--ws-shadow-none: none`):** Resting surfaces rely strictly on `1px solid var(--ws-border)` (`#E5E0D8`) hairlines against `#FAF8F5` or `#F3EFEA` backgrounds. Drop shadows on resting cards are forbidden.
- **Floating Overlays Only (`--ws-shadow-float`):** `0 12px 32px -8px rgba(24, 24, 27, 0.12)` is permitted **exclusively** on floating popovers, dropdown menus, modals, and drawers that sit above the page plane.

### 7-Step Spacing Scale
All margins, paddings, and layout gaps must use one of these 7 tokens:
- `--ws-space-4`: `4px` (micro pill icon gap, badge separation)
- `--ws-space-8`: `8px` (button groups, form label-to-input gap, compact pill clusters)
- `--ws-space-16`: `16px` (standard card internal spacing, form field stack)
- `--ws-space-24`: `24px` (card padding, grid gutters, panel padding)
- `--ws-space-32`: `32px` (section dividers, header-to-content rhythm)
- `--ws-space-48`: `48px` (major band separation)
- `--ws-space-64`: `64px` (page top/bottom architectural breathing room)

---

## 5. Anti-Slop, Accessibility & HTMX Contract Rules

### Prohibited Visual Patterns ("Anti-Slop")
1. **No Dark Mode:** Zero `prefers-color-scheme: dark` blocks and zero `dark:` classes.
2. **No Gradients or Glows:** Zero purple/blue gradients, zero `linear-gradient` / `radial-gradient` fills on cards or buttons, zero gradient text (`background-clip: text`), zero neon focus glows.
3. **No Decorative Uppercase Eyebrows:** Never place tiny tracked-out all-caps eyebrow tags above headings. Lead directly with clear `Newsreader` headings or factual metadata.
4. **No Dot-Joined Marketing Lists:** Never write middot-separated slogan strings (e.g., tagline strings joined by `·`) in headers, footers, or subheads.
5. **Single Visual Anchor Per View:** Keep chrome restrained so the primary garment grid or specimen work remains the focal anchor.

### Accessibility (WCAG AA)
- Maintain `>= 4.5:1` contrast for normal text (`#18181B` on `#FAF8F5` / `#FFFFFF`, `#57534E` on `#FFFFFF`, `#FFFFFF` on `#1B2A4A`) and `>= 3:1` for large headings and borders/controls.
- Every interactive element (`a`, `button`, `input`, `select`, `textarea`, `[tabindex]`) must preserve a crisp keyboard focus ring: `outline: 2px solid var(--ws-accent); outline-offset: 2px;`.
- Minimum interactive target height `36px` (`--ws-space-32` + vertical padding) for standard buttons and inputs.

### HTMX & DOM Contract Preservation (Mandatory for Template Migrations)
When migrating existing Jinja2 templates (`base.html`, `deals.html`, `wardrobe.html`, `wishlist.html`, `scout.html`, `sources.html`, `profile.html`, and `partials/*`) to this design system:
- **Preserve every `hx-*` attribute** (`hx-get`, `hx-post`, `hx-delete`, `hx-target`, `hx-swap`, `hx-indicator`, `hx-include`, `hx-trigger`, `hx-swap-oob`) verbatim.
- **Preserve every functional element `id`**, `data-*` attribute (e.g., `data-ai-fieldset`, `data-ai-loading-overlay`, `data-match-reason`, `data-ai-fabric-pill-wrap`), and form field `name` attribute.
- **Preserve HTTP error swap handling** (`htmx:beforeSwap` for 400/422 responses) and modal keyboard `Escape` handlers.

---

## 6. Component Anatomy Reference

- **Garment Card (`12px` radius, `1px solid #E5E0D8`, `box-shadow: none`):**
  1. Media frame (`#F3EFEA`, clean garment image or neutral silhouette) with compact top-left bucket pill (`Unicorn`, `Grail`, or `Steal`) and top-right tabular `G` / `D` readout badges.
  2. Body (`24px` / `16px` padding): Brand & category line (`12px`, `#57534E`), garment title (`16px`, `#18181B`, max 2 lines), concise `"Why This Matched"` callout (`#F3EFEA` or `#EEF1F6`, `13px`), tabular price row (`£` effective price, strikethrough RRP, promo note), and `6px`-radius action buttons (`Save`, `Owned`, `Dupes`, `Pass`).
- **Specimen Preview:** Inspect every token, font step, button, pill, card anatomy, and floating modal/popover live at `GET /design-system` (`http://127.0.0.1:8420/design-system`).
