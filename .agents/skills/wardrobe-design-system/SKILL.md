---
name: wardrobe-design-system
description: Mandatory Wardrobe Scout design system skill. Enforces the light-mode Savile Navy editorial palette, --ws-* CSS tokens, Newsreader + Plus Jakarta Sans 7-step typography, strict radii/spacing/shadow rules, banned font/anti-slop prohibitions, HTMX contract preservation, and pre-flight visual QA checklist on all HTML/CSS edits.
---

# Wardrobe Scout Design System Skill

Read [`DESIGN_SYSTEM.md`](../../../DESIGN_SYSTEM.md) and [`app/static/css/design_tokens.css`](../../../app/static/css/design_tokens.css) before creating or editing any file in `app/templates/` or `app/static/css/`.

## 1. Mandatory Tokens & Palette (Light Mode Only)
- **Canvas:** `--ws-bg-canvas: #FAF8F5` (warm archival off-white)
- **Card Surface:** `--ws-bg-surface: #FFFFFF` (pure white)
- **Secondary Panel:** `--ws-bg-subtle: #F3EFEA` (stone tint)
- **Hairline Border:** `--ws-border: #E5E0D8` (`1px solid`, hover `--ws-border-strong: #D6CFC4`)
- **Ink:** `--ws-ink-primary: #18181B`, `--ws-ink-secondary: #57534E`, `--ws-ink-muted: #78716C`
- **Single Action Accent (Savile Navy):** `--ws-accent: #1B2A4A`, hover `--ws-accent-hover: #111C33`, soft `--ws-accent-soft: #EEF1F6`, ink `--ws-accent-ink: #FFFFFF`
- **Semantic Status Badges (small pills only):**
  - `Unicorn`: bg `#EEF6F2`, ink `#1E4D3B`, border `#C8DFD4`
  - `Grail`: bg `#EEF1F6`, ink `#1B2A4A`, border `#C9D3E3`
  - `Steal`: bg `#FAF3E3`, ink `#7C4A03`, border `#E7D5AE`
  - `Danger / OOS / Avoid`: bg `#FDF2F4`, ink `#881337`, border `#F2CDD5`
  - `Neutral / Context`: bg `#F3EFEA`, ink `#57534E`, border `#E5E0D8`

## 2. Typography & Strict Scales
- **2 Fonts Max:**
  - Editorial display / page headings: `Newsreader` (`--ws-font-display`)
  - UI controls, tables, badges, prices & scores: `Plus Jakarta Sans` (`--ws-font-sans`)
  - Always set `font-variant-numeric: tabular-nums` on prices, scores, percentages, and counts.
- **7-Step Type Ramp:** `12px`, `13px`, `14px`, `16px`, `20px`, `28px`, `36px`.
- **3 Radii:** `6px` (controls: buttons/inputs/selects), `12px` (cards/modals/drawers/panels), `9999px` (pills/badges).
- **1 Shadow Rule:** Resting cards use `box-shadow: none` with `1px solid var(--ws-border)`. Only floating overlays (popovers, dropdowns, modals, drawers) may use `var(--ws-shadow-float)` (`0 12px 32px -8px rgba(24, 24, 27, 0.12)`).
- **7-Step Spacing Scale:** `4px`, `8px`, `16px`, `24px`, `32px`, `48px`, `64px`.

## 3. Banned Fonts & Anti-Slop Prohibitions
- **Strictly Banned Fonts:** Never declare `Inter`, `Roboto`, `Arial`, or `Space Grotesk` anywhere in HTML or CSS.
- **Strictly Banned Patterns:**
  - No dark mode (`prefers-color-scheme: dark` or `dark:` classes).
  - No purple/blue gradients, gradient buttons, or gradient text (`background-clip: text`).
  - No decorative uppercase eyebrows above headings.
  - No dot-joined marketing lists.
  - No resting card drop shadows or multi-accent clutter; keep one visual anchor per view.

## 4. HTMX & DOM Preservation Rule
When updating existing production templates, **never** rename, drop, or break:
- Any `hx-*` attribute (`hx-get`, `hx-post`, `hx-delete`, `hx-target`, `hx-swap`, `hx-indicator`, `hx-include`, `hx-trigger`, `hx-swap-oob`).
- Any functional `id`, `data-*` attribute, or form field `name`.

## 5. Pre-Flight Visual QA Checklist
Before finishing any HTML/CSS task, confirm every item below:
- [ ] Imports `/static/css/design_tokens.css` and uses `--ws-*` tokens rather than ad-hoc hex colours.
- [ ] Light-mode only (`#FAF8F5` canvas, `#FFFFFF` cards, `#1B2A4A` Savile Navy sole action accent).
- [ ] Only `Newsreader` and `Plus Jakarta Sans` appear in font stacks; zero banned fonts (`Inter`, `Roboto`, `Arial`, `Space Grotesk`).
- [ ] Font sizes adhere strictly to `12, 13, 14, 16, 20, 28, 36px`; prices and scores use `tabular-nums`.
- [ ] Radii adhere strictly to `6px`, `12px`, `9999px`; spacing adheres to `4, 8, 16, 24, 32, 48, 64px`.
- [ ] Resting cards have `1px` borders and zero drop shadows; only modals/popovers/drawers use `--ws-shadow-float`.
- [ ] Zero gradients, zero gradient text, zero uppercase eyebrows above headings, zero dot-joined marketing lists.
- [ ] WCAG AA contrast verified and `:focus-visible` outlines remain crisp (`2px solid #1B2A4A`).
- [ ] All existing `hx-*` attributes, element `id`s, `data-*` hooks, and form `name`s remain intact.
