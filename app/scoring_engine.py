"""Dual-axis scoring engine (Goodness ``G`` vs Deal ``D``), soft badges & VfM loop.

Implements Milestone 3:
1. Effective Price Calculator applying eligible student codes from
   ``config/discounts.yaml`` (respecting ``applies_to_sale`` and active portals).
2. Goodness Score (``G``, 0-100): visual cosine similarity to the anchor taste
   centroid + collar/silhouette alignment + fabric thermoregulation/breathability +
   fit compatibility from ``app/fit_engine.py``.
3. Deal Score (``D``, 0-100): percentage off RRP + proximity to 90-day SQLite
   historical low + effective student promo savings + fabric-tier value.
4. Buckets (``Unicorn``, ``Grail``, ``Steal``, ``Standard``) & soft context
   badges (zero hard deletions per AGENT_RULES.md §4).
5. Adaptive Feedback & VfM Loop: records ``Save``/``Owned``/``Pass`` (+ reason),
   updates the Rocchio taste vector, and fits personalized ``(G, D)`` utility
   weights via ``scikit-learn`` ``LogisticRegression`` in ``LearnedWeights``.
"""

from __future__ import annotations

import logging
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Optional, Sequence

import numpy as np
from sklearn.linear_model import LogisticRegression
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.ai_inspector import parse_pass_feedback_reason
from app.config_loader import (
    BrandAffinity,
    BrandDiscount,
    DiscountsConfig,
    ProfileConfig,
    SourcesConfig,
    load_discounts,
    load_profile,
    load_sources,
)
from app.database import (
    FeedbackAction,
    LearnedPreferenceRule,
    LearnedWeights,
    Product,
    UserFeedback,
    WardrobeItem,
)
from app.fit_engine import (
    THIGH_AT_W32,
    TROUSER_CATEGORIES,
    ContextualFitNotesProfile,
    FitProfile,
    combine_wardrobe_notes,
    deduce_fit_profile,
    detect_cut,
    evaluate_product_fit_notes,
    learn_fit_note_preferences,
    parse_fit_notes,
)
from app.ingestor import (
    get_90_day_low,
    get_90_day_lows,
    get_90_day_price_stats,
    get_90_day_price_stats_map,
)
from app.vision_engine import (
    DEFAULT_ANCHOR_DIR,
    DEFAULT_CACHE_PATH,
    WISHLIST_TASTE_WEIGHT,
    FashionSigLIPEngine,
    bytes_to_embedding,
    compute_visual_similarity,
    compute_weighted_anchor_vectors,
    compute_weighted_wishlist_vectors,
    embed_products_batch,
    embedding_to_bytes,
    get_positive_taste_centroid,
    l2_normalize,
)

log = logging.getLogger(__name__)

Bucket = Literal["Unicorn", "Grail", "Steal", "Standard"]

BOTTOM_CATEGORIES = TROUSER_CATEGORIES | {"track_pants", "tracksuit"}
WARM_THIGH_SENSITIVE_CATEGORIES = BOTTOM_CATEGORIES

# ---------------------------------------------------------------------------
# Keyword lexicons (thermoregulation, fit, fabric tier)
# ---------------------------------------------------------------------------
_BREATHABLE_KEYWORDS: tuple[str, ...] = (
    "merino",
    "airism",
    "dry-ex",
    "dry ex",
    "interlock",
    "ponte",
    "4-way stretch",
    "four-way stretch",
    "perforated",
    "mesh",
    "woven",
    "linen",
    "breathable",
    "sweat-wicking",
    "sweat wicking",
    "moisture-wicking",
    "moisture wicking",
    "quick-dry",
    "quick dry",
    "cooling",
    "lightweight",
    "seamless",
    "ventilation",
    "ventilated",
    "lyocell",
    "tencel",
    "modal",
    "pique",
    "piqué",
    "seersucker",
    "pure cotton",
    "organic cotton",
    "supima",
)

_WARM_LOUNGE_KEYWORDS: tuple[str, ...] = (
    "brushback fleece",
    "heavy fleece",
    "fleece",
    "sherpa",
    "borg",
    "100% acrylic",
    "acrylic",
    "thermal",
    "heavyweight",
    "brushed back",
    "brushed-back",
    "padded",
    "down fill",
    "puffer",
)

_THIGH_FRIENDLY_KEYWORDS: tuple[str, ...] = (
    "straight-leg",
    "straight leg",
    "straight fit",
    "pleated",
    "wide-tapered",
    "wide tapered",
    "wide leg",
    "wide-leg",
    "relaxed",
    "loose",
    "athletic taper",
    "athletic fit",
    "regular fit",
    "articulated knee",
    "4-way stretch",
    "four-way stretch",
)

_THIGH_CHECK_KEYWORDS: tuple[str, ...] = (
    "skinny fit",
    "super slim",
    "spray on",
    "muscle fit",
    "slim fit",
    "slim-fit",
    "compression",
)

_DETAIL_ALIASES: dict[str, tuple[str, ...]] = {
    "half-zip": ("half-zip", "half zip", "1/2 zip"),
    "quarter-zip": ("quarter-zip", "quarter zip", "1/4 zip"),
    "funnel neck": ("funnel neck", "funnel-neck", "mock neck"),
    "harrington collar": ("harrington", "stand collar", "funnel collar"),
    "button placket": ("button placket", "polo", "henley"),
    "overshirt": ("overshirt", "shacket"),
    "straight-leg": ("straight-leg", "straight leg", "straight fit"),
    "pleated": ("pleated", "pleat"),
}

_PREMIUM_FABRIC_KEYWORDS: tuple[str, ...] = (
    "merino",
    "cashmere",
    "linen",
    "gore-tex",
    "interlock",
    "ponte",
    "protek",
    "airism",
    "dry-ex",
    "supima",
    "tencel",
    "lyocell",
    "leather",
    "suede",
    "4-way stretch",
    "four-way stretch",
    "seamless",
    "woven",
)

_CATEGORY_REF_PRICES: dict[str, float] = {
    "outerwear": 110.0,
    "knitwear_top": 70.0,
    "smart_trousers": 65.0,
    "chinos": 55.0,
    "jeans": 65.0,
    "footwear": 95.0,
    "sweatshirt_hoodie": 55.0,
    "hoodie_sweatshirt": 55.0,
    "track_pants": 50.0,
    "shirt": 55.0,
    "shirts": 55.0,
    "polo": 45.0,
    "tshirt": 28.0,
    "shorts": 35.0,
    "base_layer": 35.0,
    "tracksuit": 90.0,
    "accessories": 35.0,
}

_SOURCE_TIER_BONUS: dict[str, float] = {
    "high_end_high_street": 18.0,
    "specialist_sport": 14.0,
    "high_street": 10.0,
    "sportswear": 10.0,
    "value_staple": 8.0,
    "discount_aggregator": 6.0,
    "budget_trend": 0.0,
}

_FIT_CATEGORY_FALLBACK: dict[str, str] = {
    "sweatshirt_hoodie": "knitwear_top",
    "hoodie_sweatshirt": "knitwear_top",
    "shirts": "shirt",
    "polo": "tshirt",
    "base_layer": "tshirt",
    "tracksuit": "track_pants",
}

_POSITIVE_REASONS = {"style", "fabric", "fit"}
_PASS_STYLE_REASONS = {
    "fleece",
    "too_slim",
    "too_loud",
    "too_boxy",
    "wrong_fabric",
    "colour_pattern",
    "big_logo",
    "not_my_style",
}


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------
@dataclass
class PriceBreakdown:
    sticker_price: float
    effective_price: float
    rrp: float
    is_on_sale: bool
    rrp_discount_pct: float
    total_discount_pct: float
    student_discount_pct: float
    student_portal: Optional[str]
    student_code_applied: bool
    matched_brand_rule: Optional[str] = None


@dataclass
class ScoredProduct:
    product_id: int
    title: str
    brand: Optional[str]
    source_name: str
    category: Optional[str]
    goodness_score: float
    deal_score: float
    bucket: Bucket
    price_breakdown: PriceBreakdown
    badges: list[str] = field(default_factory=list)
    visual_similarity: Optional[float] = None
    low_90d: Optional[float] = None
    vfm_utility: float = 0.0
    subscores: dict[str, float] = field(default_factory=dict)
    match_reason: str = ""


# ---------------------------------------------------------------------------
# Effective price & student discount calculator
# ---------------------------------------------------------------------------
def _portal_is_active(portal_label: str, discounts_cfg: DiscountsConfig) -> bool:
    parts = [p.strip().lower() for p in re.split(r"[/,|]+", portal_label) if p.strip()]
    if "direct" in parts:
        return True
    active_providers = {
        sp.provider.strip().lower()
        for sp in discounts_cfg.student_portals
        if sp.active
    }
    return any(p in active_providers for p in parts)


def _match_brand_discount(
    brand: Optional[str],
    source_name: Optional[str],
    discounts_cfg: DiscountsConfig,
) -> Optional[BrandDiscount]:
    candidates: list[str] = []
    if brand and brand.strip():
        candidates.append(brand.strip())
    if source_name and source_name.strip():
        candidates.append(source_name.strip())

    # 1) Exact match first (case-insensitive)
    for text in candidates:
        exact = discounts_cfg.for_brand(text)
        if exact is not None:
            return exact

    # 2) Substring / token prefix match (e.g. "Castore HAAS" or "Castore Steal of the Day")
    for text in candidates:
        low = text.lower()
        for rule in discounts_cfg.brand_discounts:
            r_low = rule.brand.lower()
            if low.startswith(r_low + " ") or re.search(rf"\b{re.escape(r_low)}\b", low):
                return rule
    return None


def calculate_effective_price(
    sticker_price: float,
    rrp: Optional[float] = None,
    brand: Optional[str] = None,
    source_name: Optional[str] = None,
    discounts_cfg: Optional[DiscountsConfig] = None,
) -> PriceBreakdown:
    """Apply eligible student discounts from ``discounts.yaml`` respecting ``applies_to_sale``."""
    cfg = discounts_cfg or load_discounts()
    sticker = max(0.0, float(sticker_price))
    norm_rrp = float(rrp) if (rrp is not None and rrp > sticker) else sticker
    is_on_sale = norm_rrp > sticker + 1e-6

    rule = _match_brand_discount(brand, source_name, cfg)
    applied = False
    student_pct = 0.0
    portal: Optional[str] = None
    matched_brand: Optional[str] = None

    if rule is not None and _portal_is_active(rule.portal, cfg):
        matched_brand = rule.brand
        portal = rule.portal
        if not is_on_sale or rule.applies_to_sale:
            applied = True
            student_pct = float(rule.discount_pct)

    effective = round(sticker * (1.0 - student_pct / 100.0), 2) if applied else round(sticker, 2)
    rrp_disc = round(((norm_rrp - sticker) / norm_rrp) * 100.0, 2) if norm_rrp > 0 else 0.0
    tot_disc = round(((norm_rrp - effective) / norm_rrp) * 100.0, 2) if norm_rrp > 0 else 0.0

    return PriceBreakdown(
        sticker_price=round(sticker, 2),
        effective_price=effective,
        rrp=round(norm_rrp, 2),
        is_on_sale=is_on_sale,
        rrp_discount_pct=rrp_disc,
        total_discount_pct=tot_disc,
        student_discount_pct=student_pct,
        student_portal=portal if applied else None,
        student_code_applied=applied,
        matched_brand_rule=matched_brand,
    )


# ---------------------------------------------------------------------------
# Text / fabric / fit / brand affinity analysis helpers
# ---------------------------------------------------------------------------
_AFFINITY_DELTA: dict[str, float] = {
    "love": 12.0,
    "like": 6.0,
    "dislike": -10.0,
}

_AFFINITY_LABEL: dict[str, str] = {
    "love": "Loved",
    "like": "Liked",
    "dislike": "Disliked",
}

_BRAND_ALIASES: dict[str, tuple[str, ...]] = {
    "m&s": ("m&s", "m & s", "marks & spencer", "marks and spencer", "marksandspencer"),
    "m & s": ("m&s", "m & s", "marks & spencer", "marks and spencer", "marksandspencer"),
    "marks & spencer": ("m&s", "m & s", "marks & spencer", "marks and spencer", "marksandspencer"),
    "marks and spencer": ("m&s", "m & s", "marks & spencer", "marks and spencer", "marksandspencer"),
    "marksandspencer": ("m&s", "m & s", "marks & spencer", "marks and spencer", "marksandspencer"),
    "abercrombie & fitch": ("abercrombie & fitch", "abercrombie and fitch", "abercrombie", "a&f"),
    "abercrombie and fitch": ("abercrombie & fitch", "abercrombie and fitch", "abercrombie", "a&f"),
    "abercrombie": ("abercrombie & fitch", "abercrombie and fitch", "abercrombie", "a&f"),
    "under armour": ("under armour", "underarmour"),
    "underarmour": ("under armour", "underarmour"),
    "sports direct": ("sports direct", "sportsdirect"),
    "sportsdirect": ("sports direct", "sportsdirect"),
}

_GENERATED_BADGE_EXACT = frozenset(
    {
        "Warm / Loungewear Only",
        "Breathable / Sweat-Safe",
        "Check Thigh Room",
        "Thigh-Friendly Cut",
        "Student Code Applied",
        "At 90-Day Low",
        "Preferred Collar / Detail",
        "Off-Season Steal",
    }
)
_GENERATED_BADGE_PREFIXES = (
    "Loved Range:",
    "Liked Range:",
    "Disliked Range:",
    "Loved Brand:",
    "Liked Brand:",
    "Disliked Brand:",
    "Matches Loved Fabric Feel (",
    "Fabric Feel Caution (",
    "Matches Styling Note (",
    "Styling Caution (",
    "Avoided Brand:",
    "Avoided Category:",
    "Pass Rule:",
    "Preferred Trait:",
    "Price Rule:",
)


def _is_generated_badge(tag: str) -> bool:
    return (
        tag in _GENERATED_BADGE_EXACT
        or tag.startswith(_GENERATED_BADGE_PREFIXES)
        or tag.endswith(" Comfort Note")
        or tag.endswith(" (Fit Note)")
    )


def _term_matches(haystack: str, term: str) -> bool:
    clean = term.strip()
    if not clean:
        return False
    variants = {clean.lower()}
    camel_split = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", clean).strip().lower()
    if camel_split:
        variants.add(camel_split)
    for var in variants:
        tokens = [t for t in re.split(r"[\s\-_]+", var) if t]
        if len(tokens) > 1:
            pattern = r"[\s\-_]*".join(re.escape(tok) for tok in tokens)
        else:
            pattern = re.escape(var)
        if re.search(rf"(?<![a-z0-9]){pattern}(?![a-z0-9])", haystack, re.I):
            return True
    return False


def _brand_matches(haystack: str, brand: str) -> bool:
    key = brand.strip().lower()
    candidates = _BRAND_ALIASES.get(key, (brand.strip(),))
    return any(_term_matches(haystack, cand) for cand in candidates)


def _affinity_haystack(product: Product) -> str:
    raw_tags = [
        str(t)
        for t in (product.tags or [])
        if not str(t).startswith("cross_gender") and not _is_generated_badge(str(t))
    ]
    parts = [
        product.title or "",
        product.brand or "",
        product.source_name or "",
        product.url or "",
        " ".join(raw_tags),
    ]
    return " ".join(parts).lower()


def _compute_brand_affinity(
    product: Product,
    profile: ProfileConfig,
) -> tuple[float, list[str]]:
    affinities: list[BrandAffinity] = list(getattr(profile, "brand_affinities", []) or [])
    if not affinities:
        return 0.0, []

    haystack = _affinity_haystack(product)
    matches: list[BrandAffinity] = []
    for rule in affinities:
        if not _brand_matches(haystack, rule.brand):
            continue
        if rule.sub_range:
            if not _term_matches(haystack, rule.sub_range):
                continue
        matches.append(rule)

    if not matches:
        return 0.0, []

    matches.sort(
        key=lambda r: (
            0 if r.sub_range else 1,
            -len(r.sub_range or ""),
            -len(r.brand),
        )
    )
    winner = matches[0]
    delta = (
        float(winner.boost)
        if getattr(winner, "boost", None) is not None
        else _AFFINITY_DELTA.get(winner.sentiment, 0.0)
    )
    label = _AFFINITY_LABEL.get(winner.sentiment, "Preferred")
    if winner.sub_range:
        badge = f"{label} Range: {winner.brand} {winner.sub_range}"
    else:
        badge = f"{label} Brand: {winner.brand}"
    return delta, [badge]


def _product_text_blob(product: Product) -> str:
    parts = [
        product.title or "",
        product.fabric or "",
        product.description or "",
        " ".join(
            str(t)
            for t in (product.tags or [])
            if not str(t).startswith("cross_gender") and not _is_generated_badge(str(t))
        ),
    ]
    return " ".join(parts).lower()


def _normalize_size_set(sizes: Optional[Sequence[str]]) -> set[str]:
    out: set[str] = set()
    aliases = {
        "SMALL": "S",
        "MEDIUM": "M",
        "LARGE": "L",
        "XLARGE": "XL",
        "XSMALL": "XS",
        "2XL": "XXL",
        "XX-LARGE": "XXL",
    }
    for s in sizes or []:
        raw = str(s).strip().upper()
        if not raw:
            continue
        compact = re.sub(r"\s+", "", raw)
        out.add(compact)
        out.add(aliases.get(compact, compact))
        for m in re.finditer(r"(UK|EU)\s*(\d{1,2}(?:\.5)?)", raw):
            out.add(f"{m.group(1)}{m.group(2)}")
        m_w = re.search(r"W?(\d{2})(?:X(\d{2}))?", compact)
        if m_w and 26 <= int(m_w.group(1)) <= 44:
            out.add(m_w.group(1))
            if m_w.group(2):
                out.add(f"{m_w.group(1)}X{m_w.group(2)}")
    return out


_ALPHA_SIZE_TOKENS = frozenset({"XS", "S", "M", "L", "XL", "XXL", "XXXL", "2XL", "3XL", "4XL", "5XL"})
_ONE_SIZE_TOKENS = frozenset({"ONESIZE", "OS", "DEFAULTTITLE", "ONE", "FREE"})


def _normalize_product_sizes(sizes: Optional[Sequence[str]], fit_cat: str) -> set[str]:
    norm = _normalize_size_set(sizes)
    if fit_cat == "footwear":
        extra: set[str] = set()
        for tok in norm:
            if re.fullmatch(r"\d{1,2}(?:\.5)?", tok):
                val = float(tok)
                if 4.0 <= val <= 16.0:
                    extra.add(f"UK{tok}")
                elif 35.0 <= val <= 49.0:
                    extra.add(f"EU{tok}")
        norm |= extra
    return norm


def _waist_to_alpha_sizes(waist_lo: float, waist_hi: float) -> set[str]:
    mid = (waist_lo + waist_hi) / 2.0
    if mid < 29.0:
        return {"XS"}
    if mid < 31.5:
        return {"S"}
    if mid <= 34.0:
        return {"M"}
    if mid <= 37.0:
        return {"L"}
    if mid <= 40.0:
        return {"XL"}
    return {"XXL", "2XL"}


def _effective_recommended_sizes(
    fit_cat: str,
    fit_profile: FitProfile,
    avail_norm: set[str],
) -> set[str]:
    target = fit_profile.targets.get(fit_cat)
    if not target or not target.recommended_sizes:
        return set()
    rec_norm = _normalize_size_set(target.recommended_sizes)
    if not rec_norm:
        return set()
    # Bridge letter-sized bottoms (e.g. Gymshark shorts/pants in S/M/L) with waist targets (W32/32x30)
    if (
        fit_cat in {"shorts", "smart_trousers", "chinos", "jeans"}
        and (avail_norm & _ALPHA_SIZE_TOKENS)
        and not (rec_norm & _ALPHA_SIZE_TOKENS)
    ):
        tp_target = fit_profile.targets.get("track_pants")
        if tp_target and tp_target.recommended_sizes:
            tp_alpha = _normalize_size_set(tp_target.recommended_sizes) & _ALPHA_SIZE_TOKENS
            if tp_alpha:
                rec_norm |= tp_alpha
        if not (rec_norm & _ALPHA_SIZE_TOKENS) and "waist" in target.measurements:
            w = target.measurements["waist"]
            rec_norm |= _waist_to_alpha_sizes(w.min, w.max)
    return rec_norm


def is_size_mismatch(product: Product, fit_profile: FitProfile) -> bool:
    if not product.sizes_available:
        return False
    cat = (product.category or "other").lower()
    fit_cat = _FIT_CATEGORY_FALLBACK.get(cat, cat)
    avail_norm = _normalize_product_sizes(product.sizes_available, fit_cat)
    if not avail_norm or avail_norm <= _ONE_SIZE_TOKENS:
        return False
    rec_norm = _effective_recommended_sizes(fit_cat, fit_profile, avail_norm)
    if not rec_norm:
        return False
    return not bool(avail_norm & rec_norm)


def matching_sizes_for_product(product: Product, fit_profile: FitProfile) -> list[str]:
    if not product.sizes_available:
        return []
    cat = (product.category or "other").lower()
    fit_cat = _FIT_CATEGORY_FALLBACK.get(cat, cat)
    avail_norm = _normalize_product_sizes(product.sizes_available, fit_cat)
    rec_norm = _effective_recommended_sizes(fit_cat, fit_profile, avail_norm)
    if not rec_norm:
        return []
    matches: list[str] = []
    for raw in product.sizes_available:
        raw_norm = _normalize_product_sizes([str(raw)], fit_cat)
        if raw_norm & rec_norm:
            matches.append(str(raw))
    return matches


def _matches_detail(blob: str, detail: str) -> bool:
    low = detail.lower()
    variants = _DETAIL_ALIASES.get(low, (low,))
    return any(v in blob for v in variants)


def _compute_style_subscore(
    product: Product,
    blob: str,
    profile: ProfileConfig,
) -> tuple[float, list[str]]:
    prefs = profile.style_preferences
    score = 45.0
    matched_details: list[str] = []

    for detail in prefs.preferred_details:
        if _matches_detail(blob, detail):
            matched_details.append(detail)
    if matched_details:
        score += min(25.0, 12.5 * len(matched_details))

    core_hits = sum(1 for c in prefs.palette.core if re.search(rf"\b{re.escape(c.lower())}\b", blob))
    accent_hits = sum(1 for c in prefs.palette.accent if re.search(rf"\b{re.escape(c.lower())}\b", blob))
    score += min(15.0, core_hits * 8.0 + accent_hits * 6.0)

    boost_hits = sum(1 for kw in prefs.soft_boost_keywords if kw.lower() in blob)
    score += min(18.0, boost_hits * 7.0)

    for kw in prefs.soft_flag_keywords:
        if kw.lower() in blob:
            score -= 10.0

    cat = (product.category or "").lower()
    if cat in {"knitwear_top", "smart_trousers", "outerwear", "polo", "shirt", "shirts", "chinos"}:
        score += 8.0
    elif cat in {"tshirt", "track_pants", "footwear"}:
        score += 4.0

    return float(np.clip(score, 0.0, 100.0)), matched_details


def _compute_fabric_subscore(product: Product, blob: str) -> tuple[float, list[str]]:
    score = 52.0
    badges: list[str] = []

    breath_hits = [kw for kw in _BREATHABLE_KEYWORDS if kw in blob]
    warm_hits = [kw for kw in _WARM_LOUNGE_KEYWORDS if kw in blob]

    if breath_hits:
        score += min(40.0, 12.0 * len(breath_hits))
    if warm_hits:
        score -= min(36.0, 18.0 * len(warm_hits))
        badges.append("Warm / Loungewear Only")

    if breath_hits and not warm_hits:
        badges.append("Breathable / Sweat-Safe")
    elif not warm_hits and (product.category or "").lower() in {"tshirt", "polo", "shorts", "base_layer"}:
        # Lightweight technical/casual tops/shorts without warm fleece flags
        if any(tok in blob for tok in ("jersey", "cotton", "light", "stretch", "tech", "train")):
            badges.append("Breathable / Sweat-Safe")
            score += 6.0

    return float(np.clip(score, 0.0, 100.0)), badges


# ---------------------------------------------------------------------------
# Contextual Note-to-Fabric Learning (Stage 2)
# ---------------------------------------------------------------------------
_CATEGORY_CONTEXT_MAP: dict[str, tuple[str, str]] = {
    "hoodie_sweatshirt": ("loungewear", "Loungewear"),
    "sweatshirt_hoodie": ("loungewear", "Loungewear"),
    "knitwear_top": ("knitwear", "Knitwear"),
    "smart_trousers": ("smart_bottoms", "Smart Trousers"),
    "chinos": ("smart_bottoms", "Smart Trousers"),
    "track_pants": ("active_bottoms", "Track Pants"),
    "tracksuit": ("active_bottoms", "Track Pants"),
    "jeans": ("denim", "Jeans"),
    "shorts": ("shorts", "Shorts"),
    "shirts": ("tops_shirts", "Shirts & Tops"),
    "shirt": ("tops_shirts", "Shirts & Tops"),
    "tshirt": ("tops_shirts", "Shirts & Tops"),
    "polo": ("tops_shirts", "Shirts & Tops"),
    "base_layer": ("tops_shirts", "Shirts & Tops"),
    "outerwear": ("outerwear", "Outerwear"),
    "footwear": ("footwear", "Footwear"),
    "accessories": ("accessories", "Accessories"),
}

FABRIC_TRAIT_KEYWORDS: dict[str, tuple[str, ...]] = {
    "soft_plush_fleece": (
        "brushed cotton-blend fleece",
        "cotton-blend fleece",
        "brushback fleece",
        "brushed fleece",
        "heavy fleece",
        "cotton fleece",
        "brushed back",
        "brushed-back",
        "brushed cotton",
        "french terry",
        "loopback",
        "sherpa",
        "borg",
        "plush",
        "velour",
        "peached",
        "fleece",
        "brushed",
    ),
    "fine_natural_knit": (
        "extra-fine merino",
        "merino wool",
        "merino",
        "cashmere",
        "lambswool",
        "fine knit",
        "fine-knit",
        "combed cotton",
        "supima",
        "pima cotton",
        "modal",
        "bamboo",
    ),
    "breathable_tech_woven": (
        "moisture-wicking",
        "moisture wicking",
        "sweat-wicking",
        "sweat wicking",
        "four-way stretch",
        "4-way stretch",
        "woven polyester",
        "technical nylon",
        "quick-dry",
        "quick dry",
        "perforated",
        "interlock",
        "airism",
        "dry-ex",
        "dry ex",
        "ponte",
        "ripstop",
        "tricot",
        "mesh",
        "woven",
    ),
    "crisp_natural_woven": (
        "organic cotton",
        "pure cotton",
        "seersucker",
        "chambray",
        "poplin",
        "oxford",
        "lyocell",
        "tencel",
        "pique",
        "piqué",
        "linen",
        "twill",
    ),
    "structured_outer_shell": (
        "quilted nylon",
        "waxed cotton",
        "down fill",
        "waterproof",
        "windproof",
        "softshell",
        "gore-tex",
        "corduroy",
        "quilted",
        "melton",
        "suede",
        "leather",
    ),
    "heavy_denim_canvas": (
        "selvedge",
        "denim",
        "canvas",
    ),
    "synthetic_coarse": (
        "100% acrylic",
        "coarse wool",
        "100% polyester",
        "acrylic",
    ),
}

_POSITIVE_SENSORY_TERMS: tuple[str, ...] = (
    "feels great",
    "sweat-free",
    "sweat free",
    "zero sweat",
    "comfortable",
    "lightweight",
    "breathable",
    "luxurious",
    "stretchy",
    "luxury",
    "cooling",
    "smooth",
    "supple",
    "silky",
    "plush",
    "comfy",
    "cozy",
    "cosy",
    "airy",
    "soft",
)

_NEGATIVE_SENSORY_TERMS: tuple[str, ...] = (
    "uncomfortable",
    "unbreathable",
    "overheating",
    "traps heat",
    "cheap feel",
    "plasticky",
    "too warm",
    "too hot",
    "overheat",
    "scratchy",
    "prickly",
    "clammy",
    "stuffy",
    "sweaty",
    "sweats",
    "coarse",
    "clingy",
    "itchy",
    "rough",
    "rigid",
    "stiff",
    "sweat",
)

_ALL_SENSORY_TERMS = tuple(
    sorted(set(_POSITIVE_SENSORY_TERMS) | set(_NEGATIVE_SENSORY_TERMS), key=len, reverse=True)
)
_POS_SENSORY_SET = frozenset(_POSITIVE_SENSORY_TERMS)
_SENSORY_REGEX = re.compile(
    r"(?<![a-z0-9])("
    + "|".join(re.escape(term) for term in _ALL_SENSORY_TERMS)
    + r")(?![a-z0-9])",
    re.I,
)
_NEGATION_TOKENS = frozenset(
    {
        "not",
        "no",
        "never",
        "zero",
        "neither",
        "nor",
        "without",
        "hardly",
        "barely",
        "doesn't",
        "doesnt",
        "don't",
        "dont",
        "isn't",
        "isnt",
        "wasn't",
        "wasnt",
    }
)

_POS_RATING_SCALE: dict[int, float] = {5: 1.4, 4: 1.0, 3: 0.6, 2: 0.2, 1: 0.0}
_NEG_RATING_SCALE: dict[int, float] = {1: 1.4, 2: 1.2, 3: 1.0, 4: 0.7, 5: 0.4}


@dataclass
class ContextualFabricProfile:
    """Learned category-context -> fabric-trait affinity scores in [-1.0, +1.0]."""

    affinities: dict[tuple[str, str], float] = field(default_factory=dict)
    evidence: dict[tuple[str, str], list[str]] = field(default_factory=dict)


def _category_context(category: Optional[str]) -> tuple[str, str]:
    key = (category or "").strip().lower()
    return _CATEGORY_CONTEXT_MAP.get(key, ("other", "Other"))


def _extract_fabric_traits(text: Optional[str]) -> set[str]:
    low = (text or "").lower()
    if not low.strip():
        return set()
    traits: set[str] = set()
    for trait, keywords in FABRIC_TRAIT_KEYWORDS.items():
        if any(kw in low for kw in keywords):
            traits.add(trait)
    return traits


def parse_sensory_signals(notes: Optional[str]) -> tuple[float, list[str], list[str]]:
    """Extract positive/negative sensory signals from wardrobe notes with negation handling."""
    raw = (notes or "").strip()
    if not raw:
        return 0.0, [], []

    pos_hits: list[str] = []
    neg_hits: list[str] = []
    low = raw.lower()

    for m in _SENSORY_REGEX.finditer(low):
        term = m.group(1)
        is_pos = term in _POS_SENSORY_SET
        clause = re.split(r"[,.;:!?]+", low[: m.start()])[-1]
        prev_tokens = re.findall(r"[a-z0-9']+", clause)[-3:]
        negated = any(tok in _NEGATION_TOKENS for tok in prev_tokens)
        if negated:
            is_pos = not is_pos
            label = f"not {term}"
        else:
            label = term
        if is_pos:
            pos_hits.append(label)
        else:
            neg_hits.append(label)

    total = len(pos_hits) + len(neg_hits)
    if total == 0:
        return 0.0, [], []
    polarity = float(np.clip((len(pos_hits) - len(neg_hits)) / float(total), -1.0, 1.0))
    return round(polarity, 4), pos_hits, neg_hits


def learn_contextual_fabric_affinities(
    wardrobe_items: Sequence[WardrobeItem],
) -> ContextualFabricProfile:
    """Learn category-scoped fabric feel preferences from owned items' notes + fabric_summary."""
    raw_scores: dict[tuple[str, str], float] = {}
    evidence: dict[tuple[str, str], list[str]] = {}

    for wi in wardrobe_items:
        note_text = combine_wardrobe_notes(wi)
        polarity, pos_hits, neg_hits = parse_sensory_signals(note_text)
        if abs(polarity) < 1e-6:
            continue

        fabric_source = " ".join(
            part for part in (wi.fabric_summary or "", wi.name or "", note_text) if part
        )
        traits = _extract_fabric_traits(fabric_source)
        if not traits:
            continue

        rating = max(1, min(5, int(wi.rating if wi.rating is not None else 4)))
        if polarity > 0:
            scale = _POS_RATING_SCALE.get(rating, 1.0)
        else:
            scale = _NEG_RATING_SCALE.get(rating, 1.0)
        if scale <= 0.0:
            continue

        ctx_key, _ = _category_context(wi.category)
        delta = polarity * scale
        cue_summary = f"{wi.name} ({', '.join(pos_hits if polarity > 0 else neg_hits)})"
        for trait in traits:
            pair = (ctx_key, trait)
            raw_scores[pair] = raw_scores.get(pair, 0.0) + delta
            evidence.setdefault(pair, []).append(cue_summary)

    affinities = {
        pair: round(math.tanh(val), 4)
        for pair, val in raw_scores.items()
        if abs(val) > 1e-6
    }
    return ContextualFabricProfile(affinities=affinities, evidence=evidence)


def load_contextual_fabric_affinities(session: Optional[Session]) -> ContextualFabricProfile:
    """Load and compute contextual fabric affinities from ``WardrobeItem`` rows in ``session``."""
    if session is None:
        return ContextualFabricProfile()
    items = session.scalars(select(WardrobeItem)).all()
    return learn_contextual_fabric_affinities(items)


def load_fit_note_preferences(session: Optional[Session]) -> ContextualFitNotesProfile:
    """Load and compute anatomical/construction fit-note cues from ``WardrobeItem`` rows."""
    if session is None:
        return ContextualFitNotesProfile()
    items = session.scalars(select(WardrobeItem)).all()
    return learn_fit_note_preferences(items)


# ---------------------------------------------------------------------------
# Unified Styling & Usage Cue Parsing & Learning
# ---------------------------------------------------------------------------
# Each spec: key -> (display_label, note_triggers, product_keywords, applicable_categories)
STYLING_USAGE_SPECS: dict[str, tuple[str, tuple[str, ...], tuple[str, ...], frozenset[str]]] = {
    "overshirt_shacket": (
        "Overshirt / Shacket",
        (
            "overshirt",
            "overshirts",
            "shacket",
            "shackets",
            "wear open",
            "worn open",
            "wear unbuttoned",
            "unbuttoned over",
            "open over a tee",
            "open over t-shirt",
            "shirt jacket",
            "chore jacket",
            "chore coat",
        ),
        (
            "overshirt",
            "shacket",
            "shirt jacket",
            "chore jacket",
            "chore coat",
            "twill shirt",
            "heavyweight shirt",
            "flannel shirt",
            "utility shirt",
            "corduroy shirt",
            "workwear shirt",
            "structured shirt",
            "brushed cotton shirt",
            "oxford overshirt",
            "denim shirt",
        ),
        frozenset({"shirts", "shirt", "outerwear"}),
    ),
    "layering": (
        "Layering",
        (
            "layering",
            "for layering",
            "mid-layer",
            "midlayer",
            "mid layer",
            "base layer",
            "under a jacket",
            "under coats",
            "over a tee",
            "over t-shirt",
            "layer over",
            "layer under",
        ),
        (
            "overshirt",
            "shacket",
            "quarter-zip",
            "quarter zip",
            "half-zip",
            "half zip",
            "gilet",
            "vest",
            "cardigan",
            "layering",
            "mid-layer",
            "midlayer",
            "lightweight knit",
            "fine knit",
            "merino",
            "zip neck",
        ),
        frozenset(
            {
                "shirts",
                "shirt",
                "knitwear_top",
                "outerwear",
                "hoodie_sweatshirt",
                "sweatshirt_hoodie",
                "tshirt",
                "polo",
                "base_layer",
            }
        ),
    ),
    "loungewear": (
        "Loungewear",
        (
            "loungewear",
            "lounge wear",
            "lounging",
            "around the house",
            "home wear",
            "homewear",
            "weekend chill",
            "relaxed lounge",
        ),
        (
            "loungewear",
            "lounge",
            "hoodie",
            "sweatshirt",
            "jogger",
            "joggers",
            "french terry",
            "fleece",
            "relaxed fit",
            "jersey",
            "sweatpants",
        ),
        frozenset({"hoodie_sweatshirt", "sweatshirt_hoodie", "track_pants", "shorts", "tshirt"}),
    ),
    "formal_smart": (
        "Smart / Formal",
        (
            "formal",
            "office wear",
            "for work",
            "smart casual",
            "smart-casual",
            "dressy",
            "tailored look",
            "evening wear",
            "dinner",
            "dressed up",
        ),
        (
            "tailored",
            "pleated",
            "smart",
            "merino",
            "blazer",
            "trousers",
            "oxford",
            "poplin",
            "structured",
            "wool blend",
            "fine knit",
            "minimalist",
            "smart-casual",
        ),
        frozenset(
            {
                "smart_trousers",
                "chinos",
                "shirts",
                "shirt",
                "knitwear_top",
                "outerwear",
                "footwear",
            }
        ),
    ),
    "sport_active": (
        "Sport / Active",
        (
            "sport",
            "sports",
            "gym",
            "training",
            "running",
            "workout",
            "tennis",
            "activewear",
            "athletic wear",
            "pitch",
            "court",
        ),
        (
            "training",
            "gym",
            "active",
            "activewear",
            "running",
            "athletic",
            "performance",
            "4-way stretch",
            "four-way stretch",
            "sweat-wicking",
            "moisture-wicking",
            "quick-dry",
            "dry-ex",
            "goodmove",
            "protek",
            "mesh",
            "track",
        ),
        frozenset(
            {
                "track_pants",
                "tracksuit",
                "shorts",
                "tshirt",
                "base_layer",
                "footwear",
                "outerwear",
                "polo",
            }
        ),
    ),
}
_STYLING_NEGATION_TOKENS = _NEGATION_TOKENS | {"avoid", "skip", "hate", "dislike"}


@dataclass
class StylingUsageCue:
    key: str
    label: str
    polarity: float
    matched_terms: list[str] = field(default_factory=list)


@dataclass
class ContextualStylingProfile:
    """Learned styling/usage habit scores in [-1.0, +1.0] across wardrobe notes."""

    affinities: dict[str, float] = field(default_factory=dict)
    evidence: dict[str, list[str]] = field(default_factory=dict)
    labels: dict[str, str] = field(default_factory=dict)


def parse_styling_usage_cues(notes: Optional[str]) -> list[StylingUsageCue]:
    """Extract styling and usage cues (overshirt/shacket, layering, loungewear, formal, sport)."""
    raw = (notes or "").strip()
    if not raw:
        return []

    clauses = [
        c.strip()
        for c in re.split(r"[.;!\n]+|,|\b(?:but|yet|though)\b", raw, flags=re.I)
        if c and c.strip()
    ]
    out: list[StylingUsageCue] = []
    for clause in clauses:
        low = clause.lower()
        for key, (label, triggers, _, _) in STYLING_USAGE_SPECS.items():
            matched: list[str] = []
            first_start: Optional[int] = None
            for trig in triggers:
                m = re.search(rf"(?<![a-z0-9]){re.escape(trig)}(?![a-z0-9])", low)
                if m:
                    matched.append(trig)
                    if first_start is None or m.start() < first_start:
                        first_start = m.start()
            if not matched or first_start is None:
                continue
            prev_tokens = re.findall(r"[a-z0-9']+", low[:first_start])[-3:]
            negated = any(tok in _STYLING_NEGATION_TOKENS for tok in prev_tokens)
            polarity = -1.0 if negated else 1.0
            out.append(
                StylingUsageCue(
                    key=key,
                    label=label,
                    polarity=polarity,
                    matched_terms=matched,
                )
            )
    return out


def parse_unified_wardrobe_notes(notes: Optional[str]) -> dict[str, Any]:
    """Parse fit cues, fabric/sensory cues, and styling/usage cues from unified wardrobe notes."""
    return {
        "fit_cues": parse_fit_notes(notes),
        "sensory": parse_sensory_signals(notes),
        "styling_cues": parse_styling_usage_cues(notes),
    }


def learn_styling_usage_preferences(wardrobe_items: Sequence[Any]) -> ContextualStylingProfile:
    """Aggregate styling/usage affinities from unified wardrobe notes weighted by item love rating."""
    raw_scores: dict[str, float] = {}
    evidence: dict[str, list[str]] = {}
    labels: dict[str, str] = {}

    for wi in wardrobe_items:
        note_text = combine_wardrobe_notes(wi)
        if not note_text:
            continue
        cues = parse_styling_usage_cues(note_text)
        if not cues:
            continue

        rating = max(1, min(5, int(getattr(wi, "rating", 4) or 4)))
        pos_scale = _POS_RATING_SCALE.get(rating, 1.0)
        neg_scale = _NEG_RATING_SCALE.get(rating, 1.0)
        name = getattr(wi, "name", None) or "Wardrobe Item"

        seen_in_item: dict[str, tuple[str, float, list[str]]] = {}
        for cue in cues:
            prev = seen_in_item.get(cue.key)
            if prev is None:
                seen_in_item[cue.key] = (cue.label, cue.polarity, list(cue.matched_terms))
            else:
                _, prev_pol, prev_terms = prev
                seen_in_item[cue.key] = (
                    cue.label,
                    prev_pol + cue.polarity,
                    list(dict.fromkeys([*prev_terms, *cue.matched_terms])),
                )

        for key, (label, pol_sum, terms) in seen_in_item.items():
            if abs(pol_sum) < 1e-6:
                continue
            pol = 1.0 if pol_sum > 0 else -1.0
            scale = pos_scale if pol > 0 else neg_scale
            if scale <= 0.0:
                continue
            labels[key] = label
            raw_scores[key] = raw_scores.get(key, 0.0) + pol * scale
            evidence.setdefault(key, []).append(f"{name} ({', '.join(terms[:3])})")

    affinities = {
        key: round(math.tanh(val), 4)
        for key, val in raw_scores.items()
        if abs(val) > 1e-6
    }
    return ContextualStylingProfile(affinities=affinities, evidence=evidence, labels=labels)


def load_styling_usage_preferences(session: Optional[Session]) -> ContextualStylingProfile:
    """Load and compute styling/usage affinities from ``WardrobeItem`` rows in ``session``."""
    if session is None:
        return ContextualStylingProfile()
    items = session.scalars(select(WardrobeItem)).all()
    return learn_styling_usage_preferences(items)


def _compute_styling_usage_adjustment(
    product: Product,
    blob: str,
    styling_prefs: Optional[ContextualStylingProfile],
) -> tuple[float, list[str]]:
    if styling_prefs is None or not styling_prefs.affinities:
        return 0.0, []

    cat = (product.category or "").strip().lower()
    pos_matches: list[tuple[str, str, float, int]] = []
    neg_matches: list[tuple[str, str, float, int]] = []

    for key, val in styling_prefs.affinities.items():
        spec = STYLING_USAGE_SPECS.get(key)
        if spec is None:
            continue
        label, _, prod_kws, cats = spec
        if cats and cat and cat not in cats:
            continue
        hits = [kw for kw in prod_kws if _term_matches(blob, kw)]
        if not hits:
            continue
        if val >= 0.30:
            pos_matches.append((key, label, val, len(hits)))
        elif val <= -0.30:
            neg_matches.append((key, label, val, len(hits)))

    if pos_matches and (
        not neg_matches
        or max(m[2] for m in pos_matches) >= max(abs(m[2]) for m in neg_matches)
    ):
        pos_matches.sort(key=lambda m: (-m[2], -m[3], m[0]))
        _, best_label, best_val, best_hits = pos_matches[0]
        delta = round(min(10.0, 8.0 * best_val + (1.5 if best_hits >= 2 else 0.0)), 1)
        return delta, [f"Matches Styling Note ({best_label})"]

    if neg_matches:
        neg_matches.sort(key=lambda m: (m[2], -m[3], m[0]))
        _, worst_label, worst_val, _ = neg_matches[0]
        delta = round(max(-7.0, 6.0 * worst_val), 1)
        return delta, [f"Styling Caution ({worst_label})"]

    return 0.0, []


def _compute_contextual_fabric_adjustment(
    product: Product,
    fabric_affinities: Optional[ContextualFabricProfile],
) -> tuple[float, list[str]]:
    if fabric_affinities is None or not fabric_affinities.affinities:
        return 0.0, []

    ctx_key, ctx_label = _category_context(product.category)
    if ctx_key == "other":
        return 0.0, []

    fabric_text = " ".join(
        part for part in (product.fabric or "", product.title or "", product.description or "") if part
    )
    prod_traits = _extract_fabric_traits(fabric_text)
    if not prod_traits:
        return 0.0, []

    pos_vals: list[tuple[str, float]] = []
    neg_vals: list[tuple[str, float]] = []
    for trait in prod_traits:
        val = fabric_affinities.affinities.get((ctx_key, trait), 0.0)
        if val >= 0.30:
            pos_vals.append((trait, val))
        elif val <= -0.30:
            neg_vals.append((trait, val))

    if pos_vals and (not neg_vals or max(v for _, v in pos_vals) >= max(abs(v) for _, v in neg_vals)):
        strongest = max(v for _, v in pos_vals)
        lounge_offset = 4.5 if (ctx_key == "loungewear" and any(t == "soft_plush_fleece" for t, _ in pos_vals)) else 0.0
        delta = round(min(16.0, 12.0 * strongest + lounge_offset), 1)
        return delta, [f"Matches Loved Fabric Feel ({ctx_label})"]

    if neg_vals:
        strongest_neg = min(v for _, v in neg_vals)
        delta = round(max(-12.0, 10.0 * strongest_neg), 1)
        return delta, [f"Fabric Feel Caution ({ctx_label})"]

    return 0.0, []


def _compute_fit_subscore(
    product: Product,
    blob: str,
    fit_profile: FitProfile,
) -> tuple[float, list[str]]:
    score = 55.0
    badges: list[str] = []
    cat = (product.category or "other").lower()
    fit_cat = _FIT_CATEGORY_FALLBACK.get(cat, cat)
    target = fit_profile.targets.get(fit_cat)

    avail = _normalize_size_set(product.sizes_available)
    if target and target.recommended_sizes and avail:
        rec = _normalize_size_set(target.recommended_sizes)
        if avail & rec:
            score += 20.0
        else:
            score -= 18.0

    is_bottom = cat in WARM_THIGH_SENSITIVE_CATEGORIES
    cut = detect_cut(f"{product.title} {product.description or ''}")

    if is_bottom:
        thigh_friendly = any(kw in blob for kw in _THIGH_FRIENDLY_KEYWORDS) or cut in {"relaxed", "athletic"}
        thigh_check = any(kw in blob for kw in _THIGH_CHECK_KEYWORDS) or cut in {"skinny", "slim"}

        has_bind_flag = False
        if not thigh_friendly and cat in (TROUSER_CATEGORIES - {"shorts"}) and cut in THIGH_AT_W32:
            lo, hi = THIGH_AT_W32[cut]
            est_thigh = (lo + hi) / 2.0
            flags = fit_profile.evaluate_garment(fit_cat, measurements={"thigh": est_thigh})
            has_bind_flag = any(
                f.severity == "warning" or "bind" in f.message.lower() or "tight" in f.message.lower()
                for f in flags
            )

        if thigh_check or has_bind_flag:
            score -= 22.0
            badges.append("Check Thigh Room")
        elif thigh_friendly:
            score += 22.0
            badges.append("Thigh-Friendly Cut")
    else:
        if any(kw in blob for kw in ("skinny fit", "super slim", "compression")):
            score -= 10.0
        elif any(kw in blob for kw in ("regular fit", "relaxed", "4-way stretch", "four-way stretch")):
            score += 10.0

    return float(np.clip(score, 0.0, 100.0)), badges


def _compute_deal_subscores(
    product: Product,
    blob: str,
    pb: PriceBreakdown,
    low_90d: Optional[float],
    sources_cfg: SourcesConfig,
    *,
    high_90d: Optional[float] = None,
    price_obs_count: Optional[int] = None,
) -> tuple[float, float, float, float, bool]:
    # 1) Percentage off RRP (using effective price so student promo boosts real discount)
    rrp_sub = float(np.clip((pb.total_discount_pct / 60.0) * 100.0, 0.0, 100.0))

    # 2) Proximity to 90-day historical low (only award 100.0 with >=2 obs & a higher historical price)
    obs = int(price_obs_count or 0)
    best_obs = min(pb.effective_price, pb.sticker_price)
    if low_90d is None or low_90d <= 0 or obs < 2:
        low_sub = 60.0 if pb.is_on_sale else 50.0
        is_verified_90d_low = False
    elif best_obs <= low_90d + 1e-6:
        has_higher_history = high_90d is not None and high_90d > low_90d + 1e-6
        if has_higher_history:
            low_sub = 100.0
            is_verified_90d_low = True
        else:
            low_sub = 60.0 if pb.is_on_sale else 50.0
            is_verified_90d_low = False
    else:
        ratio_above = (best_obs - low_90d) / low_90d
        low_sub = float(np.clip(100.0 * (1.0 - ratio_above / 0.50), 0.0, 100.0))
        is_verified_90d_low = False

    # 3) Student promo savings
    if pb.student_code_applied:
        promo_sub = float(np.clip((pb.student_discount_pct / 15.0) * 100.0, 0.0, 100.0))
        if pb.is_on_sale:
            promo_sub = min(100.0, promo_sub + 25.0)
    else:
        promo_sub = 0.0

    # 4) Fabric-tier value relative to category reference price
    cat = (product.category or "other").lower()
    ref_price = _CATEGORY_REF_PRICES.get(cat, 55.0)
    price_ratio = pb.effective_price / ref_price if pb.effective_price > 0 else 1.0
    value_score = float(np.clip(75.0 - 30.0 * (price_ratio - 0.7), 10.0, 90.0))

    prem_hits = sum(1 for kw in _PREMIUM_FABRIC_KEYWORDS if kw in blob)
    value_score += min(25.0, prem_hits * 10.0)
    if any(kw in blob for kw in ("100% acrylic", "acrylic")):
        value_score -= 15.0

    src_tier = next(
        (s.tier for s in sources_cfg.whitelisted_sources if s.name.lower() == product.source_name.lower()),
        "",
    )
    value_score += _SOURCE_TIER_BONUS.get(src_tier, 5.0)
    fabric_value_sub = float(np.clip(value_score, 0.0, 100.0))

    return rrp_sub, low_sub, promo_sub, fabric_value_sub, is_verified_90d_low


# ---------------------------------------------------------------------------
# Buckets, badges & product scoring
# ---------------------------------------------------------------------------
def classify_bucket(goodness_score: float, deal_score: float) -> Bucket:
    """Classify an item into Unicorn, Grail, Steal, or Standard."""
    if goodness_score >= 78.0 and deal_score >= 75.0:
        return "Unicorn"
    if goodness_score >= 76.0 and deal_score < 75.0:
        return "Grail"
    if deal_score >= 75.0 and 55.0 <= goodness_score < 78.0:
        return "Steal"
    return "Standard"


def predict_vfm_utility(
    goodness_score: float,
    deal_score: float,
    weights: Optional[LearnedWeights] = None,
) -> float:
    """Return personalized Value-for-Money score (0-100) from ``LearnedWeights``."""
    wg = weights.w_goodness if weights else 0.5
    wd = weights.w_deal if weights else 0.5
    total = wg + wd
    if total <= 1e-9:
        wg, wd = 0.5, 0.5
    else:
        wg, wd = wg / total, wd / total
    return round(float(np.clip(wg * goodness_score + wd * deal_score, 0.0, 100.0)), 1)


_LEARNED_TRAIT_ALIASES: dict[str, tuple[str, ...]] = {
    "quarter zip": ("quarter zip", "quarter-zip", "1/4 zip", "quarterzip"),
    "half zip": ("half zip", "half-zip", "1/2 zip", "halfzip"),
    "slim fit": (
        "slim fit",
        "slim-fit",
        "slim cut",
        "skinny fit",
        "skinny",
        "muscle fit",
        "super slim",
        "compression",
    ),
    "boxy fit": (
        "boxy fit",
        "boxy",
        "oversized",
        "baggy",
        "drop shoulder",
        "dropped shoulder",
        "slouchy",
    ),
    "large logo": (
        "large logo",
        "big logo",
        "large chest logo",
        "chest logo",
        "oversized logo",
        "graphic logo",
        "bold logo",
        "crest logo",
        "logo print",
        "large graphic",
        "graphic print",
        "graphic",
    ),
    "back graphic": (
        "back graphic",
        "back print",
        "printed back",
        "graphic back",
        "rear graphic",
        "rear print",
        "back logo",
        "loud back",
        "on the back",
        "back detail",
    ),
    "cropped": ("cropped", "crop fit", "boxy crop"),
    "longline": ("longline", "long-line", "oversized length"),
    "fleece": ("fleece", "brushback", "brushed back", "sherpa", "borg"),
    "polyester": ("polyester",),
}

_REASON_CAT_LABELS: dict[str, str] = {
    "knitwear_top": "knitwear",
    "shirts": "shirts",
    "shirt": "shirts",
    "outerwear": "outerwear",
    "smart_trousers": "smart trousers",
    "track_pants": "track pants",
    "chinos": "chinos",
    "jeans": "jeans",
    "shorts": "shorts",
    "footwear": "footwear",
    "hoodie_sweatshirt": "sweatshirts",
    "sweatshirt_hoodie": "sweatshirts",
    "tshirt": "t-shirts",
    "polo": "polos",
    "base_layer": "base layers",
    "tracksuit": "tracksuits",
    "accessories": "accessories",
}


def load_learned_preference_rules(session: Optional[Session]) -> list[LearnedPreferenceRule]:
    """Load persisted Pass-learned preference rules from ``session``."""
    if session is None:
        return []
    return list(
        session.scalars(
            select(LearnedPreferenceRule).order_by(LearnedPreferenceRule.id.asc())
        ).all()
    )


def _single_trait_part_matches(part: str, product: Product, blob: str) -> bool:
    clean = part.strip().lower()
    if not clean:
        return False
    cat_words = (product.category or "").replace("_", " ").lower()
    search_space = f"{blob} {cat_words}".strip()
    variants = _LEARNED_TRAIT_ALIASES.get(clean, (clean,))
    if any(_term_matches(search_space, var) for var in variants):
        return True
    if clean == "slim fit" and any(
        _term_matches(product.title or "", tok) for tok in ("slim", "skinny", "muscle")
    ):
        return True
    return False


def _trait_matches_product(target_value: str, product: Product, blob: str) -> bool:
    parts = [p.strip() for p in target_value.split("+") if p.strip()]
    if not parts:
        return False
    return all(_single_trait_part_matches(p, product, blob) for p in parts)


def _norm_rule_category(cat: Optional[str]) -> str:
    low = (cat or "").strip().lower()
    if low == "sweatshirt_hoodie":
        return "hoodie_sweatshirt"
    if low == "shirt":
        return "shirts"
    return low


def _evaluate_learned_preference_rules(
    product: Product,
    blob: str,
    pb: PriceBreakdown,
    rules: Sequence[LearnedPreferenceRule],
) -> tuple[float, float, list[str]]:
    if not rules:
        return 0.0, 0.0, []

    g_delta = 0.0
    d_delta = 0.0
    badges: list[str] = []
    aff_haystack = _affinity_haystack(product)
    prod_cat = _norm_rule_category(product.category)
    ref_price = _CATEGORY_REF_PRICES.get((product.category or "other").lower(), 55.0)

    for rule in rules:
        rtype = (rule.rule_type or "").strip()
        target = (rule.target_value or "").strip()
        if not rtype or not target:
            continue
        weight = float(rule.weight or -12.0)

        if rtype == "avoid_brand":
            if _brand_matches(aff_haystack, target):
                g_delta += -abs(weight)
                badge = f"Avoided Brand: {target}"
                if badge not in badges:
                    badges.append(badge)
        elif rtype == "avoid_category":
            if prod_cat and prod_cat == _norm_rule_category(target):
                g_delta += -abs(weight)
                badge = f"Avoided Category: {target.replace('_', ' ')}"
                if badge not in badges:
                    badges.append(badge)
        elif rtype == "avoid_trait":
            if _trait_matches_product(target, product, blob):
                g_delta += -abs(weight)
                badge = f"Pass Rule: Avoid {target}"
                if badge not in badges:
                    badges.append(badge)
        elif rtype == "prefer_trait":
            if _trait_matches_product(target, product, blob):
                g_delta += abs(weight)
                badge = f"Preferred Trait: {target}"
                if badge not in badges:
                    badges.append(badge)
        elif rtype == "max_price_ratio":
            try:
                max_ratio = float(target)
            except ValueError:
                max_ratio = 0.75
            if pb.rrp > 0:
                price_ratio = pb.effective_price / pb.rrp
            else:
                price_ratio = pb.effective_price / ref_price if ref_price > 0 else 1.0
            if price_ratio > max_ratio + 1e-6 and pb.effective_price > ref_price * max_ratio:
                d_delta += -abs(weight)
                if "Price Rule: Wants Deeper Discount" not in badges:
                    badges.append("Price Rule: Wants Deeper Discount")

    return (
        round(float(np.clip(g_delta, -35.0, 20.0)), 1),
        round(float(np.clip(d_delta, -25.0, 10.0)), 1),
        badges[:4],
    )


def _concise_fabric_snippet(fabric: Optional[str]) -> Optional[str]:
    clean = re.sub(r"\s+", " ", (fabric or "").strip())
    if not clean:
        return None
    part = re.split(r"[|;•]+", clean)[0].strip()
    if len(part) > 30:
        sub = part.split(",")[0].strip()
        part = sub if 4 <= len(sub) <= 30 else part[:27].rstrip() + "…"
    return part or None


def _build_match_reason(
    product: Product,
    pb: PriceBreakdown,
    fit_profile: FitProfile,
    visual_sub: float,
    cos_sim: Optional[float],
    affinity_delta: float,
    affinity_badges: Sequence[str],
    matched_details: Sequence[str],
    badges: Sequence[str],
    is_verified_90d_low: bool,
    goodness_score: float,
    wardrobe_items: Optional[Sequence[WardrobeItem]] = None,
) -> str:
    cat_key = (product.category or "other").strip().lower()
    prod_ctx = _category_context(product.category)[0]
    title_low = (product.title or "").lower()
    if "overshirt" in title_low or "shacket" in title_low:
        cat_noun = "overshirts"
    else:
        cat_noun = _REASON_CAT_LABELS.get(cat_key, cat_key.replace("_", " "))

    segments: list[str] = []
    used_detail = False

    # 1) Strongest positive wardrobe/affinity/visual/style anchor
    prod_brand_text = " ".join(
        part for part in (product.brand or "", product.source_name or "") if part
    ).lower()
    matched_wi: list[tuple[int, str]] = []
    same_cat_wi: list[tuple[int, str]] = []
    for wi in wardrobe_items or ():
        rating = int(getattr(wi, "rating", 4) or 4)
        if rating < 4:
            continue
        wi_brand = (getattr(wi, "brand", None) or "").strip()
        wi_ctx = _category_context(getattr(wi, "category", None))[0]
        if wi_ctx == prod_ctx:
            same_cat_wi.append((rating, wi_brand))
        if wi_brand and wi_brand.lower() not in {"unknown", "unknown brand"}:
            if prod_brand_text and (
                _brand_matches(prod_brand_text, wi_brand)
                or (
                    product.brand
                    and _brand_matches(wi_brand.lower(), product.brand)
                )
            ):
                matched_wi.append((rating, product.brand or wi_brand))

    if matched_wi:
        top_rating = max(r for r, _ in matched_wi)
        brand_label = (product.brand or matched_wi[0][1]).strip()
        segments.append(f"Matches your {top_rating}★ {brand_label} {cat_noun}")
    elif affinity_delta > 0 and affinity_badges:
        ab = affinity_badges[0]
        ab_clean = re.sub(r"^(?:Loved|Liked)\s+(?:Range|Brand):\s*", "", ab).strip()
        segments.append(f"Matches your loved {ab_clean}")
    elif cos_sim is not None and visual_sub >= 55.0:
        vis_pct = int(round(max(55.0, min(99.0, visual_sub))))
        anchor_noun = cat_noun if same_cat_wi else "wardrobe anchors"
        prefix = "High visual match" if vis_pct >= 72 else "Visual match"
        segments.append(f"{prefix} ({vis_pct}%) to your {anchor_noun}")
    elif matched_details:
        segments.append(f"Matches preferred {matched_details[0]}")
        used_detail = True
    elif same_cat_wi:
        top_rating = max(r for r, _ in same_cat_wi)
        named = [
            b
            for _, b in sorted(same_cat_wi, key=lambda x: -x[0])
            if b and b.lower() not in {"unknown", "unknown brand"}
        ]
        if named:
            uniq_brands = list(dict.fromkeys(named))[:2]
            segments.append(f"Similar to your {top_rating}★ {' & '.join(uniq_brands)} {cat_noun}")
        else:
            segments.append(f"Matches your {top_rating}★ {cat_noun}")

    # 2) Fabric / detail / comfort signal
    fab_snip = _concise_fabric_snippet(product.fabric)
    if fab_snip:
        segments.append(fab_snip)
    elif "Breathable / Sweat-Safe" in badges:
        segments.append("Breathable weave")
    elif matched_details and not used_detail:
        segments.append(f"{matched_details[0].title()} detail")
    elif "Thigh-Friendly Cut" in badges:
        segments.append("Thigh-friendly cut")

    # 3) Size match & deal highlight
    matched_sizes = matching_sizes_for_product(product, fit_profile)
    if matched_sizes:
        segments.append(f"Your size {matched_sizes[0]}")

    if len(segments) < 3:
        if pb.student_code_applied:
            segments.append(f"-{int(round(pb.student_discount_pct))}% student discount")
        elif is_verified_90d_low and pb.effective_price > 0:
            segments.append("At 90-day low")
        elif pb.total_discount_pct >= 15.0:
            segments.append(f"{int(round(pb.total_discount_pct))}% off RRP")

    if not segments:
        if goodness_score >= 55.0:
            segments.append(f"Matches your {cat_noun} profile")
        else:
            segments.append("Catalog match")

    return " • ".join(segments[:3])


def score_product(
    product: Product,
    *,
    session: Optional[Session] = None,
    profile: Optional[ProfileConfig] = None,
    discounts_cfg: Optional[DiscountsConfig] = None,
    sources_cfg: Optional[SourcesConfig] = None,
    fit_profile: Optional[FitProfile] = None,
    taste_centroid: Optional[np.ndarray] = None,
    low_90d: Optional[float] = None,
    high_90d: Optional[float] = None,
    price_obs_count: Optional[int] = None,
    weights: Optional[LearnedWeights] = None,
    fabric_affinities: Optional[ContextualFabricProfile] = None,
    fit_note_prefs: Optional[ContextualFitNotesProfile] = None,
    styling_prefs: Optional[ContextualStylingProfile] = None,
    learned_rules: Optional[Sequence[LearnedPreferenceRule]] = None,
    wardrobe_items: Optional[Sequence[WardrobeItem]] = None,
    persist: bool = True,
) -> ScoredProduct:
    """Compute Goodness (G), Deal (D), effective price, bucket & soft badges for one product."""
    prof = profile or load_profile()
    disc = discounts_cfg or load_discounts()
    srcs = sources_cfg or load_sources()
    if wardrobe_items is None and session is not None:
        wardrobe_items = session.scalars(select(WardrobeItem)).all()
    fp = fit_profile or deduce_fit_profile(
        prof,
        wardrobe_items=wardrobe_items,
    )

    if (
        (low_90d is None or price_obs_count is None or (low_90d is not None and high_90d is None))
        and session is not None
        and product.id is not None
    ):
        s_low, s_high, s_cnt = get_90_day_price_stats(session, product.id)
        if low_90d is None:
            low_90d = s_low
        if high_90d is None:
            high_90d = s_high
        if price_obs_count is None:
            price_obs_count = s_cnt

    if weights is None and session is not None:
        weights = session.execute(
            select(LearnedWeights).where(LearnedWeights.name == "default")
        ).scalar_one_or_none()

    if taste_centroid is None and weights is not None:
        taste_centroid = bytes_to_embedding(weights.taste_embedding)

    if fabric_affinities is None and session is not None:
        fabric_affinities = load_contextual_fabric_affinities(session)

    if fit_note_prefs is None and session is not None:
        fit_note_prefs = load_fit_note_preferences(session)

    if styling_prefs is None and session is not None:
        styling_prefs = load_styling_usage_preferences(session)

    if learned_rules is None and session is not None:
        learned_rules = load_learned_preference_rules(session)

    sticker = float(product.current_price or 0.0)
    pb = calculate_effective_price(
        sticker_price=sticker,
        rrp=product.rrp,
        brand=product.brand,
        source_name=product.source_name,
        discounts_cfg=disc,
    )

    blob = _product_text_blob(product)

    # Goodness (G) components
    cos_sim = compute_visual_similarity(product, taste_centroid)
    if cos_sim is None:
        visual_sub = 50.0
    else:
        # Calibrated FashionSigLIP image-image cosines [0.45, 0.80] -> [0, 100]
        visual_sub = float(np.clip(((cos_sim - 0.45) / 0.35) * 100.0, 0.0, 100.0))

    style_sub, matched_details = _compute_style_subscore(product, blob, prof)
    fabric_sub, fabric_badges = _compute_fabric_subscore(product, blob)
    fit_sub, fit_badges = _compute_fit_subscore(product, blob, fp)
    affinity_delta, affinity_badges = _compute_brand_affinity(product, prof)
    fabric_affinity_delta, fabric_affinity_badges = _compute_contextual_fabric_adjustment(
        product, fabric_affinities
    )
    fit_notes_delta, fit_note_badges = evaluate_product_fit_notes(
        product.category, blob, fit_note_prefs
    )
    styling_delta, styling_badges = _compute_styling_usage_adjustment(
        product, blob, styling_prefs
    )
    learned_g_delta, learned_d_delta, learned_rule_badges = _evaluate_learned_preference_rules(
        product, blob, pb, learned_rules or ()
    )

    goodness = round(
        float(
            np.clip(
                0.35 * visual_sub
                + 0.25 * style_sub
                + 0.20 * fabric_sub
                + 0.20 * fit_sub
                + affinity_delta
                + fabric_affinity_delta
                + fit_notes_delta
                + styling_delta
                + learned_g_delta,
                0.0,
                100.0,
            )
        ),
        1,
    )

    # Deal (D) components
    rrp_sub, low_sub, promo_sub, fabric_val_sub, is_verified_90d_low = _compute_deal_subscores(
        product,
        blob,
        pb,
        low_90d,
        srcs,
        high_90d=high_90d,
        price_obs_count=price_obs_count,
    )
    deal = round(
        float(
            np.clip(
                0.45 * rrp_sub
                + 0.25 * low_sub
                + 0.15 * promo_sub
                + 0.15 * fabric_val_sub
                + learned_d_delta,
                0.0,
                100.0,
            )
        ),
        1,
    )

    bucket = classify_bucket(goodness, deal)

    # Assemble non-destructive soft context badges
    badges: list[str] = []
    for b in [
        *affinity_badges,
        *learned_rule_badges,
        *fabric_affinity_badges,
        *fit_note_badges,
        *styling_badges,
        *fabric_badges,
        *fit_badges,
    ]:
        if b not in badges:
            badges.append(b)
    if pb.student_code_applied:
        badges.append("Student Code Applied")
    if is_verified_90d_low and sticker > 0:
        badges.append("At 90-Day Low")
    if matched_details:
        badges.append("Preferred Collar / Detail")
    if ("Warm / Loungewear Only" in badges or (product.category or "").lower() in {"outerwear", "knitwear_top"}) and deal >= 65.0:
        badges.append("Off-Season Steal")

    vfm = predict_vfm_utility(goodness, deal, weights)
    match_reason = _build_match_reason(
        product=product,
        pb=pb,
        fit_profile=fp,
        visual_sub=visual_sub,
        cos_sim=cos_sim,
        affinity_delta=affinity_delta,
        affinity_badges=affinity_badges,
        matched_details=matched_details,
        badges=badges,
        is_verified_90d_low=is_verified_90d_low,
        goodness_score=goodness,
        wardrobe_items=wardrobe_items,
    )

    if persist:
        product.goodness_score = goodness
        product.deal_score = deal
        preserved = [
            str(t) for t in (product.tags or []) if not _is_generated_badge(str(t))
        ]
        product.tags = list(dict.fromkeys([*preserved, *badges]))
        if session is not None:
            session.flush()

    return ScoredProduct(
        product_id=product.id or 0,
        title=product.title,
        brand=product.brand,
        source_name=product.source_name,
        category=product.category,
        goodness_score=goodness,
        deal_score=deal,
        bucket=bucket,
        price_breakdown=pb,
        badges=badges,
        visual_similarity=round(cos_sim, 4) if cos_sim is not None else None,
        low_90d=low_90d,
        vfm_utility=vfm,
        subscores={
            "visual": round(visual_sub, 1),
            "style": round(style_sub, 1),
            "fabric": round(fabric_sub, 1),
            "fit": round(fit_sub, 1),
            "brand_affinity": round(affinity_delta, 1),
            "fabric_affinity": round(fabric_affinity_delta, 1),
            "fit_notes_adj": round(fit_notes_delta, 1),
            "styling_notes_adj": round(styling_delta, 1),
            "learned_rules_g": round(learned_g_delta, 1),
            "learned_rules_d": round(learned_d_delta, 1),
            "rrp_discount": round(rrp_sub, 1),
            "historical_low": round(low_sub, 1),
            "student_promo": round(promo_sub, 1),
            "fabric_value": round(fabric_val_sub, 1),
        },
        match_reason=match_reason,
    )


def score_all_products(
    session: Session,
    *,
    embed_missing: bool = True,
    anchor_dir: Path = DEFAULT_ANCHOR_DIR,
    cache_path: Path = DEFAULT_CACHE_PATH,
    vision_engine: Optional[FashionSigLIPEngine] = None,
) -> list[ScoredProduct]:
    """Embed missing anchor/product images and score every product in ``session``."""
    prof = load_profile()
    disc = load_discounts()
    srcs = load_sources()
    wardrobe_items = session.scalars(select(WardrobeItem)).all()
    fp = deduce_fit_profile(prof, wardrobe_items=wardrobe_items)

    taste_centroid = get_positive_taste_centroid(
        session, anchor_dir=anchor_dir, cache_path=cache_path, engine=vision_engine
    )
    products = session.scalars(select(Product).order_by(Product.id)).all()
    if embed_missing and products:
        embed_products_batch(
            products, session=session, cache_path=cache_path, engine=vision_engine
        )

    stats_map = get_90_day_price_stats_map(session)
    weights = session.execute(
        select(LearnedWeights).where(LearnedWeights.name == "default")
    ).scalar_one_or_none()
    fabric_affinities = load_contextual_fabric_affinities(session)
    fit_note_prefs = load_fit_note_preferences(session)
    styling_prefs = load_styling_usage_preferences(session)
    learned_rules = load_learned_preference_rules(session)

    scored = [
        score_product(
            p,
            session=session,
            profile=prof,
            discounts_cfg=disc,
            sources_cfg=srcs,
            fit_profile=fp,
            taste_centroid=taste_centroid,
            low_90d=stats_map[p.id][0] if p.id in stats_map else None,
            high_90d=stats_map[p.id][1] if p.id in stats_map else None,
            price_obs_count=stats_map[p.id][2] if p.id in stats_map else 0,
            weights=weights,
            fabric_affinities=fabric_affinities,
            fit_note_prefs=fit_note_prefs,
            styling_prefs=styling_prefs,
            learned_rules=learned_rules,
            wardrobe_items=wardrobe_items,
            persist=True,
        )
        for p in products
    ]
    session.flush()
    return scored


# ---------------------------------------------------------------------------
# Adaptive feedback & VfM loop (Rocchio + Logistic Regression)
# ---------------------------------------------------------------------------
def _compute_anchor_centroid(
    session: Session,
    *,
    anchor_dir: Path = DEFAULT_ANCHOR_DIR,
    cache_path: Path = DEFAULT_CACHE_PATH,
    profile: Optional[ProfileConfig] = None,
    vision_engine: Optional[FashionSigLIPEngine] = None,
) -> Optional[np.ndarray]:
    weighted_vecs = compute_weighted_anchor_vectors(
        session,
        anchor_dir=anchor_dir,
        cache_path=cache_path,
        profile=profile,
        engine=vision_engine,
    )
    weighted_vecs.extend(
        compute_weighted_wishlist_vectors(session, weight=WISHLIST_TASTE_WEIGHT)
    )
    if not weighted_vecs:
        return None
    acc = np.zeros_like(weighted_vecs[0][0], dtype=np.float32)
    for vec, weight in weighted_vecs:
        acc += float(weight) * l2_normalize(vec)
    if float(np.linalg.norm(acc)) <= 1e-12:
        return None
    return l2_normalize(acc)


def update_rocchio_taste_vector(
    session: Session,
    *,
    alpha: float = 0.65,
    beta: float = 0.45,
    gamma: float = 0.25,
    anchor_dir: Path = DEFAULT_ANCHOR_DIR,
    cache_path: Path = DEFAULT_CACHE_PATH,
    profile: Optional[ProfileConfig] = None,
    vision_engine: Optional[FashionSigLIPEngine] = None,
) -> Optional[np.ndarray]:
    """Recompute the user's Rocchio taste centroid from anchors + feedback history."""
    lw = session.execute(
        select(LearnedWeights).where(LearnedWeights.name == "default")
    ).scalar_one_or_none()
    if lw is None:
        lw = LearnedWeights(name="default")
        session.add(lw)
        session.flush()

    anchor_centroid = _compute_anchor_centroid(
        session,
        anchor_dir=anchor_dir,
        cache_path=cache_path,
        profile=profile,
        vision_engine=vision_engine,
    )
    base_vec = anchor_centroid

    rows = session.execute(
        select(UserFeedback, Product).join(Product, UserFeedback.product_id == Product.id)
    ).all()

    pos_vecs: list[np.ndarray] = []
    neg_vecs: list[np.ndarray] = []
    has_explicit_trait_pass = False

    for fb, prod in rows:
        vec = bytes_to_embedding(prod.embedding)
        if vec is None:
            continue
        vec = l2_normalize(vec)
        if fb.action == FeedbackAction.OWNED:
            pos_vecs.append(vec * 1.5)
        elif fb.action == FeedbackAction.SAVE:
            pos_vecs.append(vec * WISHLIST_TASTE_WEIGHT)
        elif fb.action == FeedbackAction.PASS:
            reason = (fb.reason or "").strip().lower()
            code_head = reason.split(":", 1)[0].strip()
            if code_head == "already_have_similar":
                continue
            # Visual/trait passes push the taste vector harder (-0.35 repulsion) than pure price passes
            if code_head == "overpriced":
                neg_vecs.append(vec * 0.25)
            elif code_head in _PASS_STYLE_REASONS or (
                reason and code_head not in {"other", "overpriced", "already_have_similar"}
            ):
                has_explicit_trait_pass = True
                neg_vecs.append(vec * 1.0)
            else:
                neg_vecs.append(vec * 1.0)

    if base_vec is None and not pos_vecs:
        return get_positive_taste_centroid(
            session,
            recompute=True,
            anchor_dir=anchor_dir,
            cache_path=cache_path,
            profile=profile,
            engine=vision_engine,
        )

    dim = base_vec.size if base_vec is not None else pos_vecs[0].size
    updated = np.zeros(dim, dtype=np.float32)
    if base_vec is not None:
        updated += alpha * l2_normalize(base_vec)
    if pos_vecs:
        pos_mean = l2_normalize(np.mean(np.stack(pos_vecs, axis=0), axis=0))
        updated += beta * pos_mean
    if neg_vecs:
        neg_mean = l2_normalize(np.mean(np.stack(neg_vecs, axis=0), axis=0))
        effective_gamma = max(gamma, 0.35) if has_explicit_trait_pass else gamma
        updated -= effective_gamma * neg_mean

    if float(np.linalg.norm(updated)) <= 1e-9:
        updated = base_vec if base_vec is not None else pos_vecs[0]

    normed = l2_normalize(updated)
    lw.taste_embedding = embedding_to_bytes(normed)
    session.flush()
    return normed


def fit_vfm_weights(session: Session) -> LearnedWeights:
    """Fit a regularized logistic regression curve over ``(G, D)`` feedback pairs."""
    lw = session.execute(
        select(LearnedWeights).where(LearnedWeights.name == "default")
    ).scalar_one_or_none()
    if lw is None:
        lw = LearnedWeights(name="default")
        session.add(lw)
        session.flush()

    fb_rows = session.scalars(
        select(UserFeedback).order_by(UserFeedback.created_at, UserFeedback.id)
    ).all()
    if not fb_rows:
        return lw

    # Weak symmetric priors guarantee 2-class stability & clean convergence for small N
    features: list[list[float]] = [
        [0.85, 0.85],
        [0.20, 0.20],
        [0.80, 0.25],
        [0.25, 0.80],
    ]
    labels: list[int] = [1, 0, 1, 0]
    sample_weights: list[float] = [0.5, 0.5, 0.15, 0.15]

    for fb in fb_rows:
        g = float(fb.goodness_at_time if fb.goodness_at_time is not None else 50.0) / 100.0
        d = float(fb.deal_at_time if fb.deal_at_time is not None else 50.0) / 100.0
        reason = (fb.reason or "").strip().lower()

        if fb.action in (FeedbackAction.SAVE, FeedbackAction.OWNED):
            features.append([g, d])
            labels.append(1)
            sample_weights.append(1.5 if fb.action == FeedbackAction.OWNED else 1.0)
        elif fb.action == FeedbackAction.PASS:
            features.append([g, d])
            labels.append(0)
            sample_weights.append(1.0)
            code_head = reason.split(":", 1)[0].strip()
            # Reason-aware counterfactual signal:
            # - "overpriced" implies D was too low for that G -> value Deal more
            # - explicit trait/style reasons imply G was too low -> value Goodness more
            if code_head == "overpriced":
                features.append([g, min(1.0, d + 0.35)])
                labels.append(1)
                sample_weights.append(0.8)
            elif code_head in _PASS_STYLE_REASONS or (
                reason and code_head not in {"other", "overpriced", "already_have_similar"}
            ):
                features.append([min(1.0, g + 0.35), d])
                labels.append(1)
                sample_weights.append(0.8)

    X = np.asarray(features, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    sw = np.asarray(sample_weights, dtype=np.float64)

    clf = LogisticRegression(C=2.0, solver="lbfgs", max_iter=1000)
    clf.fit(X, y, sample_weight=sw)

    raw_g = max(0.05, float(clf.coef_[0, 0]))
    raw_d = max(0.05, float(clf.coef_[0, 1]))
    denom = raw_g + raw_d
    lw.w_goodness = round(raw_g / denom, 4)
    lw.w_deal = round(raw_d / denom, 4)
    lw.bias = round(float(clf.intercept_[0]), 4)
    session.flush()
    return lw


def record_feedback(
    session: Session,
    product_id: int,
    action: FeedbackAction | str,
    reason: Optional[str] = None,
    *,
    reason_text: Optional[str] = None,
    profile: Optional[ProfileConfig] = None,
    discounts_cfg: Optional[DiscountsConfig] = None,
    sources_cfg: Optional[SourcesConfig] = None,
    anchor_dir: Path = DEFAULT_ANCHOR_DIR,
    cache_path: Path = DEFAULT_CACHE_PATH,
    vision_engine: Optional[FashionSigLIPEngine] = None,
    rescore_products: bool = True,
) -> LearnedWeights:
    """Record user feedback, extract preference rules, update Rocchio, and refit ``LearnedWeights``."""
    act = action if isinstance(action, FeedbackAction) else FeedbackAction(str(action).lower())
    product = session.get(Product, product_id)
    if product is None:
        raise ValueError(f"Product id={product_id} not found")

    if product.goodness_score is None or product.deal_score is None:
        scored = score_product(
            product,
            session=session,
            profile=profile,
            discounts_cfg=discounts_cfg,
            sources_cfg=sources_cfg,
            persist=True,
        )
        g_now = scored.goodness_score
        d_now = scored.deal_score
        eff_price = scored.price_breakdown.effective_price
    else:
        g_now = float(product.goodness_score)
        d_now = float(product.deal_score)
        pb = calculate_effective_price(
            sticker_price=float(product.current_price or 0.0),
            rrp=product.rrp,
            brand=product.brand,
            source_name=product.source_name,
            discounts_cfg=discounts_cfg,
        )
        eff_price = pb.effective_price

    clean_reason = reason.strip() if reason and reason.strip() else None
    clean_text = reason_text.strip() if reason_text and reason_text.strip() else None
    if clean_reason and clean_text:
        stored_reason = f"{clean_reason}: {clean_text}"[:255]
    elif clean_reason or clean_text:
        stored_reason = (clean_reason or clean_text or "")[:255]
    else:
        stored_reason = None

    fb = UserFeedback(
        product_id=product.id,
        action=act,
        reason=stored_reason,
        goodness_at_time=g_now,
        deal_at_time=d_now,
        price_at_time=eff_price,
    )
    session.add(fb)

    if act == FeedbackAction.OWNED:
        existing_wi = session.execute(
            select(WardrobeItem).where(WardrobeItem.product_id == product.id)
        ).scalar_one_or_none()
        if existing_wi is None:
            session.add(
                WardrobeItem(
                    name=product.title,
                    brand=product.brand,
                    category=product.category or "other",
                    fabric_summary=product.fabric,
                    is_benchmark=False,
                    embedding=product.embedding,
                    product_id=product.id,
                )
            )
    elif act == FeedbackAction.PASS:
        product_context = {
            "title": product.title,
            "brand": product.brand,
            "sub_range": None,
            "category": product.category,
            "fabric": product.fabric,
            "colour": None,
        }
        extracted_rules = parse_pass_feedback_reason(
            clean_reason,
            clean_text,
            product_context,
        )
        for rule_dict in extracted_rules:
            r_type = str(rule_dict["rule_type"])
            r_target = str(rule_dict["target_value"])
            r_source = str(rule_dict.get("source_text") or stored_reason or "")
            r_weight = float(rule_dict["weight"])
            existing_rule = session.scalars(
                select(LearnedPreferenceRule).where(
                    LearnedPreferenceRule.rule_type == r_type,
                    func.lower(LearnedPreferenceRule.target_value) == r_target.lower(),
                )
            ).first()
            if existing_rule is not None:
                if r_source:
                    existing_rule.source_text = r_source
                if r_weight < 0:
                    existing_rule.weight = round(
                        max(-25.0, min(float(existing_rule.weight), r_weight) - 2.0), 2
                    )
                else:
                    existing_rule.weight = round(
                        min(15.0, max(float(existing_rule.weight), r_weight) + 1.0), 2
                    )
            else:
                session.add(
                    LearnedPreferenceRule(
                        rule_type=r_type,
                        target_value=r_target,
                        source_text=r_source or None,
                        weight=r_weight,
                    )
                )

    session.flush()

    update_rocchio_taste_vector(
        session,
        anchor_dir=anchor_dir,
        cache_path=cache_path,
        profile=profile,
        vision_engine=vision_engine,
    )
    lw = fit_vfm_weights(session)
    lw.n_updates = int(lw.n_updates or 0) + 1
    session.flush()

    if rescore_products:
        prof = profile or load_profile()
        disc = discounts_cfg or load_discounts()
        srcs = sources_cfg or load_sources()
        wardrobe_items = session.scalars(select(WardrobeItem)).all()
        fp = deduce_fit_profile(prof, wardrobe_items=wardrobe_items)
        centroid = bytes_to_embedding(lw.taste_embedding) if lw.taste_embedding else None
        stats_map = get_90_day_price_stats_map(session)
        fab_aff = load_contextual_fabric_affinities(session)
        fit_prefs = load_fit_note_preferences(session)
        styling_prefs = load_styling_usage_preferences(session)
        learned_rules = load_learned_preference_rules(session)
        for prod in session.scalars(select(Product).order_by(Product.id)).all():
            stat = stats_map.get(prod.id)
            score_product(
                prod,
                session=session,
                profile=prof,
                discounts_cfg=disc,
                sources_cfg=srcs,
                fit_profile=fp,
                taste_centroid=centroid,
                low_90d=stat[0] if stat is not None else None,
                high_90d=stat[1] if stat is not None else None,
                price_obs_count=stat[2] if stat is not None else 0,
                weights=lw,
                fabric_affinities=fab_aff,
                fit_note_prefs=fit_prefs,
                styling_prefs=styling_prefs,
                learned_rules=learned_rules,
                wardrobe_items=wardrobe_items,
                persist=True,
            )
        session.flush()

    return lw
