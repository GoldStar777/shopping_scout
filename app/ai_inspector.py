"""AI Garment Inspector powered by self-healing Gemini Flash model discovery with deterministic offline fallback.

Extracts structured garment metadata (title, brand & sub-range, mapped category,
estimated size, fabric composition & weave description, per-field confidence
scores 0-100, and brief reasoning notes) from a garment photo or product URL.

Privacy rule (AGENT_RULES.md §3):
- NEVER imports or reads ``config/profile.yaml``, ``WardrobeItem``, or any
  personal user stats (``height_cm``, ``weight_kg``, ``waist_inches``, etc.).
- Outbound Gemini requests contain ONLY the single garment image (and optional
  filename hint) or public scraped product metadata.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import sqlite3
import threading
import time
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from typing import Any, Literal, Optional
from urllib.parse import urlparse

import httpx
import numpy as np
from dotenv import load_dotenv
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field, model_validator

from app.config_loader import Source, SourcesConfig, load_sources
from app.fit_engine import (
    BrandSizeGuide,
    canonical_brand_display,
    lookup_builtin_brand_size_guide,
    normalize_brand_key,
    normalize_size_guide_cache_key,
    populate_size_guide_units,
)
from app.ingestor import (
    USER_AGENT,
    ScrapedProduct,
    SourceBlocked,
    _check_block,
    _extract_single_product_from_html,
    canonical_url,
    classify_category,
    default_brand,
    domain_of,
    extract_fabric,
    is_blocked_domain,
    parse_shopify_products,
)
from app.vision_engine import (
    DEFAULT_CACHE_PATH,
    EmbeddingCache,
    FashionSigLIPEngine,
    cosine_similarity,
    get_vision_engine,
    l2_normalize,
)

log = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_PATH = PROJECT_ROOT / ".env"
# Load .env via explicit absolute path (safe inside macOS launchd); override=False preserves test overrides.
load_dotenv(dotenv_path=ENV_PATH, override=False)


def _normalize_model_name(name: Optional[str]) -> str:
    """Normalize a Gemini model identifier by trimming whitespace and any ``models/`` prefix."""
    cleaned = name.strip() if isinstance(name, str) else ""
    if cleaned.lower().startswith("models/"):
        cleaned = cleaned[len("models/") :].strip()
    return cleaned


DEFAULT_GEMINI_MODEL: str = "gemini-3.5-flash-lite"
DEFAULT_GEMINI_FALLBACK_MODEL: str = "gemini-3.8-flash"
DEFAULT_GEMINI_LITE_MODEL: str = "gemini-3.5-flash-lite"
GEMINI_MODEL: str = (
    _normalize_model_name(os.environ.get("GEMINI_MODEL", "")) or DEFAULT_GEMINI_MODEL
)
GEMINI_MODELS: tuple[str, ...] = (GEMINI_MODEL,)
GEMINI_HTTP_TIMEOUT_MS = 12_000
GEMINI_IMAGE_MAX_EDGE_PX: int = 1024
GEMINI_IMAGE_JPEG_QUALITY: int = 85
GEMINI_MODEL_CACHE_PATH: Path = PROJECT_ROOT / "data" / ".gemini_model_cache.json"
GEMINI_MODEL_CACHE_TTL_SECONDS: int = 24 * 60 * 60
INSPECTOR_CACHE_PATH: Path = PROJECT_ROOT / "data" / "inspector_cache.sqlite"
NO_API_KEY_MESSAGE = "No GEMINI_API_KEY found in .env — used local classifier"

VALID_INSPECTOR_CATEGORIES: tuple[str, ...] = (
    "knitwear_top",
    "smart_trousers",
    "track_pants",
    "footwear",
    "outerwear",
    "shirts",
    "jeans",
    "shorts",
    "hoodie_sweatshirt",
    "accessories",
)

InspectorCategory = Literal[
    "knitwear_top",
    "smart_trousers",
    "track_pants",
    "footwear",
    "outerwear",
    "shirts",
    "jeans",
    "shorts",
    "hoodie_sweatshirt",
    "accessories",
]

_CATEGORY_SYNONYMS: dict[str, InspectorCategory] = {
    "knitwear_top": "knitwear_top",
    "knitwear": "knitwear_top",
    "jumper": "knitwear_top",
    "jumpers": "knitwear_top",
    "sweater": "knitwear_top",
    "sweaters": "knitwear_top",
    "cardigan": "knitwear_top",
    "cardigans": "knitwear_top",
    "half_zip": "knitwear_top",
    "half-zip": "knitwear_top",
    "quarter_zip": "knitwear_top",
    "quarter-zip": "knitwear_top",
    "smart_trousers": "smart_trousers",
    "chinos": "smart_trousers",
    "chino": "smart_trousers",
    "trousers": "smart_trousers",
    "trouser": "smart_trousers",
    "slacks": "smart_trousers",
    "pants": "smart_trousers",
    "tailored_trousers": "smart_trousers",
    "track_pants": "track_pants",
    "trackpants": "track_pants",
    "track_bottoms": "track_pants",
    "tracksuit": "track_pants",
    "joggers": "track_pants",
    "jogger": "track_pants",
    "sweatpants": "track_pants",
    "sweat_pants": "track_pants",
    "footwear": "footwear",
    "shoes": "footwear",
    "shoe": "footwear",
    "trainers": "footwear",
    "trainer": "footwear",
    "sneakers": "footwear",
    "sneaker": "footwear",
    "boots": "footwear",
    "boot": "footwear",
    "loafers": "footwear",
    "sandals": "footwear",
    "outerwear": "outerwear",
    "jacket": "outerwear",
    "jackets": "outerwear",
    "coat": "outerwear",
    "coats": "outerwear",
    "gilet": "outerwear",
    "parka": "outerwear",
    "puffer": "outerwear",
    "blazer": "outerwear",
    "mac": "outerwear",
    "windbreaker": "outerwear",
    "harrington": "outerwear",
    "shirts": "shirts",
    "shirt": "shirts",
    "tshirt": "shirts",
    "t-shirt": "shirts",
    "t_shirt": "shirts",
    "tee": "shirts",
    "tees": "shirts",
    "polo": "shirts",
    "polos": "shirts",
    "overshirt": "shirts",
    "overshirts": "shirts",
    "base_layer": "shirts",
    "top": "shirts",
    "tops": "shirts",
    "jeans": "jeans",
    "jean": "jeans",
    "denim": "jeans",
    "shorts": "shorts",
    "short": "shorts",
    "hoodie_sweatshirt": "hoodie_sweatshirt",
    "sweatshirt_hoodie": "hoodie_sweatshirt",
    "hoodie": "hoodie_sweatshirt",
    "hoodies": "hoodie_sweatshirt",
    "sweatshirt": "hoodie_sweatshirt",
    "sweatshirts": "hoodie_sweatshirt",
    "pullover": "hoodie_sweatshirt",
    "fleece": "hoodie_sweatshirt",
    "loungewear": "hoodie_sweatshirt",
    "accessories": "accessories",
    "accessory": "accessories",
    "bag": "accessories",
    "bags": "accessories",
    "backpack": "accessories",
    "cap": "accessories",
    "hat": "accessories",
    "beanie": "accessories",
    "belt": "accessories",
    "scarf": "accessories",
    "wallet": "accessories",
    "sunglasses": "accessories",
}

_CATEGORY_PROMPTS: dict[InspectorCategory, tuple[str, ...]] = {
    "knitwear_top": (
        "a photo of a half-zip sweater",
        "a photo of a men's knitted jumper or cardigan",
    ),
    "smart_trousers": (
        "a photo of men's tailored smart trousers",
        "a photo of men's pleated chinos or dress pants",
    ),
    "track_pants": (
        "a photo of men's athletic track pants",
        "a photo of men's tapered joggers or sweatpants",
    ),
    "footwear": (
        "a photo of men's trainers sneakers",
        "a photo of men's leather shoes or boots",
    ),
    "outerwear": (
        "a photo of a men's plaid overshirt jacket",
        "a photo of a men's quilted jacket coat or bomber",
    ),
    "shirts": (
        "a photo of a men's collared button-down shirt",
        "a photo of a men's polo shirt or t-shirt",
    ),
    "jeans": (
        "a photo of men's jeans",
        "a photo of blue or black denim jeans",
    ),
    "shorts": (
        "a photo of men's casual or athletic shorts",
    ),
    "hoodie_sweatshirt": (
        "a photo of a men's pullover fleece hoodie",
        "a photo of a men's crewneck sweatshirt",
    ),
    "accessories": (
        "a photo of a fashion accessory cap beanie belt bag or scarf",
    ),
}

_CATEGORY_TYPICAL_FABRIC: dict[InspectorCategory, tuple[str, str]] = {
    "knitwear_top": (
        "Fine cotton or merino wool knit (estimated)",
        "Medium-gauge knitted texture with ribbed cuffs and collar",
    ),
    "smart_trousers": (
        "Woven cotton twill or wool-blend suiting (estimated)",
        "Smooth structured tailored trouser weave",
    ),
    "track_pants": (
        "Woven technical polyester or interlock jersey (estimated)",
        "Athletic stretch fabric designed for movement",
    ),
    "footwear": (
        "Breathable mesh, leather, or synthetic upper with rubber sole (estimated)",
        "Structured trainer/shoe construction",
    ),
    "outerwear": (
        "Quilted nylon, water-resistant shell, or wool blend (estimated)",
        "Protective outer-layer weave",
    ),
    "shirts": (
        "Woven cotton poplin, oxford cloth, pique, or jersey (estimated)",
        "Breathable shirting or jersey knit",
    ),
    "jeans": (
        "Cotton denim twill (estimated)",
        "Structured indigo or washed denim weave",
    ),
    "shorts": (
        "Lightweight woven polyester or breathable cotton twill (estimated)",
        "Lightweight warm-weather weave",
    ),
    "hoodie_sweatshirt": (
        "Brushed cotton-blend fleece or loopback French terry (estimated)",
        "Soft plush sweatshirt jersey",
    ),
    "accessories": (
        "Woven textile, leather, or canvas (estimated)",
        "Structured everyday accessory construction",
    ),
}

_DOMAIN_BRANDS: dict[str, str] = {
    "marksandspencer": "M&S",
    "crewclothing": "Crew Clothing",
    "castore": "Castore",
    "hollisterco": "Hollister",
    "abercrombie": "Abercrombie & Fitch",
    "next": "Next",
    "uniqlo": "Uniqlo",
    "gymshark": "Gymshark",
    "reiss": "Reiss",
    "charlestyrwhitt": "Charles Tyrwhitt",
    "massimodutti": "Massimo Dutti",
    "cos": "COS",
    "arket": "Arket",
    "canterbury": "Canterbury",
    "asics": "Asics",
    "nike": "Nike",
    "adidas": "Adidas",
    "newbalance": "New Balance",
    "underarmour": "Under Armour",
    "lululemon": "Lululemon",
    "ralphlauren": "Ralph Lauren",
    "fredperry": "Fred Perry",
    "barbour": "Barbour",
    "zara": "Zara",
    "hm": "H&M",
    "mango": "Mango",
    "moss": "Moss Bros",
    "tedbaker": "Ted Baker",
    "lyleandscott": "Lyle & Scott",
    "thenorthface": "The North Face",
    "patagonia": "Patagonia",
    "carhartt-wip": "Carhartt WIP",
    "sportsdirect": "Sports Direct",
    "boohooman": "boohooMAN",
}

_KNOWN_BRANDS: tuple[tuple[str, str], ...] = (
    ("abercrombie & fitch", "Abercrombie & Fitch"),
    ("abercrombie", "Abercrombie & Fitch"),
    ("marks & spencer", "M&S"),
    ("marks and spencer", "M&S"),
    ("m&s", "M&S"),
    ("crew clothing", "Crew Clothing"),
    ("charles tyrwhitt", "Charles Tyrwhitt"),
    ("massimo dutti", "Massimo Dutti"),
    ("ralph lauren", "Ralph Lauren"),
    ("fred perry", "Fred Perry"),
    ("under armour", "Under Armour"),
    ("new balance", "New Balance"),
    ("the north face", "The North Face"),
    ("lyle & scott", "Lyle & Scott"),
    ("lyle and scott", "Lyle & Scott"),
    ("ted baker", "Ted Baker"),
    ("moss bros", "Moss Bros"),
    ("carhartt wip", "Carhartt WIP"),
    ("carhartt", "Carhartt"),
    ("hollister", "Hollister"),
    ("castore", "Castore"),
    ("uniqlo", "Uniqlo"),
    ("gymshark", "Gymshark"),
    ("canterbury", "Canterbury"),
    ("lululemon", "Lululemon"),
    ("patagonia", "Patagonia"),
    ("barbour", "Barbour"),
    ("reiss", "Reiss"),
    ("asics", "Asics"),
    ("adidas", "Adidas"),
    ("nike", "Nike"),
    ("arket", "Arket"),
    ("mango", "Mango"),
    ("zara", "Zara"),
    ("next", "Next"),
    ("cos", "COS"),
)

_SUBRANGE_BRAND_MAP: tuple[tuple[str, str, Optional[str]], ...] = (
    ("autograph", "Autograph", "M&S"),
    ("goodmove", "GoodMove", "M&S"),
    ("blue harbour", "Blue Harbour", "M&S"),
    ("next self", "Self", "Next"),
    ("airism", "AIRism", "Uniqlo"),
    ("dry-ex", "DRY-EX", "Uniqlo"),
    ("dry ex", "DRY-EX", "Uniqlo"),
    ("heattech", "Heattech", "Uniqlo"),
    ("protek", "Protek", "Castore"),
    ("gel-resolution", "Gel-Resolution", "Asics"),
)

_SCREENSHOT_FILENAME_RE = re.compile(
    r"^(?:screen[\s_-]?shot|screenshot|snip|capture|screen[\s_-]?recording)(?:[\s_.-].*)?$",
    re.I,
)
_GENERIC_FILENAME_RE = re.compile(
    r"^(?:"
    r"(?:img|dsc|pxl|mvimg|dji)(?:[_\s.-]?\d+)+(?:[_\s.-]+(?:portrait|night|hdr|burst\d*|cover|edit\d*))?"
    r"|(?:img|dsc|pxl|photo|image|pic|upload|untitled|garment|item)(?:[_\s-]?\d+)*"
    r"|whatsapp[\s_-]?image(?:[\s_.-].*)?"
    r"|\d{4}[-_.]\d{2}[-_.]\d{2}(?:[\s_.-].*)?"
    r"|\d+"
    r")$",
    re.I,
)

_COLOUR_SWATCHES: tuple[tuple[str, tuple[int, int, int]], ...] = (
    ("Black", (22, 24, 28)),
    ("Charcoal", (62, 66, 74)),
    ("Grey", (140, 144, 150)),
    ("White", (240, 240, 238)),
    ("Cream", (232, 224, 206)),
    ("Beige", (196, 178, 148)),
    ("Navy", (24, 38, 72)),
    ("Blue", (58, 102, 168)),
    ("Olive", (76, 92, 58)),
    ("Green", (44, 106, 68)),
    ("Burgundy", (102, 32, 46)),
    ("Red", (175, 42, 46)),
    ("Brown", (108, 72, 48)),
)

_CATEGORY_TEXT_LOCK = threading.Lock()
_CATEGORY_EMBED_CACHE: dict[str, dict[InspectorCategory, np.ndarray]] = {}


def _normalize_http_url(raw: Optional[str]) -> Optional[str]:
    if not isinstance(raw, str):
        return None
    cleaned = raw.strip()
    if not cleaned:
        return None
    parsed = urlparse(cleaned)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        return None
    return cleaned[:1000]


# ---------------------------------------------------------------------------
# Pydantic Schemas
# ---------------------------------------------------------------------------
class _GeminiExtractionSchema(BaseModel):
    """Structured JSON schema requested from Gemini Flash (single-pass recognition + Search)."""

    title: str
    brand: str = ""
    sub_range: Optional[str] = None
    category: InspectorCategory
    estimated_size: str = ""
    fabric_composition: str = ""
    fabric_summary: str = ""
    description: str = ""
    matched_url: Optional[str] = None
    title_confidence: int = Field(ge=0, le=100)
    brand_confidence: int = Field(ge=0, le=100)
    category_confidence: int = Field(ge=0, le=100)
    size_confidence: int = Field(ge=0, le=100)
    fabric_confidence: int = Field(ge=0, le=100)
    reasoning_notes: str = ""


class _GeminiEnrichmentSchema(BaseModel):
    """Structured JSON schema requested from Gemini Flash for online garment enrichment."""

    title: str = ""
    brand: str = ""
    sub_range: Optional[str] = None
    category: InspectorCategory = "knitwear_top"
    fabric_composition: str = ""
    fabric_summary: str = ""
    description: str = ""
    matched_url: Optional[str] = None
    title_confidence: int = Field(default=80, ge=0, le=100)
    brand_confidence: int = Field(default=85, ge=0, le=100)
    category_confidence: int = Field(default=80, ge=0, le=100)
    fabric_confidence: int = Field(default=75, ge=0, le=100)
    reasoning_notes: str = ""


class _GeminiSizeGuideSchema(BaseModel):
    """Flat structured JSON schema for Gemini brand size guide resolution."""

    chest_cm_min: Optional[float] = None
    chest_cm_max: Optional[float] = None
    chest_in_min: Optional[float] = None
    chest_in_max: Optional[float] = None
    waist_cm_min: Optional[float] = None
    waist_cm_max: Optional[float] = None
    waist_in_min: Optional[float] = None
    waist_in_max: Optional[float] = None
    sleeve_cm_min: Optional[float] = None
    sleeve_cm_max: Optional[float] = None
    sleeve_in_min: Optional[float] = None
    sleeve_in_max: Optional[float] = None
    inseam_cm_min: Optional[float] = None
    inseam_cm_max: Optional[float] = None
    inseam_in_min: Optional[float] = None
    inseam_in_max: Optional[float] = None
    back_length_cm_min: Optional[float] = None
    back_length_cm_max: Optional[float] = None
    back_length_in_min: Optional[float] = None
    back_length_in_max: Optional[float] = None
    measurement_basis: Literal["body", "garment"] = "body"
    notes: str = ""


class GarmentInspectionResult(BaseModel):
    """Normalized garment inspection output returned to routes and callers."""

    title: str
    brand: str = ""
    sub_range: Optional[str] = None
    brand_display: str = ""
    category: InspectorCategory
    estimated_size: str = ""
    fabric_composition: str = ""
    description: str = ""
    fabric_summary: str = ""
    title_confidence: int = Field(default=0, ge=0, le=100)
    brand_confidence: int = Field(default=0, ge=0, le=100)
    category_confidence: int = Field(default=0, ge=0, le=100)
    size_confidence: int = Field(default=0, ge=0, le=100)
    fabric_confidence: int = Field(default=0, ge=0, le=100)
    reasoning_notes: str = ""
    price: Optional[float] = None
    image_url: Optional[str] = None
    matched_url: Optional[str] = None
    grounded: bool = False
    cached: bool = False
    size_guide: Optional[BrandSizeGuide] = None
    source: Literal["gemini", "local_fallback"] = "local_fallback"
    model_used: Optional[str] = None

    @model_validator(mode="after")
    def _populate_derived_fields(self) -> "GarmentInspectionResult":
        self.title = self.title.strip() or "Inspected Garment"
        self.brand = self.brand.strip()
        if self.sub_range is not None:
            sr = self.sub_range.strip()
            self.sub_range = sr or None
        if not self.brand_display:
            if self.brand and self.sub_range:
                if self.sub_range.lower() in self.brand.lower():
                    self.brand_display = self.brand
                else:
                    self.brand_display = f"{self.brand} {self.sub_range}"
            else:
                self.brand_display = self.brand or self.sub_range or ""
        self.estimated_size = self.estimated_size.strip()
        self.fabric_composition = self.fabric_composition.strip()
        self.description = self.description.strip()
        self.matched_url = _normalize_http_url(self.matched_url)
        if not self.fabric_summary:
            if self.fabric_composition and self.description:
                fc_low = self.fabric_composition.lower()
                desc_low = self.description.lower()
                if desc_low in fc_low:
                    self.fabric_summary = self.fabric_composition
                elif fc_low in desc_low:
                    self.fabric_summary = self.description
                elif len(self.fabric_composition) < 35:
                    self.fabric_summary = f"{self.fabric_composition} — {self.description}"
                else:
                    self.fabric_summary = self.fabric_composition
            else:
                self.fabric_summary = self.fabric_composition or self.description
        self.fabric_summary = self.fabric_summary[:500]
        return self

    def to_api_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


# ---------------------------------------------------------------------------
# Normalization & Parsing Helpers
# ---------------------------------------------------------------------------
def is_screenshot_filename(filename: Optional[str]) -> bool:
    """Return True when ``filename`` looks like an OS screenshot/screen-capture filename."""
    stem = Path(filename).stem.strip() if filename else ""
    if not stem:
        return False
    return bool(_SCREENSHOT_FILENAME_RE.match(stem))


def clean_garment_filename_title(filename: Optional[str], default: str = "Uploaded Garment") -> str:
    """Turn a garment filename into a readable title, avoiding raw screenshot/camera names."""
    stem = Path(filename).stem.strip() if filename else ""
    if not stem or is_screenshot_filename(filename) or _GENERIC_FILENAME_RE.match(stem):
        return default
    cleaned = re.sub(r"[_\-]+", " ", stem).strip()
    return cleaned.title()[:120] if cleaned else default


def _format_fallback_note(fallback_reason: Optional[str]) -> str:
    if not fallback_reason or not fallback_reason.strip():
        return f"{NO_API_KEY_MESSAGE}."
    cleaned = fallback_reason.strip()
    if "used local classifier" in cleaned.lower():
        return cleaned if cleaned.endswith((".", "!")) else f"{cleaned}."
    return f"Local fallback used ({cleaned})."


def _clamp_conf(val: Any, default: int = 50) -> int:
    try:
        num = int(round(float(val)))
    except (TypeError, ValueError):
        num = default
    return max(0, min(100, num))


def normalize_inspector_category(raw: Optional[str]) -> InspectorCategory:
    """Map any category string or garment keyword to the 10 canonical Stage 2 categories."""
    if not raw or not isinstance(raw, str):
        return "knitwear_top"
    cleaned = raw.strip().lower().replace("&", " ").replace("/", " ")
    if cleaned in VALID_INSPECTOR_CATEGORIES:
        return cleaned  # type: ignore[return-value]
    snake = re.sub(r"[\s-]+", "_", cleaned).strip("_")
    if snake in _CATEGORY_SYNONYMS:
        return _CATEGORY_SYNONYMS[snake]
    if cleaned in _CATEGORY_SYNONYMS:
        return _CATEGORY_SYNONYMS[cleaned]

    for tok in re.split(r"[\s_-]+", cleaned):
        if tok in _CATEGORY_SYNONYMS:
            return _CATEGORY_SYNONYMS[tok]

    classified = classify_category(raw)
    if classified in _CATEGORY_SYNONYMS:
        return _CATEGORY_SYNONYMS[classified]
    return "knitwear_top"


def _resolve_api_key(api_key: Optional[str]) -> str:
    if api_key is not None:
        return api_key.strip()
    return os.environ.get("GEMINI_API_KEY", "").strip()


def _detect_brand_and_subrange(text: str, domain: str = "") -> tuple[str, Optional[str], int]:
    brand = ""
    sub_range: Optional[str] = None
    confidence = 0

    dom = (domain or "").lower()
    for dom_key, dom_brand in _DOMAIN_BRANDS.items():
        if dom_key in dom:
            brand = dom_brand
            confidence = 85
            break

    low = (text or "").lower()
    for pattern, sr_label, implied_brand in _SUBRANGE_BRAND_MAP:
        if re.search(rf"(?<![a-z0-9]){re.escape(pattern)}(?![a-z0-9])", low):
            sub_range = sr_label
            if not brand and implied_brand:
                brand = implied_brand
            confidence = max(confidence, 78)
            break

    if not brand:
        for pat, label in _KNOWN_BRANDS:
            if re.search(rf"(?<![a-z0-9]){re.escape(pat)}(?![a-z0-9])", low):
                brand = label
                confidence = max(confidence, 75)
                break

    if not brand and sub_range == "Self":
        # Avoid ambiguous bare "Self"
        sub_range = None

    return brand, sub_range, confidence


def _extract_size_from_text(text: str, category: Optional[InspectorCategory] = None) -> tuple[str, int]:
    del category
    raw = (text or "").strip()
    if raw:
        m_shoe = re.search(r"\b((?:UK|EU)\s*\d{1,2}(?:\.\d)?)\b", raw, re.I)
        if m_shoe:
            val = re.sub(r"\s+", " ", m_shoe.group(1).upper())
            return val, 68

        m_wx = re.search(r"\bW?(\d{2})W?\s*[xX/ ]\s*L?(\d{2})L?\b", raw, re.I)
        if m_wx and 26 <= int(m_wx.group(1)) <= 44 and 26 <= int(m_wx.group(2)) <= 36:
            return f"{m_wx.group(1)}x{m_wx.group(2)}", 68

        m_collar = re.search(
            r'(?<![a-z0-9.])(1[3-9](?:\.5)?)\s*(?:"|″|\s*(?:inch(?:es)?(?:\s+collar)?|in(?:\s+collar)?|collar)\b)',
            raw,
            re.I,
        )
        if m_collar and 13.5 <= float(m_collar.group(1)) <= 19.5:
            prefix = raw[max(0, m_collar.start() - 4) : m_collar.start()].upper()
            if not re.search(r"(?:UK|EU|US|W|L)\s*$", prefix):
                return f'{float(m_collar.group(1)):g}"', 66

        m_waist = re.search(r"\b(?:W\s*)?(\d{2})\s*([RSL])\b", raw, re.I)
        if m_waist and 26 <= int(m_waist.group(1)) <= 44:
            return f"{m_waist.group(1)}{m_waist.group(2).upper()}", 62

        m_alpha = re.search(
            r"(?:^|[\s_\-/])(XXS|XS|S|M|L|XL|XXL|2XL|3XL)(?:$|[\s_\-/])",
            raw,
            re.I,
        )
        if m_alpha:
            return m_alpha.group(1).upper(), 58

    return "", 0


def _dominant_colour_hint(pil_img: Image.Image) -> str:
    w, h = pil_img.size
    left, top = int(w * 0.2), int(h * 0.2)
    right, bottom = max(left + 1, int(w * 0.8)), max(top + 1, int(h * 0.8))
    crop = pil_img.crop((left, top, right, bottom)).resize((32, 32)).convert("RGB")
    arr = np.asarray(crop, dtype=np.float32).reshape(-1, 3)

    # Ignore bright studio white background when enough garment pixels remain
    non_white = arr[(arr[:, 0] < 242) | (arr[:, 1] < 242) | (arr[:, 2] < 242)]
    sample = non_white if len(non_white) >= 32 else arr
    med = np.median(sample, axis=0)

    best_name = ""
    best_dist = float("inf")
    for name, rgb in _COLOUR_SWATCHES:
        dist = float(np.linalg.norm(med - np.asarray(rgb, dtype=np.float32)))
        if dist < best_dist:
            best_dist = dist
            best_name = name
    return best_name


def _category_vectors(
    engine: FashionSigLIPEngine,
    cache_path: Optional[Path] = DEFAULT_CACHE_PATH,
) -> dict[InspectorCategory, np.ndarray]:
    key = f"{id(engine)}:{getattr(engine, 'model_id', 'custom')}"
    with _CATEGORY_TEXT_LOCK:
        cached_mem = _CATEGORY_EMBED_CACHE.get(key)
        if cached_mem is not None:
            return cached_mem

        cache = EmbeddingCache(cache_path) if cache_path is not None else None
        model_id = getattr(engine, "model_id", "custom")
        out: dict[InspectorCategory, np.ndarray] = {}
        missing_cats: list[InspectorCategory] = []

        if cache is not None:
            for cat in VALID_INSPECTOR_CATEGORIES:
                vec = cache.get(f"text:inspector_cat_v2:{cat}", model_id=model_id)
                if vec is not None:
                    out[cat] = vec  # type: ignore[index]
                else:
                    missing_cats.append(cat)  # type: ignore[arg-type]
        else:
            missing_cats = list(VALID_INSPECTOR_CATEGORIES)  # type: ignore[arg-type]

        if missing_cats:
            flat_prompts: list[str] = []
            spans: list[tuple[InspectorCategory, int, int]] = []
            for cat in missing_cats:
                cat_prompts = _CATEGORY_PROMPTS[cat]
                start = len(flat_prompts)
                flat_prompts.extend(cat_prompts)
                spans.append((cat, start, len(flat_prompts)))
            flat_vecs = engine.encode_texts(flat_prompts)
            to_store: list[tuple[str, np.ndarray]] = []
            for cat, start, end in spans:
                avg_vec = l2_normalize(np.mean(np.stack(flat_vecs[start:end], axis=0), axis=0))
                out[cat] = avg_vec
                to_store.append((f"text:inspector_cat_v2:{cat}", avg_vec))
            if cache is not None:
                cache.set_many(to_store, model_id=model_id)

        _CATEGORY_EMBED_CACHE[key] = out
        return out


def _vision_category_hint(
    pil_img: Image.Image,
    *,
    vision_engine: Optional[FashionSigLIPEngine] = None,
) -> tuple[InspectorCategory, int, float]:
    vis = vision_engine or get_vision_engine()
    cache_path = DEFAULT_CACHE_PATH if vision_engine is None else None
    cat_vecs = _category_vectors(vis, cache_path=cache_path)
    img_vec = vis.encode_pil_image(pil_img)

    scored: list[tuple[float, InspectorCategory]] = [
        (cosine_similarity(img_vec, tvec), cat) for cat, tvec in cat_vecs.items()
    ]
    scored.sort(key=lambda pair: -pair[0])
    best_sim, best_cat = scored[0]
    second_sim = scored[1][0] if len(scored) > 1 else best_sim
    margin = max(0.0, best_sim - second_sim)
    conf = int(max(36, min(72, round(42 + margin * 250.0))))
    return best_cat, conf, best_sim


# ---------------------------------------------------------------------------
# Persistent Local SQLite Cache (data/inspector_cache.sqlite)
# ---------------------------------------------------------------------------
def _utc_iso_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _normalize_enrichment_key(brand: str, title: str) -> tuple[str, str]:
    b_raw = re.sub(r"\s+", " ", (brand or "").strip().lower())
    b_norm = normalize_brand_key(b_raw) or b_raw
    t_norm = re.sub(r"\s+", " ", (title or "").strip().lower())
    if b_raw and t_norm:
        prefixes = {b_raw}
        canon = re.sub(r"\s+", " ", canonical_brand_display(brand).strip().lower())
        if canon:
            prefixes.add(canon)
        for pref in sorted(prefixes, key=len, reverse=True):
            if t_norm.startswith(pref):
                rest = re.sub(r"^[\s\-–—:|/]+", "", t_norm[len(pref):]).strip()
                if rest:
                    t_norm = rest
                    break
    return b_norm, t_norm


class InspectorCache:
    """Thread-safe persistent SQLite cache preventing duplicate Gemini API calls."""

    def __init__(self, db_path: Path | str | None = None):
        self.db_path = Path(db_path) if db_path is not None else INSPECTOR_CACHE_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.execute("PRAGMA journal_mode=WAL")
        return conn

    def _init_schema(self) -> None:
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS image_inspection_cache (
                        image_sha256 TEXT PRIMARY KEY,
                        result_json TEXT NOT NULL,
                        source TEXT NOT NULL,
                        model_used TEXT,
                        updated_at TEXT NOT NULL
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS product_enrichment_cache (
                        brand_norm TEXT NOT NULL,
                        title_norm TEXT NOT NULL,
                        result_json TEXT NOT NULL,
                        source TEXT NOT NULL,
                        model_used TEXT,
                        updated_at TEXT NOT NULL,
                        PRIMARY KEY (brand_norm, title_norm)
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS brand_size_guide_cache (
                        brand_norm TEXT NOT NULL,
                        category_norm TEXT NOT NULL,
                        size_norm TEXT NOT NULL,
                        guide_json TEXT NOT NULL,
                        source TEXT NOT NULL,
                        updated_at TEXT NOT NULL,
                        PRIMARY KEY (brand_norm, category_norm, size_norm)
                    )
                    """
                )
                conn.commit()
            finally:
                conn.close()

    def get_image_result(self, image_sha256: str) -> Optional[GarmentInspectionResult]:
        key = (image_sha256 or "").strip().lower()
        if not key:
            return None
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute(
                    "SELECT result_json FROM image_inspection_cache WHERE image_sha256 = ?",
                    (key,),
                ).fetchone()
            finally:
                conn.close()
        if not row or not row[0]:
            return None
        try:
            res = GarmentInspectionResult.model_validate_json(row[0])
            return res if res.source == "gemini" else None
        except Exception:
            return None

    def set_image_result(self, image_sha256: str, result: GarmentInspectionResult) -> None:
        key = (image_sha256 or "").strip().lower()
        if not key or result.source != "gemini":
            return
        payload_json = result.model_copy(update={"cached": False}).model_dump_json()
        now = _utc_iso_now()
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    """
                    INSERT INTO image_inspection_cache (
                        image_sha256, result_json, source, model_used, updated_at
                    ) VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(image_sha256) DO UPDATE SET
                        result_json = excluded.result_json,
                        source = excluded.source,
                        model_used = excluded.model_used,
                        updated_at = excluded.updated_at
                    """,
                    (key, payload_json, result.source, result.model_used, now),
                )
                conn.commit()
            finally:
                conn.close()

    def get_enrichment_result(
        self, brand: str, title: str
    ) -> Optional[GarmentInspectionResult]:
        b_norm, t_norm = _normalize_enrichment_key(brand, title)
        if not b_norm and not t_norm:
            return None
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute(
                    "SELECT result_json FROM product_enrichment_cache "
                    "WHERE brand_norm = ? AND title_norm = ?",
                    (b_norm, t_norm),
                ).fetchone()
            finally:
                conn.close()
        if not row or not row[0]:
            return None
        try:
            res = GarmentInspectionResult.model_validate_json(row[0])
            return res if res.source == "gemini" else None
        except Exception:
            return None

    def set_enrichment_result(
        self, brand: str, title: str, result: GarmentInspectionResult
    ) -> None:
        b_norm, t_norm = _normalize_enrichment_key(brand, title)
        if (not b_norm and not t_norm) or result.source != "gemini":
            return
        payload_json = result.model_copy(update={"cached": False}).model_dump_json()
        now = _utc_iso_now()
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    """
                    INSERT INTO product_enrichment_cache (
                        brand_norm, title_norm, result_json, source, model_used, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    ON CONFLICT(brand_norm, title_norm) DO UPDATE SET
                        result_json = excluded.result_json,
                        source = excluded.source,
                        model_used = excluded.model_used,
                        updated_at = excluded.updated_at
                    """,
                    (b_norm, t_norm, payload_json, result.source, result.model_used, now),
                )
                conn.commit()
            finally:
                conn.close()

    def get_size_guide(
        self, brand: str, category: Optional[str], size_label: str
    ) -> Optional[BrandSizeGuide]:
        b_norm, c_norm, s_norm = normalize_size_guide_cache_key(brand, category, size_label)
        if not b_norm or not s_norm:
            return None
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute(
                    "SELECT guide_json FROM brand_size_guide_cache "
                    "WHERE brand_norm = ? AND category_norm = ? AND size_norm = ?",
                    (b_norm, c_norm, s_norm),
                ).fetchone()
            finally:
                conn.close()
        if not row or not row[0]:
            return None
        try:
            return populate_size_guide_units(BrandSizeGuide.model_validate_json(row[0]))
        except Exception:
            return None

    def set_size_guide(
        self, brand: str, category: Optional[str], size_label: str, guide: BrandSizeGuide
    ) -> None:
        b_norm, c_norm, s_norm = normalize_size_guide_cache_key(brand, category, size_label)
        if not b_norm or not s_norm:
            return
        guide_json = populate_size_guide_units(guide).model_dump_json()
        now = _utc_iso_now()
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    """
                    INSERT INTO brand_size_guide_cache (
                        brand_norm, category_norm, size_norm, guide_json, source, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    ON CONFLICT(brand_norm, category_norm, size_norm) DO UPDATE SET
                        guide_json = excluded.guide_json,
                        source = excluded.source,
                        updated_at = excluded.updated_at
                    """,
                    (b_norm, c_norm, s_norm, guide_json, guide.source, now),
                )
                conn.commit()
            finally:
                conn.close()


def reset_inspector_cache(*, cache_path: Optional[Path] = None) -> None:
    """Delete the persistent SQLite inspector cache file (primarily for isolated tests)."""
    path = Path(cache_path) if cache_path is not None else INSPECTOR_CACHE_PATH
    for suffix in ("", "-wal", "-shm"):
        try:
            Path(f"{path}{suffix}").unlink(missing_ok=True)
        except OSError:
            pass


# ---------------------------------------------------------------------------
# Gemini Structured Extraction
# ---------------------------------------------------------------------------
_IMAGE_PROMPT = (
    "You are a menswear & apparel garment cataloguing specialist. "
    "Analyze ONLY the garment visible in this single photo (and the filename hint if provided), "
    "and IN THIS SAME SINGLE PASS verify the exact official product details online using Google Search when confident.\n"
    "Return structured JSON with:\n"
    "- title: concise item name (e.g. 'Navy Merino Half-Zip Jumper').\n"
    "- brand: manufacturer brand if visible or strongly identifiable (e.g. 'M&S', 'Crew Clothing', 'Lyle & Scott', 'Hollister', 'Castore', 'Next', 'Uniqlo', 'Reiss'), else empty string.\n"
    "- sub_range: specific sub-range/collection if applicable (e.g. 'Autograph', 'GoodMove', 'Self', 'AIRism'), else null.\n"
    "- category: map strictly to one of: knitwear_top, smart_trousers, track_pants, footwear, outerwear, shirts, jeans, shorts, hoodie_sweatshirt, accessories.\n"
    "- estimated_size: read any visible neck/waist/collar/shoe size tag accurately (high confidence 80-98); if no size tag is visibly readable, return an empty string '' with size_confidence 0 (NEVER guess '32x30' or another size).\n"
    "- fabric_composition: when brand_confidence >= 55 and title_confidence >= 55, verify the official fabric composition via Google Search (e.g. '80% Cotton, 20% Recycled Polyester'); otherwise identify likely fabric or weave visually (e.g. 'brushed cotton-blend fleece', 'extra-fine merino', 'quilted nylon', 'woven polyester', 'heavy cotton pique').\n"
    "- fabric_summary: concise fabric composition & weave summary (e.g. '100% Extra-Fine Merino Wool — fine-gauge knit').\n"
    "- description: 1 concise sentence describing fabric feel/weight, collar/silhouette, and colour.\n"
    "- matched_url: exact verified product URL found via Google Search when brand_confidence >= 55 and title_confidence >= 55, else null (skip search when unsure).\n"
    "- title_confidence, brand_confidence, category_confidence, size_confidence, fabric_confidence: integers 0-100 reflecting true certainty.\n"
    "- reasoning_notes: brief 1-2 sentence explanation of visual cues and any Google Search verification used."
)


def _extract_response_payload(response: Any) -> dict[str, Any]:
    parsed = getattr(response, "parsed", None)
    if isinstance(parsed, BaseModel):
        return parsed.model_dump()
    if isinstance(parsed, dict):
        return parsed

    raw_text = (getattr(response, "text", None) or "").strip()
    if not raw_text:
        raise ValueError("Gemini returned an empty response")

    # Strip optional markdown JSON code fences
    fenced = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_text, flags=re.I | re.S).strip()
    try:
        data = json.loads(fenced)
        if isinstance(data, dict):
            return data
    except json.JSONDecodeError:
        pass

    for match in re.finditer(r"```(?:json)?\s*(\{.*?\})\s*```", raw_text, flags=re.I | re.S):
        try:
            data = json.loads(match.group(1))
            if isinstance(data, dict):
                return data
        except json.JSONDecodeError:
            continue

    decoder = json.JSONDecoder()
    idx = raw_text.find("{")
    while idx != -1:
        try:
            obj, _ = decoder.raw_decode(raw_text, idx)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
        idx = raw_text.find("{", idx + 1)

    raise ValueError("Gemini JSON output was not an object")


def _has_grounding_metadata(response: Any) -> bool:
    candidates = getattr(response, "candidates", None)
    if not candidates and isinstance(response, dict):
        candidates = response.get("candidates")
    if not candidates:
        return False
    first = candidates[0]
    gm = getattr(first, "grounding_metadata", None)
    if gm is None and isinstance(first, dict):
        gm = first.get("grounding_metadata") or first.get("groundingMetadata")
    if gm is None:
        return False
    for attr_snake, attr_camel in (
        ("grounding_chunks", "groundingChunks"),
        ("web_search_queries", "webSearchQueries"),
        ("search_entry_point", "searchEntryPoint"),
    ):
        val = getattr(gm, attr_snake, None)
        if val is None and isinstance(gm, dict):
            val = gm.get(attr_snake) or gm.get(attr_camel)
        if val:
            return True
    return False


def _extract_grounding_url(response: Any) -> Optional[str]:
    candidates = getattr(response, "candidates", None)
    if not candidates and isinstance(response, dict):
        candidates = response.get("candidates")
    if not candidates:
        return None
    first = candidates[0]
    gm = getattr(first, "grounding_metadata", None)
    if gm is None and isinstance(first, dict):
        gm = first.get("grounding_metadata") or first.get("groundingMetadata")
    if gm is None:
        return None
    chunks = getattr(gm, "grounding_chunks", None)
    if chunks is None and isinstance(gm, dict):
        chunks = gm.get("grounding_chunks") or gm.get("groundingChunks")
    if not chunks:
        return None
    for chunk in chunks:
        web = getattr(chunk, "web", None)
        if web is None and isinstance(chunk, dict):
            web = chunk.get("web")
        if web is None:
            continue
        uri = getattr(web, "uri", None)
        if uri is None and isinstance(web, dict):
            uri = web.get("uri") or web.get("url")
        norm = _normalize_http_url(uri)
        if norm:
            return norm
    return None


_MODEL_CACHE_LOCK = threading.Lock()
_DISCOVERED_MODEL_MEM_CACHE: dict[str, tuple[str, float]] = {}
_DISCOVERED_LITE_MODEL_MEM_CACHE: dict[str, tuple[str, float]] = {}

_EXCLUDED_MODEL_TOKENS = frozenset(
    {
        "embedding",
        "embed",
        "audio",
        "tts",
        "live",
        "image",
        "imagen",
        "veo",
        "robotics",
        "dialog",
        "transcribe",
        "transcription",
    }
)
_EXCLUDED_MODEL_SUBSTRINGS: tuple[str, ...] = (
    "embedding",
    "audio",
    "image-generation",
    "computer-use",
)


def _resolve_model_override(model: Optional[str] = None) -> str:
    if model is not None:
        return _normalize_model_name(model)
    return _normalize_model_name(os.environ.get("GEMINI_MODEL", ""))


def reset_gemini_model_cache(
    *,
    clear_disk: bool = False,
    cache_path: Optional[Path] = None,
) -> None:
    """Clear the in-memory (and optionally on-disk) discovered Gemini Flash model cache."""
    resolved_path = cache_path if cache_path is not None else GEMINI_MODEL_CACHE_PATH
    with _MODEL_CACHE_LOCK:
        if cache_path is None:
            _DISCOVERED_MODEL_MEM_CACHE.clear()
            _DISCOVERED_LITE_MODEL_MEM_CACHE.clear()
        else:
            _DISCOVERED_MODEL_MEM_CACHE.pop(str(resolved_path), None)
            _DISCOVERED_LITE_MODEL_MEM_CACHE.pop(str(resolved_path), None)
        if clear_disk:
            try:
                resolved_path.unlink(missing_ok=True)
            except OSError:
                pass


def _clear_cached_lite_model(*, cache_path: Optional[Path] = None) -> None:
    resolved_path = cache_path if cache_path is not None else GEMINI_MODEL_CACHE_PATH
    with _MODEL_CACHE_LOCK:
        _DISCOVERED_LITE_MODEL_MEM_CACHE.pop(str(resolved_path), None)


def _write_cached_lite_model(
    model_name: str,
    *,
    cache_path: Optional[Path] = None,
) -> None:
    clean = _normalize_model_name(model_name)
    if not clean:
        return
    resolved_path = cache_path if cache_path is not None else GEMINI_MODEL_CACHE_PATH
    with _MODEL_CACHE_LOCK:
        _DISCOVERED_LITE_MODEL_MEM_CACHE[str(resolved_path)] = (clean, time.time())


def _read_cached_flash_model(
    *,
    cache_path: Optional[Path] = None,
    ttl_seconds: float = GEMINI_MODEL_CACHE_TTL_SECONDS,
    prefer_lite: bool = False,
) -> Optional[str]:
    resolved_path = cache_path if cache_path is not None else GEMINI_MODEL_CACHE_PATH
    cache_key = str(resolved_path)
    with _MODEL_CACHE_LOCK:
        now = time.time()
        if prefer_lite:
            lite_hit = _DISCOVERED_LITE_MODEL_MEM_CACHE.get(cache_key)
            if lite_hit is not None:
                model_name, cached_at = lite_hit
                if model_name and -60 <= (now - cached_at) < ttl_seconds:
                    return model_name
                _DISCOVERED_LITE_MODEL_MEM_CACHE.pop(cache_key, None)
            return None

        mem_hit = _DISCOVERED_MODEL_MEM_CACHE.get(cache_key)
        if mem_hit is not None:
            model_name, cached_at = mem_hit
            if model_name and -60 <= (now - cached_at) < ttl_seconds:
                return model_name
            _DISCOVERED_MODEL_MEM_CACHE.pop(cache_key, None)

        if resolved_path.is_file():
            try:
                data = json.loads(resolved_path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    model_name = _normalize_model_name(data.get("model"))
                    raw_ts = data.get("cached_at")
                    if raw_ts is None:
                        raw_ts = data.get("discovered_at")
                    if raw_ts is None:
                        raw_ts = data.get("timestamp")
                    cached_at = float(raw_ts)
                    if model_name and -60 <= (now - cached_at) < ttl_seconds:
                        _DISCOVERED_MODEL_MEM_CACHE[cache_key] = (model_name, cached_at)
                        return model_name
            except (OSError, ValueError, TypeError, AttributeError):
                pass

    return None


def _write_cached_flash_model(
    model_name: str,
    *,
    cache_path: Optional[Path] = None,
) -> None:
    clean = _normalize_model_name(model_name)
    if not clean:
        return
    resolved_path = cache_path if cache_path is not None else GEMINI_MODEL_CACHE_PATH
    cache_key = str(resolved_path)
    with _MODEL_CACHE_LOCK:
        now = time.time()
        _DISCOVERED_MODEL_MEM_CACHE[cache_key] = (clean, now)
        try:
            resolved_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = resolved_path.with_suffix(".json.tmp")
            tmp_path.write_text(
                json.dumps({"model": clean, "cached_at": now}, indent=2) + "\n",
                encoding="utf-8",
            )
            os.replace(tmp_path, resolved_path)
        except OSError as exc:
            log.debug("Failed writing Gemini model cache %s: %s", resolved_path, exc)


def _resolve_primary_model(*, cache_path: Optional[Path] = None) -> str:
    override = _resolve_model_override()
    if override:
        return override
    cached = _read_cached_flash_model(cache_path=cache_path)
    if cached:
        return cached
    return DEFAULT_GEMINI_MODEL


def _is_eligible_flash_model(model_obj: Any) -> Optional[str]:
    if isinstance(model_obj, dict):
        raw_name = model_obj.get("name")
        deprecated = model_obj.get("deprecated")
        state = model_obj.get("state")
        actions = model_obj.get("supported_actions")
        if actions is None:
            actions = model_obj.get("supported_generation_methods")
        if actions is None:
            actions = model_obj.get("supportedGenerationMethods")
    else:
        raw_name = getattr(model_obj, "name", None)
        deprecated = getattr(model_obj, "deprecated", None)
        state = getattr(model_obj, "state", None)
        actions = getattr(model_obj, "supported_actions", None)
        if actions is None:
            actions = getattr(model_obj, "supported_generation_methods", None)

    name = _normalize_model_name(raw_name)
    if not name:
        return None
    if deprecated:
        return None
    if state is not None:
        state_str = (state.name if hasattr(state, "name") else str(state)).strip().upper()
        if state_str and state_str not in ("ACTIVE", "STATE_UNSPECIFIED"):
            return None

    if not actions:
        return None
    action_set = {str(a).strip().lower() for a in actions}
    if "generatecontent" not in action_set:
        return None

    low = name.lower()
    if "flash" not in low:
        return None
    if any(sub in low for sub in _EXCLUDED_MODEL_SUBSTRINGS):
        return None
    tokens = set(re.split(r"[^a-z0-9]+", low))
    if tokens & _EXCLUDED_MODEL_TOKENS:
        return None
    return name


def _flash_model_sort_key(name: str, *, prefer_lite: bool = False) -> tuple:
    low = _normalize_model_name(name).lower()
    token_set = set(re.split(r"[^a-z0-9]+", low))

    m_ver = re.search(r"(?:^|-)gemini-(\d+)(?:\.(\d+))?(?:\.(\d+))?(?=-|$)", low)
    if m_ver is None:
        m_ver = re.search(r"(?:^|-)(\d+)\.(\d+)(?:\.(\d+))?(?=-|$)", low)
    if m_ver is not None:
        major = int(m_ver.group(1))
        minor = int(m_ver.group(2) or 0)
        patch = int(m_ver.group(3) or 0)
    else:
        major, minor, patch = 0, 0, 0

    is_lite = 1 if "lite" in token_set else 0
    is_standard_flash = 0 if is_lite else 1

    if token_set & {"exp", "experimental", "alpha", "beta", "thinking"}:
        stability_rank = 0
    elif "preview" in token_set:
        stability_rank = 1
    else:
        stability_rank = 2

    is_canonical = (
        1 if re.fullmatch(r"gemini-(?:\d+(?:\.\d+){0,2}-)?flash(?:-lite)?", low) else 0
    )

    revision_key = (0, 0, 0)
    after_flash = low.split("flash", 1)[1] if "flash" in low else ""
    if m_ymd := re.search(r"-(\d{4})-(\d{2})-(\d{2})(?:-|$)", after_flash):
        revision_key = (int(m_ymd.group(1)), int(m_ymd.group(2)), int(m_ymd.group(3)))
    elif m_my := re.search(r"-(\d{2})-(\d{4})(?:-|$)", after_flash):
        revision_key = (int(m_my.group(2)), int(m_my.group(1)), 0)
    elif m_md := re.search(r"-(\d{2})-(\d{2})(?:-|$)", after_flash):
        revision_key = (0, int(m_md.group(1)), int(m_md.group(2)))
    elif m_num := re.search(r"-(\d+)$", after_flash):
        revision_key = (0, 0, int(m_num.group(1)))

    if prefer_lite:
        return (
            is_lite,
            major,
            minor,
            patch,
            stability_rank,
            is_canonical,
            revision_key,
            low,
        )

    return (
        major,
        minor,
        patch,
        is_standard_flash,
        stability_rank,
        is_canonical,
        revision_key,
        low,
    )


def discover_best_flash_model(
    client: Any,
    *,
    force_refresh: bool = False,
    exclude: Optional[set[str]] = None,
    cache_path: Optional[Path] = None,
    ttl_seconds: float = GEMINI_MODEL_CACHE_TTL_SECONDS,
    prefer_lite: bool = False,
    write_cache: bool = True,
) -> Optional[str]:
    """Discover the newest active Gemini Flash model supporting ``generateContent``."""
    excluded = {_normalize_model_name(x).lower() for x in (exclude or ()) if x}
    if not force_refresh:
        cached = _read_cached_flash_model(
            cache_path=cache_path,
            ttl_seconds=ttl_seconds,
            prefer_lite=prefer_lite,
        )
        if cached and cached.lower() not in excluded:
            return cached

    candidates: list[str] = []
    for model_obj in client.models.list():
        eligible = _is_eligible_flash_model(model_obj)
        if eligible and eligible.lower() not in excluded:
            candidates.append(eligible)

    if not candidates:
        return None

    best = max(set(candidates), key=lambda m: _flash_model_sort_key(m, prefer_lite=prefer_lite))
    if write_cache:
        if prefer_lite:
            if "lite" in set(re.split(r"[^a-z0-9]+", best.lower())):
                _write_cached_lite_model(best, cache_path=cache_path)
        else:
            _write_cached_flash_model(best, cache_path=cache_path)
    return best


def _is_not_found_error(exc: Exception) -> bool:
    code = getattr(exc, "code", None)
    status_code = getattr(exc, "status_code", None)
    status = str(getattr(exc, "status", "") or "").upper()
    if code == 404 or status_code == 404 or status == "NOT_FOUND":
        return True
    text = str(exc)
    upper = text.upper()
    if "NOT_FOUND" in upper or "NOT FOUND" in upper:
        return True
    return bool(re.search(r"\b404\b", text))


_TRANSIENT_ERROR_SUBSTRINGS: tuple[str, ...] = (
    "UNAVAILABLE",
    "RESOURCE_EXHAUSTED",
    "READTIMEOUT",
    "TIMEOUTEXCEPTION",
    "DEADLINE_EXCEEDED",
    "TIMED OUT",
    "TOO MANY REQUESTS",
    "SERVICE UNAVAILABLE",
    "OVERLOADED",
    "HIGH DEMAND",
)


def _is_transient_gemini_error(exc: Exception) -> bool:
    seen: set[int] = set()
    err: Optional[BaseException] = exc
    while err is not None and id(err) not in seen:
        seen.add(id(err))
        if isinstance(err, (httpx.TimeoutException, TimeoutError)) or "timeout" in type(err).__name__.lower():
            return True
        code = getattr(err, "code", None)
        status_code = getattr(err, "status_code", None)
        resp_code = getattr(getattr(err, "response", None), "status_code", None)
        if code in (429, 503) or status_code in (429, 503) or resp_code in (429, 503):
            return True
        status = str(getattr(err, "status", "") or "").upper()
        if status in ("UNAVAILABLE", "RESOURCE_EXHAUSTED", "DEADLINE_EXCEEDED"):
            return True
        text = str(err)
        if re.search(r"\b(?:503|429)\b", text):
            return True
        upper = text.upper()
        if any(marker in upper for marker in _TRANSIENT_ERROR_SUBSTRINGS):
            return True
        err = getattr(err, "__cause__", None) or getattr(err, "__context__", None)
    return False


def _iter_exception_chain(exc: BaseException) -> list[BaseException]:
    seen: set[int] = set()
    chain: list[BaseException] = []
    err: Optional[BaseException] = exc
    while err is not None and id(err) not in seen:
        seen.add(id(err))
        chain.append(err)
        err = getattr(err, "__cause__", None) or getattr(err, "__context__", None)
    return chain


def _is_tools_json_conflict_error(exc: Exception) -> bool:
    for err in _iter_exception_chain(exc):
        low = str(err).lower()
        mentions_json = any(
            tok in low
            for tok in (
                "response_mime_type",
                "response mime type",
                "response_schema",
                "response schema",
                "application/json",
                "structured output",
                "controlled generation",
                "json mode",
            )
        )
        mentions_tool = any(
            tok in low for tok in ("tool", "google_search", "search", "grounding", "function")
        )
        if mentions_json and mentions_tool:
            return True
    return False


def _is_grounding_unsupported_error(exc: Exception) -> bool:
    for err in _iter_exception_chain(exc):
        code = getattr(err, "code", None)
        status_code = getattr(err, "status_code", None)
        resp_code = getattr(getattr(err, "response", None), "status_code", None)
        status = str(getattr(err, "status", "") or "").upper()
        low = str(err).lower()
        mentions_search = any(
            tok in low
            for tok in (
                "google_search",
                "google search",
                "grounding",
                "search_retrieval",
                "search retrieval",
                "tools",
                "tool use",
            )
        )
        is_unsupported_msg = any(
            tok in low
            for tok in (
                "unsupported",
                "not supported",
                "not enabled",
                "not available",
                "cannot use",
                "invalid",
                "unknown field",
                "unimplemented",
            )
        )
        is_client_reject = (
            code in (400, 501)
            or status_code in (400, 501)
            or resp_code in (400, 501)
            or status in ("INVALID_ARGUMENT", "UNIMPLEMENTED", "FAILED_PRECONDITION")
        )
        if mentions_search and (is_unsupported_msg or is_client_reject):
            return True
    return False


def _invoke_with_failover(
    active_client: Any,
    contents: list[Any],
    config: Any,
    *,
    primary_model: Optional[str] = None,
) -> tuple[Any, str]:
    resolved_primary = _normalize_model_name(primary_model) or _resolve_primary_model()
    try:
        response = active_client.models.generate_content(
            model=resolved_primary,
            contents=contents,
            config=config,
        )
        return response, resolved_primary
    except Exception as exc:
        first_err = f"{resolved_primary}: {type(exc).__name__}: {exc}"
        log.debug("Gemini model %s failed: %s", resolved_primary, exc)
        if _is_not_found_error(exc):
            if _read_cached_flash_model() == resolved_primary:
                reset_gemini_model_cache(clear_disk=True)

            discovered_model: Optional[str] = None
            discovery_err: Optional[str] = None
            try:
                discovered_model = discover_best_flash_model(
                    active_client,
                    force_refresh=True,
                    exclude={resolved_primary},
                )
            except Exception as disc_exc:
                discovery_err = f"models.list(): {type(disc_exc).__name__}: {disc_exc}"
                log.debug("Gemini model discovery failed: %s", disc_exc)

            if not discovered_model or discovered_model == resolved_primary:
                detail = f"{first_err}; {discovery_err}" if discovery_err else first_err
                raise RuntimeError(detail[:450]) from exc

            try:
                retry_response = active_client.models.generate_content(
                    model=discovered_model,
                    contents=contents,
                    config=config,
                )
                return retry_response, discovered_model
            except Exception as retry_exc:
                log.debug("Gemini discovered model %s failed: %s", discovered_model, retry_exc)
                err_msg = f"{first_err}; {discovered_model}: {type(retry_exc).__name__}: {retry_exc}"
                raise RuntimeError(err_msg[:450]) from retry_exc

        if _is_transient_gemini_error(exc):
            primary_tokens = set(re.split(r"[^a-z0-9]+", resolved_primary.lower()))
            primary_is_lite = "lite" in primary_tokens
            if primary_is_lite:
                fallback_model = DEFAULT_GEMINI_FALLBACK_MODEL
                disc_prefer_lite = False
            else:
                fallback_model = (
                    _read_cached_flash_model(prefer_lite=True) or DEFAULT_GEMINI_LITE_MODEL
                )
                disc_prefer_lite = True

            if fallback_model.lower() == resolved_primary.lower():
                discovered_fb: Optional[str] = None
                try:
                    discovered_fb = discover_best_flash_model(
                        active_client,
                        force_refresh=True,
                        exclude={resolved_primary},
                        prefer_lite=disc_prefer_lite,
                        write_cache=False,
                    )
                except Exception as disc_exc:
                    log.debug("Gemini failover model discovery failed: %s", disc_exc)
                if not discovered_fb or discovered_fb.lower() == resolved_primary.lower():
                    raise RuntimeError(first_err[:450]) from exc
                fallback_model = discovered_fb

            log.warning(
                "Gemini model %s hit transient error (%s); retrying once with %s",
                resolved_primary,
                exc,
                fallback_model,
            )
            try:
                retry_response = active_client.models.generate_content(
                    model=fallback_model,
                    contents=contents,
                    config=config,
                )
                return retry_response, fallback_model
            except Exception as retry_exc:
                second_err = f"{fallback_model}: {type(retry_exc).__name__}: {retry_exc}"
                log.debug("Gemini fallback model %s failed: %s", fallback_model, retry_exc)
                if _is_not_found_error(retry_exc):
                    if (
                        disc_prefer_lite
                        and _read_cached_flash_model(prefer_lite=True) == fallback_model
                    ):
                        _clear_cached_lite_model()
                    discovered_alt = None
                    discovery_err = None
                    try:
                        discovered_alt = discover_best_flash_model(
                            active_client,
                            force_refresh=True,
                            exclude={resolved_primary, fallback_model},
                            prefer_lite=disc_prefer_lite,
                            write_cache=False,
                        )
                    except Exception as disc_exc:
                        discovery_err = f"models.list(): {type(disc_exc).__name__}: {disc_exc}"
                        log.debug("Gemini failover model discovery failed: %s", disc_exc)

                    if discovered_alt and discovered_alt.lower() not in {
                        resolved_primary.lower(),
                        fallback_model.lower(),
                    }:
                        try:
                            alt_retry_resp = active_client.models.generate_content(
                                model=discovered_alt,
                                contents=contents,
                                config=config,
                            )
                            return alt_retry_resp, discovered_alt
                        except Exception as disc_retry_exc:
                            err_msg = (
                                f"{first_err}; {second_err}; "
                                f"{discovered_alt}: {type(disc_retry_exc).__name__}: {disc_retry_exc}"
                            )
                            raise RuntimeError(err_msg[:450]) from disc_retry_exc

                    detail = (
                        f"{first_err}; {second_err}; {discovery_err}"
                        if discovery_err
                        else f"{first_err}; {second_err}"
                    )
                    raise RuntimeError(detail[:450]) from retry_exc

                err_msg = f"{first_err}; {second_err}"
                raise RuntimeError(err_msg[:450]) from retry_exc

        raise RuntimeError(first_err[:450]) from exc


def _call_gemini(
    contents: list[Any],
    *,
    api_key: str,
    client: Any = None,
) -> tuple[dict[str, Any], str]:
    from google import genai
    from google.genai import types

    local_client = None
    active_client = client
    if active_client is None:
        local_client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(timeout=GEMINI_HTTP_TIMEOUT_MS),
        )
        active_client = local_client

    try:
        config = types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=_GeminiExtractionSchema,
            temperature=0.2,
        )
        response, used_model = _invoke_with_failover(active_client, contents, config)
        return _extract_response_payload(response), used_model
    finally:
        if local_client is not None and hasattr(local_client, "close"):
            try:
                local_client.close()
            except Exception:
                pass


def _call_gemini_structured(
    contents: list[Any],
    *,
    api_key: str,
    client: Any = None,
) -> tuple[dict[str, Any], str]:
    return _call_gemini(contents, api_key=api_key, client=client)


def _call_gemini_grounded(
    contents: list[Any],
    *,
    api_key: str,
    client: Any = None,
    preferred_model: Optional[str] = None,
    response_schema: Any = _GeminiEnrichmentSchema,
) -> tuple[dict[str, Any], str, bool, Optional[str]]:
    """Call Gemini with Google Search grounding, falling back cleanly to structured JSON."""
    from google import genai
    from google.genai import types

    local_client = None
    active_client = client
    if active_client is None:
        local_client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(timeout=GEMINI_HTTP_TIMEOUT_MS),
        )
        active_client = local_client

    try:
        search_tools = [{"google_search": {}}]
        # Attempt 1: Google Search grounding + structured JSON schema
        cfg_grounded_json = types.GenerateContentConfig(
            tools=search_tools,
            response_mime_type="application/json",
            response_schema=response_schema,
            temperature=0.2,
        )
        try:
            resp, used_model = _invoke_with_failover(
                active_client,
                contents,
                cfg_grounded_json,
                primary_model=preferred_model,
            )
            payload = _extract_response_payload(resp)
            ground_url = _extract_grounding_url(resp)
            has_meta = _has_grounding_metadata(resp)
            payload_url = _normalize_http_url(payload.get("matched_url"))
            is_grounded = bool(has_meta or ground_url or payload_url or response_schema is not _GeminiExtractionSchema)
            return payload, used_model, is_grounded, ground_url
        except Exception as exc:
            if _is_tools_json_conflict_error(exc) or isinstance(exc, ValueError):
                # Attempt 2: Google Search grounding without response_mime_type/schema
                cfg_grounded_text = types.GenerateContentConfig(
                    tools=search_tools,
                    temperature=0.2,
                )
                try:
                    resp2, used_model2 = _invoke_with_failover(
                        active_client,
                        contents,
                        cfg_grounded_text,
                        primary_model=preferred_model,
                    )
                    payload2 = _extract_response_payload(resp2)
                    ground_url2 = _extract_grounding_url(resp2)
                    has_meta2 = _has_grounding_metadata(resp2)
                    payload_url2 = _normalize_http_url(payload2.get("matched_url"))
                    is_grounded2 = bool(has_meta2 or ground_url2 or payload_url2 or response_schema is not _GeminiExtractionSchema)
                    return payload2, used_model2, is_grounded2, ground_url2
                except Exception as exc2:
                    if not (
                        isinstance(exc2, ValueError)
                        or _is_grounding_unsupported_error(exc2)
                    ):
                        raise
                    log.debug(
                        "Grounded plain-text lookup fell back to standard structured JSON: %s",
                        exc2,
                    )
            elif _is_grounding_unsupported_error(exc):
                log.debug(
                    "Google Search grounding unsupported; falling back to structured JSON: %s",
                    exc,
                )
            else:
                raise

        # Attempt 3: Standard structured JSON without Google Search grounding
        cfg_standard = types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=response_schema,
            temperature=0.2,
        )
        resp3, used_model3 = _invoke_with_failover(
            active_client,
            contents,
            cfg_standard,
            primary_model=preferred_model,
        )
        payload3 = _extract_response_payload(resp3)
        return payload3, used_model3, False, None
    finally:
        if local_client is not None and hasattr(local_client, "close"):
            try:
                local_client.close()
            except Exception:
                pass


def _build_result_from_gemini_payload(
    payload: dict[str, Any],
    *,
    price: Optional[float] = None,
    image_url: Optional[str] = None,
    matched_url: Optional[str] = None,
    grounded: bool = False,
    cached: bool = False,
    size_guide: Optional[BrandSizeGuide] = None,
    model_used: Optional[str] = None,
) -> GarmentInspectionResult:
    resolved_model = _normalize_model_name(model_used) or _resolve_primary_model()
    cat = normalize_inspector_category(str(payload.get("category") or ""))
    sub_range = payload.get("sub_range")
    if isinstance(sub_range, str):
        sub_range = sub_range.strip() or None
    else:
        sub_range = None

    est_size = str(payload.get("estimated_size") or "").strip()
    raw_size_conf = payload.get("size_confidence")
    size_conf = (
        0
        if (not est_size and raw_size_conf is None)
        else _clamp_conf(raw_size_conf, 0 if not est_size else 40)
    )

    raw_title = str(payload.get("title") or "Inspected Garment").strip() or "Inspected Garment"
    if _SCREENSHOT_FILENAME_RE.match(Path(raw_title).stem.strip()) or _SCREENSHOT_FILENAME_RE.match(raw_title):
        raw_title = "Uploaded Garment"

    resolved_url = _normalize_http_url(matched_url or payload.get("matched_url"))

    return GarmentInspectionResult(
        title=raw_title,
        brand=str(payload.get("brand") or "").strip(),
        sub_range=sub_range,
        category=cat,
        estimated_size=est_size,
        fabric_composition=str(payload.get("fabric_composition") or "").strip(),
        fabric_summary=str(payload.get("fabric_summary") or "").strip(),
        description=str(payload.get("description") or "").strip(),
        title_confidence=_clamp_conf(payload.get("title_confidence"), 75),
        brand_confidence=_clamp_conf(payload.get("brand_confidence"), 60),
        category_confidence=_clamp_conf(payload.get("category_confidence"), 80),
        size_confidence=size_conf,
        fabric_confidence=_clamp_conf(payload.get("fabric_confidence"), 65),
        reasoning_notes=str(payload.get("reasoning_notes") or "").strip(),
        price=price,
        image_url=image_url,
        matched_url=resolved_url,
        grounded=grounded,
        cached=cached,
        size_guide=size_guide,
        source="gemini",
        model_used=resolved_model,
    )


# ---------------------------------------------------------------------------
# Deterministic Local Fallbacks
# ---------------------------------------------------------------------------
def _decode_rgb_image(image_bytes: bytes) -> Image.Image:
    if not image_bytes:
        raise ValueError("Empty image upload")
    try:
        with Image.open(BytesIO(image_bytes)) as raw_img:
            return raw_img.convert("RGB")
    except (OSError, UnidentifiedImageError) as exc:
        raise ValueError(f"Invalid image file: {exc}") from exc


def _prepare_image_for_gemini(
    image_bytes: bytes,
    *,
    max_edge: int = GEMINI_IMAGE_MAX_EDGE_PX,
    quality: int = GEMINI_IMAGE_JPEG_QUALITY,
) -> bytes:
    """Convert image to RGB, cap longest edge at 1024px proportionally, and JPEG-compress."""
    rgb = _decode_rgb_image(image_bytes)
    try:
        if max(rgb.size) > max_edge:
            resampling = getattr(Image, "Resampling", Image).LANCZOS
            rgb.thumbnail((max_edge, max_edge), resample=resampling)
        buf = BytesIO()
        rgb.save(buf, format="JPEG", quality=quality, optimize=True)
        return buf.getvalue()
    finally:
        rgb.close()


def _prepare_image(image_bytes: bytes) -> tuple[Image.Image, bytes, str]:
    rgb = _decode_rgb_image(image_bytes)
    return rgb, _prepare_image_for_gemini(image_bytes), "image/jpeg"


def _fallback_inspect_image(
    pil_img: Image.Image,
    filename: str = "",
    *,
    use_vision_hints: bool = True,
    vision_engine: Optional[FashionSigLIPEngine] = None,
    fallback_reason: Optional[str] = None,
) -> GarmentInspectionResult:
    stem = Path(filename).stem if filename else ""
    clean_stem = re.sub(r"[_\-]+", " ", stem).strip()
    is_screenshot = is_screenshot_filename(filename)
    is_generic_name = is_screenshot or not clean_stem or bool(_GENERIC_FILENAME_RE.match(stem.strip()))

    if is_generic_name:
        brand, sub_range, brand_conf = "", None, 0
        text_cat: Optional[InspectorCategory] = None
    else:
        brand, sub_range, brand_conf = _detect_brand_and_subrange(clean_stem)
        raw_cls = classify_category(clean_stem)
        text_cat = normalize_inspector_category(raw_cls) if raw_cls != "other" else None

    vision_cat: Optional[InspectorCategory] = None
    vision_conf = 0
    if use_vision_hints:
        try:
            vision_cat, vision_conf, _ = _vision_category_hint(
                pil_img, vision_engine=vision_engine
            )
        except Exception as exc:
            log.debug("FashionSigLIP category hint unavailable: %s", exc)

    if text_cat is not None:
        category = text_cat
        category_conf = 82 if (vision_cat == text_cat) else 72
    elif vision_cat is not None:
        category = vision_cat
        category_conf = vision_conf
    else:
        category = "knitwear_top"
        category_conf = 30

    colour_hint = _dominant_colour_hint(pil_img)

    if not is_generic_name and len(clean_stem) >= 3:
        title = clean_stem.title()[:120]
        title_conf = 72
    elif is_screenshot:
        title = "Uploaded Garment"
        title_conf = 25
    else:
        cat_label = category.replace("_", " ").title()
        prefix = f"{brand} " if brand else ""
        title = f"{prefix}{colour_hint} {cat_label}".strip()
        title_conf = 42

    if is_generic_name:
        est_size, size_conf = "", 0
        parsed_fabric = None
    else:
        est_size, size_conf = _extract_size_from_text(clean_stem, category)
        parsed_fabric = extract_fabric(clean_stem) if clean_stem else None

    typical_comp, typical_desc = _CATEGORY_TYPICAL_FABRIC[category]
    if parsed_fabric:
        fabric_comp = parsed_fabric
        fabric_conf = 72
        desc = f"{colour_hint} {category.replace('_', ' ')} featuring {parsed_fabric}."
    else:
        fabric_comp = typical_comp
        fabric_conf = 28
        desc = f"{colour_hint} {category.replace('_', ' ')} — {typical_desc.lower()}."

    notes_parts = [_format_fallback_note(fallback_reason)]
    if text_cat is not None and vision_cat is not None:
        notes_parts.append(
            f"Filename matched '{text_cat}' and FashionSigLIP visual hint suggested '{vision_cat}'."
        )
    elif vision_cat is not None:
        notes_parts.append(f"Category inferred via local FashionSigLIP image-text match ('{vision_cat}').")
    if not est_size:
        notes_parts.append("No size tag parsed from filename; enter size manually.")
    elif size_conf < 50:
        notes_parts.append("Low size certainty; please confirm size.")

    return GarmentInspectionResult(
        title=title,
        brand=brand,
        sub_range=sub_range,
        category=category,
        estimated_size=est_size,
        fabric_composition=fabric_comp,
        description=desc,
        title_confidence=title_conf,
        brand_confidence=brand_conf,
        category_confidence=category_conf,
        size_confidence=size_conf,
        fabric_confidence=fabric_conf,
        reasoning_notes=" ".join(notes_parts),
        source="local_fallback",
    )


def _sync_scrape_product_url(
    url: str,
    sources_cfg: SourcesConfig,
    *,
    timeout: float = 5.0,
) -> Optional[ScrapedProduct]:
    if is_blocked_domain(url, sources_cfg.blocked_domains):
        raise SourceBlocked(f"{domain_of(url)} is in blocked_domains")

    dom = domain_of(url)
    source = next(
        (
            s
            for s in sources_cfg.whitelisted_sources
            if s.domain == dom or dom.endswith("." + s.domain) or s.domain.endswith("." + dom)
        ),
        None,
    ) or Source(
        name=dom or "External URL",
        url=f"https://{dom or 'example.com'}",
        type="crawl4ai",
        tier="high_street",
    )

    parsed = urlparse(url)
    m_shopify = re.search(r"(/products/[^/?#]+)", parsed.path)
    if m_shopify:
        json_url = f"{parsed.scheme or 'https'}://{parsed.netloc}{m_shopify.group(1)}.json"
        try:
            with httpx.Client(
                headers={"User-Agent": USER_AGENT, "Accept": "application/json"},
                timeout=timeout,
                follow_redirects=True,
            ) as client:
                r = client.get(json_url)
            if r.status_code == 200:
                payload = r.json()
                if isinstance(payload, dict) and isinstance(payload.get("product"), dict):
                    items = parse_shopify_products({"products": [payload["product"]]}, source)
                    if items:
                        return items[0]
        except (httpx.HTTPError, ValueError):
            pass

    try:
        with httpx.Client(
            headers={"User-Agent": USER_AGENT, "Accept": "text/html,application/xhtml+xml"},
            timeout=timeout,
            follow_redirects=True,
        ) as client:
            resp = client.get(url)
        if resp.text:
            _check_block(resp.status_code, resp.text, None)
            if resp.status_code < 400:
                return _extract_single_product_from_html(resp.text, source, url)
    except SourceBlocked:
        raise
    except (httpx.HTTPError, ValueError):
        return None
    return None


def _fallback_inspect_url(
    url: str,
    *,
    scraped: Optional[ScrapedProduct] = None,
    sources_cfg: Optional[SourcesConfig] = None,
    fallback_reason: Optional[str] = None,
) -> GarmentInspectionResult:
    parsed = urlparse(url)
    dom = domain_of(url)
    slug = Path(parsed.path.rstrip("/")).name
    slug_clean = re.sub(r"[-_]+", " ", slug).strip()

    matched_source = None
    if sources_cfg is not None:
        matched_source = next(
            (
                s
                for s in sources_cfg.whitelisted_sources
                if s.domain == dom or dom.endswith("." + s.domain) or s.domain.endswith("." + dom)
            ),
            None,
        )

    combined_text = " ".join(
        p
        for p in (
            scraped.title if scraped else "",
            scraped.brand if scraped else "",
            scraped.description if scraped else "",
            slug_clean,
            url,
        )
        if p
    )

    brand, sub_range, brand_conf = _detect_brand_and_subrange(combined_text, domain=dom)
    if not brand and scraped and scraped.brand:
        brand = scraped.brand.strip()
        brand_conf = max(brand_conf, 76)
    elif not brand and matched_source is not None:
        brand = default_brand(matched_source)
        brand_conf = max(brand_conf, 72)

    if scraped and scraped.title:
        title = scraped.title.strip()[:250]
        title_conf = 88
    elif slug_clean:
        title = slug_clean.title()[:250]
        title_conf = 64
    else:
        title = f"Product from {dom or 'Store'}"
        title_conf = 35

    raw_cat = (
        scraped.category
        if (scraped and scraped.category and scraped.category != "other")
        else classify_category(title, slug_clean)
    )
    category = normalize_inspector_category(raw_cat)
    if raw_cat != "other":
        cat_conf = 84 if (scraped and scraped.category and scraped.category != "other") else 72
    else:
        cat_conf = 35

    # Size from scraped sizes or URL slug; never infer from user personal stats or guess "32x30"
    if scraped and scraped.sizes_available:
        est_size = str(scraped.sizes_available[0]).strip()
        size_conf = 52
        size_note = f"Multiple retail sizes found ({', '.join(scraped.sizes_available[:4])}); please select yours."
    else:
        est_size, size_conf = _extract_size_from_text(f"{title} {slug_clean}", category)
        size_note = (
            "No explicit size in listing metadata; enter size manually."
            if not est_size
            else "Size inferred from listing text; please verify."
        )

    scraped_fabric = scraped.fabric if (scraped and scraped.fabric) else extract_fabric(combined_text)
    typical_comp, typical_desc = _CATEGORY_TYPICAL_FABRIC[category]
    if scraped_fabric:
        fabric_comp = scraped_fabric
        fabric_conf = 82 if (scraped and scraped.fabric) else 70
        desc = (scraped.description[:220] if scraped and scraped.description else f"{category.replace('_', ' ').title()} in {scraped_fabric}.")
    else:
        fabric_comp = typical_comp
        fabric_conf = 28
        desc = (scraped.description[:220] if scraped and scraped.description else typical_desc)

    notes_parts = [_format_fallback_note(fallback_reason)]
    if scraped is not None:
        notes_parts.append("Parsed public product metadata from listing.")
    else:
        notes_parts.append("Page unreachable or unparsed; inferred from URL path.")
    notes_parts.append(size_note)

    return GarmentInspectionResult(
        title=title,
        brand=brand,
        sub_range=sub_range,
        category=category,
        estimated_size=est_size,
        fabric_composition=fabric_comp,
        description=desc,
        title_confidence=title_conf,
        brand_confidence=brand_conf,
        category_confidence=cat_conf,
        size_confidence=size_conf,
        fabric_confidence=fabric_conf,
        reasoning_notes=" ".join(notes_parts),
        price=scraped.current_price if scraped else None,
        image_url=scraped.image_url if scraped else None,
        source="local_fallback",
    )


def fallback_inspect_image_fast(
    image_bytes: bytes,
    filename: str = "",
    *,
    fallback_reason: Optional[str] = None,
) -> GarmentInspectionResult:
    """Immediate deterministic image fallback without network calls or heavy vision inference."""
    pil_img = _decode_rgb_image(image_bytes)
    return _fallback_inspect_image(
        pil_img,
        filename=filename,
        use_vision_hints=False,
        fallback_reason=fallback_reason,
    )


def fallback_inspect_url_fast(
    url: str,
    *,
    sources_cfg: Optional[SourcesConfig] = None,
    scraped: Optional[ScrapedProduct] = None,
    fallback_reason: Optional[str] = None,
) -> GarmentInspectionResult:
    """Immediate deterministic URL fallback without remote API or scraping calls."""
    cfg = sources_cfg or load_sources()
    canon = canonical_url((url or "").strip())
    return _fallback_inspect_url(
        canon,
        scraped=scraped,
        sources_cfg=cfg,
        fallback_reason=fallback_reason,
    )


def fallback_enrich_garment_fast(
    brand: str,
    title: str,
    category: Optional[str] = None,
    *,
    fallback_reason: Optional[str] = None,
) -> GarmentInspectionResult:
    """Immediate deterministic enrichment fallback when Gemini or Search Grounding is unavailable."""
    clean_brand = (brand or "").strip()
    clean_title = (title or "").strip()
    if not clean_brand and not clean_title:
        raise ValueError("Please enter a brand or garment title to enrich.")

    combined = " ".join(part for part in (clean_brand, clean_title) if part)
    det_brand, sub_range, det_brand_conf = _detect_brand_and_subrange(combined)
    out_brand = clean_brand or det_brand
    brand_conf = 90 if clean_brand else det_brand_conf

    raw_cat = category.strip() if isinstance(category, str) and category.strip() else ""
    cls_cat = classify_category(clean_title, clean_brand)
    if raw_cat:
        out_cat = normalize_inspector_category(raw_cat)
        cat_conf = 82
    elif cls_cat != "other":
        out_cat = normalize_inspector_category(cls_cat)
        cat_conf = 74
    else:
        out_cat = "knitwear_top"
        cat_conf = 35

    parsed_fabric = extract_fabric(combined)
    typical_comp, typical_desc = _CATEGORY_TYPICAL_FABRIC[out_cat]
    if parsed_fabric:
        fabric_comp = parsed_fabric
        fabric_conf = 72
        desc = (
            f"{out_brand} {out_cat.replace('_', ' ')} featuring {parsed_fabric}."
            if out_brand
            else f"{out_cat.replace('_', ' ').title()} featuring {parsed_fabric}."
        )
    else:
        fabric_comp = typical_comp
        fabric_conf = 32
        desc = typical_desc

    out_title = clean_title or f"{out_brand} {out_cat.replace('_', ' ').title()}".strip()
    title_conf = 85 if clean_title else 45
    return GarmentInspectionResult(
        title=out_title,
        brand=out_brand,
        sub_range=sub_range,
        category=out_cat,
        estimated_size="",
        fabric_composition=fabric_comp,
        description=desc,
        title_confidence=title_conf,
        brand_confidence=brand_conf,
        category_confidence=cat_conf,
        size_confidence=0,
        fabric_confidence=fabric_conf,
        reasoning_notes=_format_fallback_note(fallback_reason),
        matched_url=None,
        grounded=False,
        source="local_fallback",
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def _parse_range_pair(lo_raw: Any, hi_raw: Any) -> Optional[tuple[float, float]]:
    def _to_float(v: Any) -> Optional[float]:
        if v is None or isinstance(v, bool):
            return None
        try:
            f = float(v)
            return round(f, 1) if f > 0 else None
        except (TypeError, ValueError):
            return None

    lo = _to_float(lo_raw)
    hi = _to_float(hi_raw)
    if lo is None and hi is None:
        return None
    if lo is None:
        lo = hi
    elif hi is None:
        hi = lo
    assert lo is not None and hi is not None
    if lo > hi:
        lo, hi = hi, lo
    return (lo, hi)


def resolve_brand_size_guide(
    brand: str,
    category: Optional[str],
    size_label: str,
    *,
    allow_gemini: bool = True,
    api_key: Optional[str] = None,
    client: Any = None,
    cache_path: Optional[Path] = None,
    use_cache: bool = True,
) -> Optional[BrandSizeGuide]:
    """Resolve brand-specific measurements (cm & inches) via cache, built-in charts, or Gemini Search."""
    raw_brand = (brand or "").strip()
    raw_size = (size_label or "").strip()
    raw_cat = (category or "").strip()
    if not raw_size:
        return None

    norm_cat = normalize_inspector_category(raw_cat) if raw_cat else ""
    if norm_cat == "accessories":
        return None

    if use_cache and raw_brand:
        cached_guide = InspectorCache(cache_path).get_size_guide(
            raw_brand, norm_cat or raw_cat, raw_size
        )
        if cached_guide is not None:
            return populate_size_guide_units(cached_guide).model_copy(
                update={"source": "cache"}
            )

    builtin = lookup_builtin_brand_size_guide(raw_brand, norm_cat or raw_cat, raw_size)
    if builtin is not None:
        return builtin

    if not allow_gemini or not raw_brand:
        return None

    key = _resolve_api_key(api_key)
    if client is None and not key:
        return None

    brand_disp = canonical_brand_display(raw_brand)
    prompt = (
        "You are a menswear & apparel sizing specialist.\n"
        "Look up the official menswear size guide measurements for:\n"
        f"- Brand: {brand_disp}\n"
        f"- Garment Category: {norm_cat or 'menswear'}\n"
        f"- Size Label: {raw_size}\n\n"
        "Return ONLY valid JSON with numeric min/max bounds (use null when not applicable):\n"
        "chest_cm_min, chest_cm_max, chest_in_min, chest_in_max, "
        "waist_cm_min, waist_cm_max, waist_in_min, waist_in_max, "
        "sleeve_cm_min, sleeve_cm_max, sleeve_in_min, sleeve_in_max, "
        "inseam_cm_min, inseam_cm_max, inseam_in_min, inseam_in_max, "
        "back_length_cm_min, back_length_cm_max, back_length_in_min, back_length_in_max, "
        "measurement_basis ('body' or 'garment'), notes."
    )
    try:
        payload, _used_model, was_grounded, _grounding_url = _call_gemini_grounded(
            [prompt],
            api_key=key,
            client=client,
            response_schema=_GeminiSizeGuideSchema,
        )
        basis_raw = str(payload.get("measurement_basis") or "body").strip().lower()
        basis: Literal["body", "garment"] = "garment" if basis_raw == "garment" else "body"
        guide = populate_size_guide_units(
            BrandSizeGuide(
                brand=brand_disp,
                category=norm_cat or raw_cat or "general",
                size_label=raw_size,
                canonical_size=raw_size.upper() if len(raw_size) <= 4 else raw_size,
                chest_cm=_parse_range_pair(payload.get("chest_cm_min"), payload.get("chest_cm_max")),
                chest_in=_parse_range_pair(payload.get("chest_in_min"), payload.get("chest_in_max")),
                waist_cm=_parse_range_pair(payload.get("waist_cm_min"), payload.get("waist_cm_max")),
                waist_in=_parse_range_pair(payload.get("waist_in_min"), payload.get("waist_in_max")),
                sleeve_cm=_parse_range_pair(payload.get("sleeve_cm_min"), payload.get("sleeve_cm_max")),
                sleeve_in=_parse_range_pair(payload.get("sleeve_in_min"), payload.get("sleeve_in_max")),
                inseam_cm=_parse_range_pair(payload.get("inseam_cm_min"), payload.get("inseam_cm_max")),
                inseam_in=_parse_range_pair(payload.get("inseam_in_min"), payload.get("inseam_in_max")),
                back_length_cm=_parse_range_pair(
                    payload.get("back_length_cm_min"), payload.get("back_length_cm_max")
                ),
                back_length_in=_parse_range_pair(
                    payload.get("back_length_in_min"), payload.get("back_length_in_max")
                ),
                measurement_basis=basis,
                source="gemini_grounded" if was_grounded else "gemini",
                notes=str(payload.get("notes") or "").strip(),
            )
        )
        has_measurements = any(
            getattr(guide, field) is not None
            for field in (
                "chest_cm",
                "chest_in",
                "waist_cm",
                "waist_in",
                "sleeve_cm",
                "sleeve_in",
                "inseam_cm",
                "inseam_in",
                "back_length_cm",
                "back_length_in",
            )
        )
        if not has_measurements:
            return None
        if use_cache:
            InspectorCache(cache_path).set_size_guide(
                raw_brand, norm_cat or raw_cat, raw_size, guide
            )
        return guide
    except Exception as exc:
        log.debug("Gemini brand size guide lookup failed for %s %s: %s", raw_brand, raw_size, exc)
        return None


def _attach_size_guide_if_present(
    result: GarmentInspectionResult,
    *,
    size_override: Optional[str] = None,
    use_cache: bool = True,
    cache_path: Optional[Path] = None,
) -> GarmentInspectionResult:
    size_val = (size_override or result.estimated_size or "").strip()
    brand_val = (result.brand_display or result.brand or "").strip()
    if not size_val:
        return result
    if result.size_guide is not None and not size_override:
        return result
    guide = resolve_brand_size_guide(
        brand_val,
        result.category,
        size_val,
        allow_gemini=False,
        use_cache=use_cache,
        cache_path=cache_path,
    )
    if guide is None:
        return result
    return result.model_copy(update={"size_guide": guide})


def enrich_garment_from_details(
    brand: str,
    title: str,
    category: Optional[str] = None,
    image_bytes: Optional[bytes] = None,
    *,
    size_label: Optional[str] = None,
    api_key: Optional[str] = None,
    client: Any = None,
    preferred_model: Optional[str] = None,
    use_cache: bool = True,
    cache_path: Optional[Path] = None,
) -> GarmentInspectionResult:
    """Look up real product listing details via SQLite cache or Gemini Google Search grounding."""
    clean_brand = (brand or "").strip()
    clean_title = (title or "").strip()
    clean_cat = category.strip() if isinstance(category, str) and category.strip() else ""
    clean_size = (size_label or "").strip()
    if not clean_brand and not clean_title:
        raise ValueError("Please enter a brand or garment title to enrich.")

    if use_cache and clean_brand and clean_title:
        cached_hit = InspectorCache(cache_path).get_enrichment_result(clean_brand, clean_title)
        if cached_hit is not None:
            res_cached = cached_hit.model_copy(update={"cached": True})
            return _attach_size_guide_if_present(
                res_cached,
                size_override=clean_size or None,
                use_cache=use_cache,
                cache_path=cache_path,
            )

    key = _resolve_api_key(api_key)
    if client is not None or key:
        from google.genai import types

        query_label = " ".join(part for part in (clean_brand, clean_title) if part)
        cat_hint = normalize_inspector_category(clean_cat) if clean_cat else "auto"
        prompt = (
            "You are a menswear & apparel product research specialist.\n"
            "Search online for the real official brand or retailer product listing matching:\n"
            f"- Brand: {clean_brand or '(unspecified)'}\n"
            f"- Item Title: {clean_title or '(unspecified)'}\n"
            f"- Category Hint: {cat_hint}\n"
            f"- Search Query Target: \"{query_label}\"\n\n"
            "Rules:\n"
            "- Keep the user's supplied brand and product identity intact rather than substituting another brand.\n"
            "- Extract the real retail fabric/material composition and weave/construction summary.\n"
            "- Output ONLY a single valid JSON object (no surrounding prose) with keys:\n"
            "  title, brand, sub_range (or null), category (one of: knitwear_top, smart_trousers, "
            "track_pants, footwear, outerwear, shirts, jeans, shorts, hoodie_sweatshirt, accessories), "
            "fabric_composition, fabric_summary, description, matched_url (exact verified product URL or null), "
            "title_confidence (0-100), brand_confidence (0-100), category_confidence (0-100), "
            "fabric_confidence (0-100), reasoning_notes."
        )
        contents: list[Any] = []
        if image_bytes:
            gemini_bytes = _prepare_image_for_gemini(image_bytes)
            contents.append(types.Part.from_bytes(data=gemini_bytes, mime_type="image/jpeg"))
        contents.append(prompt)

        try:
            payload, used_model, was_grounded, grounding_url = _call_gemini_grounded(
                contents,
                api_key=key,
                client=client,
                preferred_model=preferred_model,
                response_schema=_GeminiEnrichmentSchema,
            )
            payload_brand = str(payload.get("brand") or "").strip()
            out_brand = clean_brand or payload_brand
            sub_range_raw = payload.get("sub_range")
            sub_range = (
                sub_range_raw.strip() or None
                if isinstance(sub_range_raw, str)
                else None
            )
            if (
                clean_brand
                and payload_brand
                and payload_brand.lower() not in clean_brand.lower()
                and clean_brand.lower() not in payload_brand.lower()
            ):
                # Do not adopt a sub_range belonging to a different rejected brand
                sub_range = None

            payload_title = str(payload.get("title") or "").strip()
            out_title = clean_title or payload_title or "Inspected Garment"

            raw_cat = str(payload.get("category") or clean_cat or "").strip()
            out_cat = normalize_inspector_category(raw_cat)
            matched_url = _normalize_http_url(payload.get("matched_url")) or grounding_url

            fab_comp = str(payload.get("fabric_composition") or "").strip()
            fab_summary = str(payload.get("fabric_summary") or "").strip()
            desc = str(payload.get("description") or "").strip()
            notes = str(payload.get("reasoning_notes") or "").strip()
            if was_grounded:
                if "ground" not in notes.lower() and "search" not in notes.lower():
                    ground_note = (
                        f"Verified via Google Search grounding ({matched_url})."
                        if matched_url
                        else "Verified via Google Search grounding."
                    )
                    notes = f"{ground_note} {notes}".strip()
            elif "grounding" not in notes.lower():
                fallback_note = "Search grounding unavailable — enriched via standard Gemini knowledge."
                notes = f"{fallback_note} {notes}".strip()

            default_brand_conf = 88 if clean_brand else 75
            brand_conf = _clamp_conf(payload.get("brand_confidence"), default_brand_conf)
            if clean_brand:
                brand_conf = max(brand_conf, 85 if was_grounded else 80)

            res = GarmentInspectionResult(
                title=out_title,
                brand=out_brand,
                sub_range=sub_range,
                category=out_cat,
                estimated_size=clean_size,
                fabric_composition=fab_comp,
                description=desc,
                fabric_summary=fab_summary,
                title_confidence=_clamp_conf(
                    payload.get("title_confidence"), 88 if was_grounded else 80
                ),
                brand_confidence=brand_conf,
                category_confidence=_clamp_conf(
                    payload.get("category_confidence"), 86 if was_grounded else 78
                ),
                size_confidence=0,
                fabric_confidence=_clamp_conf(
                    payload.get("fabric_confidence"), 88 if was_grounded else 72
                ),
                reasoning_notes=notes,
                matched_url=matched_url,
                grounded=was_grounded,
                cached=False,
                source="gemini",
                model_used=_normalize_model_name(used_model) or _resolve_primary_model(),
            )
            res = _attach_size_guide_if_present(
                res,
                size_override=clean_size or None,
                use_cache=use_cache,
                cache_path=cache_path,
            )
            if use_cache and res.source == "gemini":
                cache = InspectorCache(cache_path)
                cache.set_enrichment_result(clean_brand, clean_title, res)
                if (out_brand, out_title) != (clean_brand, clean_title):
                    cache.set_enrichment_result(out_brand, out_title, res)
            return res
        except Exception as exc:
            err_detail = str(exc).strip() or type(exc).__name__
            log.warning("Gemini grounded enrichment failed; using local fallback: %s", err_detail)
            fb_res = fallback_enrich_garment_fast(
                clean_brand,
                clean_title,
                category=clean_cat or None,
                fallback_reason=f"Gemini API error: {err_detail[:320]}",
            )
            return _attach_size_guide_if_present(
                fb_res,
                size_override=clean_size or None,
                use_cache=use_cache,
                cache_path=cache_path,
            )

    fb_res = fallback_enrich_garment_fast(
        clean_brand,
        clean_title,
        category=clean_cat or None,
        fallback_reason=NO_API_KEY_MESSAGE,
    )
    return _attach_size_guide_if_present(
        fb_res,
        size_override=clean_size or None,
        use_cache=use_cache,
        cache_path=cache_path,
    )


def inspect_garment_image(
    image_bytes: bytes,
    filename: str = "",
    *,
    api_key: Optional[str] = None,
    use_vision_hints: bool = True,
    vision_engine: Optional[FashionSigLIPEngine] = None,
    client: Any = None,
    auto_enrich: bool = True,
    use_cache: bool = True,
    cache_path: Optional[Path] = None,
) -> GarmentInspectionResult:
    """Single-pass Gemini inspection + Google Search grounding with SHA-256 SQLite cache & local fallback."""
    if not image_bytes:
        raise ValueError("Empty image upload")

    image_sha256 = hashlib.sha256(image_bytes).hexdigest()
    if use_cache:
        cached_hit = InspectorCache(cache_path).get_image_result(image_sha256)
        if cached_hit is not None:
            res_cached = cached_hit.model_copy(update={"cached": True})
            return _attach_size_guide_if_present(
                res_cached,
                use_cache=use_cache,
                cache_path=cache_path,
            )

    key = _resolve_api_key(api_key)

    if client is not None or key:
        from google import genai
        from google.genai import types

        gemini_bytes = _prepare_image_for_gemini(image_bytes)
        safe_hint = (
            "uploaded_garment"
            if is_screenshot_filename(filename)
            else (Path(filename).name if filename else "garment_photo")
        )
        prompt = f"{_IMAGE_PROMPT}\nFilename hint (may be generic): {safe_hint}"
        contents = [
            types.Part.from_bytes(data=gemini_bytes, mime_type="image/jpeg"),
            prompt,
        ]
        local_client = None
        active_client = client
        if active_client is None:
            local_client = genai.Client(
                api_key=key,
                http_options=types.HttpOptions(timeout=GEMINI_HTTP_TIMEOUT_MS),
            )
            active_client = local_client
        try:
            if auto_enrich:
                payload, used_model, was_grounded, grounding_url = _call_gemini_grounded(
                    contents,
                    api_key=key,
                    client=active_client,
                    response_schema=_GeminiExtractionSchema,
                )
            else:
                call_out = _call_gemini_structured(contents, api_key=key, client=active_client)
                if isinstance(call_out, tuple):
                    payload, used_model = call_out
                else:
                    payload, used_model = call_out, _resolve_primary_model()
                was_grounded, grounding_url = False, None

            initial = _build_result_from_gemini_payload(
                payload,
                matched_url=grounding_url,
                grounded=False,
                cached=False,
                model_used=used_model,
            )

            identified_brand = initial.brand_display or initial.brand
            has_confident_identity = (
                bool(identified_brand)
                and bool(initial.title)
                and initial.title not in ("Uploaded Garment", "Inspected Garment")
                and initial.brand_confidence >= 55
                and initial.title_confidence >= 55
            )

            if auto_enrich and has_confident_identity and was_grounded:
                resolved_url = initial.matched_url or grounding_url
                is_grounded = True
            else:
                resolved_url = None
                is_grounded = False

            final_res = initial.model_copy(
                update={
                    "matched_url": resolved_url,
                    "grounded": is_grounded,
                    "cached": False,
                }
            )
            final_res = _attach_size_guide_if_present(
                final_res,
                use_cache=use_cache,
                cache_path=cache_path,
            )

            if use_cache and final_res.source == "gemini":
                cache = InspectorCache(cache_path)
                cache.set_image_result(image_sha256, final_res)
                if has_confident_identity:
                    cache.set_enrichment_result(identified_brand, final_res.title, final_res)

            return final_res
        except Exception as exc:
            err_detail = str(exc).strip() or type(exc).__name__
            log.warning("Gemini image inspection failed; using local fallback: %s", err_detail)
            pil_img = _decode_rgb_image(image_bytes)
            fb_res = _fallback_inspect_image(
                pil_img,
                filename=filename,
                use_vision_hints=use_vision_hints,
                vision_engine=vision_engine,
                fallback_reason=f"Gemini API error: {err_detail[:320]}",
            )
            return _attach_size_guide_if_present(
                fb_res,
                use_cache=use_cache,
                cache_path=cache_path,
            )
        finally:
            if local_client is not None and hasattr(local_client, "close"):
                try:
                    local_client.close()
                except Exception:
                    pass

    pil_img = _decode_rgb_image(image_bytes)
    fb_res = _fallback_inspect_image(
        pil_img,
        filename=filename,
        use_vision_hints=use_vision_hints,
        vision_engine=vision_engine,
        fallback_reason=NO_API_KEY_MESSAGE,
    )
    return _attach_size_guide_if_present(
        fb_res,
        use_cache=use_cache,
        cache_path=cache_path,
    )


def inspect_garment_url(
    url: str,
    *,
    api_key: Optional[str] = None,
    sources_cfg: Optional[SourcesConfig] = None,
    scraped: Optional[ScrapedProduct] = None,
    fetch_page: bool = True,
    timeout: float = 5.0,
    client: Any = None,
    use_cache: bool = True,
    cache_path: Optional[Path] = None,
) -> GarmentInspectionResult:
    """Inspect a product URL via public metadata + Gemini Flash (with self-healing discovery), falling back offline."""
    raw_url = (url or "").strip()
    parsed = urlparse(raw_url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError("Please enter a valid http/https product URL.")

    cfg = sources_cfg or load_sources()
    canon = canonical_url(raw_url)
    if is_blocked_domain(canon, cfg.blocked_domains):
        raise SourceBlocked(f"{domain_of(canon)} is in blocked_domains")

    resolved_scraped = scraped
    if resolved_scraped is None and fetch_page:
        resolved_scraped = _sync_scrape_product_url(raw_url, cfg, timeout=timeout)

    key = _resolve_api_key(api_key)
    if client is not None or key:
        # Strict privacy boundary: send ONLY anonymized public product metadata & URL
        meta: dict[str, Any] = {"url": canon}
        if resolved_scraped is not None:
            meta.update(
                {
                    "title": resolved_scraped.title,
                    "brand": resolved_scraped.brand,
                    "source_name": resolved_scraped.source_name,
                    "current_price_gbp": resolved_scraped.current_price,
                    "rrp_gbp": resolved_scraped.rrp,
                    "fabric": resolved_scraped.fabric,
                    "sizes_available": resolved_scraped.sizes_available[:12],
                    "category_hint": resolved_scraped.category,
                    "description": (resolved_scraped.description or "")[:1500],
                }
            )
        prompt = (
            "You are a menswear & apparel cataloguing specialist. "
            "Given ONLY this public retail product URL and public listing metadata, extract structured JSON:\n"
            "- title: concise clean item title without store boilerplate.\n"
            "- brand: brand name (e.g. 'M&S', 'Crew Clothing', 'Hollister', 'Castore', 'Next', 'Uniqlo').\n"
            "- sub_range: collection/sub-range if present (e.g. 'Autograph', 'GoodMove', 'Self', 'AIRism'), else null.\n"
            "- category: map strictly to one of: knitwear_top, smart_trousers, track_pants, footwear, outerwear, shirts, jeans, shorts, hoodie_sweatshirt, accessories.\n"
            "- estimated_size: explicit size from URL/title if single-size listing, else '' with size_confidence 0 (NEVER guess '32x30' or another size).\n"
            "- fabric_composition: material composition or likely weave (e.g. '100% Extra-Fine Merino Wool', 'brushed cotton-blend fleece', 'woven polyester').\n"
            "- description: concise 1-sentence garment & fabric summary.\n"
            "- title_confidence, brand_confidence, category_confidence, size_confidence, fabric_confidence: integers 0-100.\n"
            "- reasoning_notes: brief note on metadata cues.\n\n"
            f"Product metadata JSON:\n{json.dumps(meta, ensure_ascii=False)}"
        )
        try:
            call_out = _call_gemini_structured([prompt], api_key=key, client=client)
            if isinstance(call_out, tuple):
                payload, used_model = call_out
            else:
                payload, used_model = call_out, _resolve_primary_model()
            res = _build_result_from_gemini_payload(
                payload,
                price=resolved_scraped.current_price if resolved_scraped else None,
                image_url=resolved_scraped.image_url if resolved_scraped else None,
                model_used=used_model,
            )
            return _attach_size_guide_if_present(
                res,
                use_cache=use_cache,
                cache_path=cache_path,
            )
        except Exception as exc:
            err_detail = str(exc).strip() or type(exc).__name__
            log.warning("Gemini URL inspection failed; using local fallback: %s", err_detail)
            fb_res = _fallback_inspect_url(
                canon,
                scraped=resolved_scraped,
                sources_cfg=cfg,
                fallback_reason=f"Gemini API error: {err_detail[:320]}",
            )
            return _attach_size_guide_if_present(
                fb_res,
                use_cache=use_cache,
                cache_path=cache_path,
            )

    fb_res = _fallback_inspect_url(
        canon,
        scraped=resolved_scraped,
        sources_cfg=cfg,
        fallback_reason=NO_API_KEY_MESSAGE,
    )
    return _attach_size_guide_if_present(
        fb_res,
        use_cache=use_cache,
        cache_path=cache_path,
    )
