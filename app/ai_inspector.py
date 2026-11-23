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

import importlib.util
import json
import logging
import os
import platform
import re
import sqlite3
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal, Optional, Sequence
from urllib.parse import parse_qs, unquote, urljoin, urlparse

import httpx
import numpy as np
from bs4 import BeautifulSoup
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
    extract_detail_fabric,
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
GEMINI_HTTP_TIMEOUT_MS = 20_000
GEMINI_IMAGE_MAX_EDGE_PX: int = 1024
GEMINI_IMAGE_JPEG_QUALITY: int = 85
GEMINI_MODEL_CACHE_PATH: Path = PROJECT_ROOT / "data" / ".gemini_model_cache.json"
GEMINI_MODEL_CACHE_TTL_SECONDS: int = 24 * 60 * 60
GEMINI_RATE_LIMIT_COOLDOWN_SECONDS: int = 5 * 60
INSPECTOR_CACHE_PATH: Path = PROJECT_ROOT / "data" / "inspector_cache.sqlite"
DEFAULT_LOCAL_VLM_MODEL: str = "mlx-community/Qwen2.5-VL-3B-Instruct-4bit"
LOCAL_VLM_MODEL: str = (
    os.environ.get("LOCAL_VLM_MODEL", "").strip() or DEFAULT_LOCAL_VLM_MODEL
)
LOCAL_VLM_AUTO_DOWNLOAD: bool = (
    os.environ.get("LOCAL_VLM_AUTO_DOWNLOAD", "1").strip().lower()
    not in ("0", "false", "no")
)
DUCKDUCKGO_HTML_URL: str = "https://html.duckduckgo.com/html/"
ENRICH_CANDIDATE_IMAGE_TIMEOUT_SECONDS: float = 3.0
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
    "decathlon": "Decathlon",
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
    ("decathlon", "Decathlon"),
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
    ("kipsta", "Kipsta", "Decathlon"),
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


PreferenceRuleType = Literal[
    "avoid_trait",
    "prefer_trait",
    "avoid_brand",
    "avoid_category",
    "max_price_ratio",
]


class _GeminiPreferenceRuleItem(BaseModel):
    """One structured preference rule extracted from user Pass feedback."""

    rule_type: PreferenceRuleType
    target_value: str
    weight: float = -12.0


class _GeminiPassRulesSchema(BaseModel):
    """Structured JSON schema for plain-English Pass feedback parsing."""

    rules: list[_GeminiPreferenceRuleItem] = Field(default_factory=list)


class _GeminiBrandResolveSchema(BaseModel):
    """Structured JSON schema for brand and sub-range normalization."""

    canonical_brand: str
    sub_range: str = ""
    tier: str = "high_street"
    rationale: str = ""
    candidate_domains: list[str] = Field(default_factory=list)


def compute_engine_badge(
    source: str,
    *,
    cached: bool = False,
    model_used: Optional[str] = None,
) -> str:
    """Return a concise UI badge identifying which tier answered inspection."""
    del cached
    if source == "gemini":
        return "☁️ Gemini Flash (Free Tier)"
    if source == "local_vlm":
        short_name = "Qwen2.5-VL-3B"
        if model_used:
            tail = model_used.strip().rsplit("/", 1)[-1]
            cleaned = re.sub(r"(?i)(?:-instruct)?-\d+bit$", "", tail).strip()
            if cleaned and "qwen2.5-vl-3b" not in cleaned.lower():
                short_name = cleaned
        return f"🖥️ Local M3 VLM ({short_name})"
    return "🧭 Local FashionSigLIP"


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
    visual_match_score: Optional[float] = None
    grounded: bool = False
    cached: bool = False
    size_guide: Optional[BrandSizeGuide] = None
    source: Literal["gemini", "local_vlm", "local_fallback"] = "local_fallback"
    model_used: Optional[str] = None

    @property
    def engine_badge(self) -> str:
        return compute_engine_badge(self.source, model_used=self.model_used)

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
        data = self.model_dump(mode="json")
        data["engine_badge"] = self.engine_badge
        return data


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


_SWEATSHIRT_FABRIC_RE = re.compile(
    r"\b(?:loop[\s-]?back|french[\s-]+terry|sweatshirts?|fleece|cotton(?:[\s-]+blend)?[\s-]+jersey)\b",
    re.I,
)
_KNIT_YARN_RE = re.compile(
    r"\b(?:knitted|rib[\s-]?knit|cable|merino|(?:lambs)?wool|cashmere|yarns?)\b",
    re.I,
)


def _reconcile_category_with_fabric(
    category: InspectorCategory,
    fabric_summary: Optional[str] = "",
    reasoning_notes: Optional[str] = "",
    title: Optional[str] = "",
) -> InspectorCategory:
    """Reconcile sweatshirt/loopback/jersey fabrics misclassified as knitwear_top or shirts."""
    if category not in ("knitwear_top", "shirts"):
        return category
    combined = " ".join(
        part.strip()
        for part in (fabric_summary, reasoning_notes, title)
        if isinstance(part, str) and part.strip()
    )
    if not combined:
        return category
    if _SWEATSHIRT_FABRIC_RE.search(combined) and not _KNIT_YARN_RE.search(combined):
        return "hoodie_sweatshirt"
    return category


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
# Persistent Local SQLite Cache (data/inspector_cache.sqlite — brand size guides only)
# ---------------------------------------------------------------------------
def _utc_iso_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class InspectorCache:
    """Thread-safe persistent SQLite cache strictly for brand size guides (brand_size_guide_cache)."""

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
                conn.execute("DROP TABLE IF EXISTS image_inspection_cache")
                conn.execute("DROP TABLE IF EXISTS product_enrichment_cache")
                conn.execute("DROP TABLE IF EXISTS web_lookup_cache")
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
# Pure Vision Structured Extraction Prompt (Zero-Billing / Offline Safe)
# ---------------------------------------------------------------------------
_CATEGORY_GUIDANCE = (
    "map strictly to one of: knitwear_top, smart_trousers, track_pants, footwear, "
    "outerwear, shirts, jeans, shorts, hoodie_sweatshirt, accessories. "
    "Distinguish carefully: use 'hoodie_sweatshirt' for smooth cotton-jersey, "
    "loopback/French terry, or fleece half-zips, quarter-zips, crewnecks, sweatshirts, "
    "and hoodies; use 'knitwear_top' ONLY for garments with visible knitted yarn texture "
    "(ribbed, cable, waffle, fine-gauge, merino, lambswool, or cashmere sweaters, "
    "jumpers, knitted half-zips, and cardigans)."
)

_IMAGE_PROMPT = (
    "You are a menswear & apparel garment cataloguing specialist. "
    "Analyze ONLY the garment visible in this single photo (and the filename hint if provided).\n"
    "Closely inspect subtle non-text brand marks and construction signatures in addition to any printed labels: "
    "check shoe tongue emblems, heel tabs, midsole/outsole logos, chest crests and tonal or contrast embroidery, "
    "woven side/hem tabs, branded zipper pulls or hardware, and distinctive panel or stitching signatures.\n"
    "Return structured JSON with:\n"
    "- title: concise descriptive item name based solely on what is visible (colour, garment type, neckline or silhouette).\n"
    "- brand: manufacturer or parent brand whenever visibly printed/embroidered on the garment/tag OR strongly "
    "identified by an unmistakable non-text emblem, chest crest, shoe tongue/heel tab mark, zipper pull, or distinctive "
    "panel/stitching signature; return empty string '' ONLY when visual cues are genuinely ambiguous (never randomly guess a brand).\n"
    "- sub_range: leave empty (\"\") unless a specific sub-range, sports line, or sub-brand is explicitly printed on a "
    "visible label or listing OR strongly identified alongside a parent brand by a recognizable visual emblem/mark "
    "(put the parent maker in 'brand' and the sub-brand/line in 'sub_range').\n"
    f"- category: {_CATEGORY_GUIDANCE}\n"
    "- estimated_size: read any visible neck/waist/collar/shoe size tag accurately (high confidence 80-98); if no size tag is visibly readable, return an empty string '' with size_confidence 0 (NEVER guess '32x30' or another size).\n"
    "- fabric_composition: likely fabric composition or weave identified visually or from standard garment knowledge for the visible garment (e.g. '80% Cotton, 20% Polyester', '100% Cotton loopback jersey', '100% Merino Wool', 'brushed cotton-blend fleece', 'quilted nylon', 'heavy cotton pique').\n"
    "- fabric_summary: concise fabric composition & weave summary (e.g. '80% Cotton, 20% Polyester — smooth loopback jersey').\n"
    "- description: 1 concise sentence describing fabric feel/weight, collar/silhouette, and colour.\n"
    "- title_confidence, brand_confidence, category_confidence, size_confidence, fabric_confidence: integers 0-100 reflecting true certainty.\n"
    "- reasoning_notes: brief 1-2 sentence explanation of observed visual cues (logos, non-text emblems, chest crests, tongue/heel tabs, zipper pulls, panel/stitching signatures, weave, silhouette, visible care/size labels)."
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
        if code in (429, 503, 504) or status_code in (429, 503, 504) or resp_code in (429, 503, 504):
            return True
        status = str(getattr(err, "status", "") or "").upper()
        if status in ("UNAVAILABLE", "RESOURCE_EXHAUSTED", "DEADLINE_EXCEEDED"):
            return True
        text = str(err)
        if re.search(r"\b(?:503|504|429)\b", text):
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


_GEMINI_COOLDOWN_LOCK = threading.Lock()
_GEMINI_COOLDOWN_UNTIL: float = 0.0


def _is_quota_exhausted_error(exc: BaseException) -> bool:
    """Return True when ``exc`` (or its cause chain) indicates HTTP 429 / RESOURCE_EXHAUSTED quota limit."""
    for err in _iter_exception_chain(exc):
        code = getattr(err, "code", None)
        status_code = getattr(err, "status_code", None)
        resp_code = getattr(getattr(err, "response", None), "status_code", None)
        if code == 429 or status_code == 429 or resp_code == 429:
            return True
        status = str(getattr(err, "status", "") or "").upper()
        if status == "RESOURCE_EXHAUSTED":
            return True
        text = str(err)
        if re.search(r"\b429\b", text):
            return True
        upper = text.upper()
        if any(
            tok in upper
            for tok in (
                "RESOURCE_EXHAUSTED",
                "TOO MANY REQUESTS",
                "RATE LIMIT",
                "QUOTA EXCEEDED",
                "QUOTA EXHAUSTED",
            )
        ):
            return True
    return False


def _is_rate_limit_error(exc: BaseException) -> bool:
    """Return True when ``exc`` (or its cause chain) indicates HTTP 429 / RESOURCE_EXHAUSTED."""
    return _is_quota_exhausted_error(exc)


def record_gemini_cooldown(
    duration_seconds: float = GEMINI_RATE_LIMIT_COOLDOWN_SECONDS,
) -> float:
    """Pause Tier-2 Gemini calls for ``duration_seconds`` (default 5 minutes) after a 429 block."""
    global _GEMINI_COOLDOWN_UNTIL
    until = time.monotonic() + max(0.0, float(duration_seconds))
    with _GEMINI_COOLDOWN_LOCK:
        _GEMINI_COOLDOWN_UNTIL = max(_GEMINI_COOLDOWN_UNTIL, until)
        return max(0.0, _GEMINI_COOLDOWN_UNTIL - time.monotonic())


def gemini_cooldown_remaining() -> float:
    """Return seconds remaining in the current Tier-2 Gemini 429 cooldown window."""
    with _GEMINI_COOLDOWN_LOCK:
        return max(0.0, _GEMINI_COOLDOWN_UNTIL - time.monotonic())


def is_gemini_in_cooldown() -> bool:
    """Return True when Gemini calls should currently skip straight to Tier 3 local VLM."""
    return gemini_cooldown_remaining() > 0.0


def reset_gemini_cooldown() -> None:
    """Clear any active Tier-2 Gemini 429 cooldown timer (primarily for isolated tests)."""
    global _GEMINI_COOLDOWN_UNTIL
    with _GEMINI_COOLDOWN_LOCK:
        _GEMINI_COOLDOWN_UNTIL = 0.0


def _invoke_with_failover(
    active_client: Any,
    contents: list[Any],
    config: Any,
    *,
    primary_model: Optional[str] = None,
    skip_transient_retry: bool = False,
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
            if skip_transient_retry and _is_quota_exhausted_error(exc):
                log.warning(
                    "Gemini model %s hit 429 / quota limit (%s); skipping second Gemini retry because local VLM is cached",
                    resolved_primary,
                    exc,
                )
                raise RuntimeError(first_err[:450]) from exc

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
    preferred_model: Optional[str] = None,
    response_schema: Any = _GeminiExtractionSchema,
    skip_transient_retry: bool = False,
) -> tuple[dict[str, Any], str]:
    """Call pure Gemini Flash structured JSON (zero paid grounding tools)."""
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
            response_schema=response_schema,
            temperature=0.2,
        )
        response, used_model = _invoke_with_failover(
            active_client,
            contents,
            config,
            primary_model=preferred_model,
            skip_transient_retry=skip_transient_retry,
        )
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
    preferred_model: Optional[str] = None,
    response_schema: Any = _GeminiExtractionSchema,
    skip_transient_retry: bool = False,
) -> tuple[dict[str, Any], str]:
    return _call_gemini(
        contents,
        api_key=api_key,
        client=client,
        preferred_model=preferred_model,
        response_schema=response_schema,
        skip_transient_retry=skip_transient_retry,
    )


def _build_result_from_payload(
    payload: dict[str, Any],
    *,
    source: Literal["gemini", "local_vlm", "local_fallback"] = "gemini",
    price: Optional[float] = None,
    image_url: Optional[str] = None,
    matched_url: Optional[str] = None,
    grounded: bool = False,
    cached: bool = False,
    size_guide: Optional[BrandSizeGuide] = None,
    model_used: Optional[str] = None,
) -> GarmentInspectionResult:
    if model_used is not None and str(model_used).strip():
        resolved_model = (
            _normalize_model_name(model_used)
            if source == "gemini"
            else str(model_used).strip()
        )
    elif source == "gemini":
        resolved_model = _resolve_primary_model()
    elif source == "local_vlm":
        resolved_model = _resolve_local_vlm_model()
    else:
        resolved_model = None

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

    fab_comp = str(payload.get("fabric_composition") or "").strip()
    fab_summary = str(payload.get("fabric_summary") or "").strip()
    desc = str(payload.get("description") or "").strip()
    notes = str(payload.get("reasoning_notes") or "").strip()
    fabric_context = " ".join(p for p in (fab_summary, fab_comp, desc) if p)
    cat = _reconcile_category_with_fabric(cat, fabric_context, notes, raw_title)

    resolved_url = _normalize_http_url(matched_url or payload.get("matched_url"))

    return GarmentInspectionResult(
        title=raw_title,
        brand=str(payload.get("brand") or "").strip(),
        sub_range=sub_range,
        category=cat,
        estimated_size=est_size,
        fabric_composition=fab_comp,
        fabric_summary=fab_summary,
        description=desc,
        title_confidence=_clamp_conf(payload.get("title_confidence"), 75),
        brand_confidence=_clamp_conf(payload.get("brand_confidence"), 60),
        category_confidence=_clamp_conf(payload.get("category_confidence"), 80),
        size_confidence=size_conf,
        fabric_confidence=_clamp_conf(payload.get("fabric_confidence"), 65),
        reasoning_notes=notes,
        price=price,
        image_url=image_url,
        matched_url=resolved_url,
        grounded=grounded,
        cached=cached,
        size_guide=size_guide,
        source=source,
        model_used=resolved_model,
    )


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
    return _build_result_from_payload(
        payload,
        source="gemini",
        price=price,
        image_url=image_url,
        matched_url=matched_url,
        grounded=grounded,
        cached=cached,
        size_guide=size_guide,
        model_used=model_used,
    )


# ---------------------------------------------------------------------------
# Free Local Web Search & Scrape Helper (DuckDuckGo HTML + ingestor.py)
# ---------------------------------------------------------------------------
_SKIP_WEB_LOOKUP_DOMAINS: frozenset[str] = frozenset(
    {
        "duckduckgo.com",
        "youtube.com",
        "youtu.be",
        "pinterest.com",
        "pinterest.co.uk",
        "tiktok.com",
        "instagram.com",
        "facebook.com",
        "twitter.com",
        "x.com",
        "reddit.com",
        "wikipedia.org",
        "ebay.com",
        "ebay.co.uk",
        "vinted.co.uk",
        "vinted.com",
        "depop.com",
        "poshmark.com",
    }
)

_FABRIC_LINE_KEYWORDS: tuple[str, ...] = (
    "cotton",
    "wool",
    "merino",
    "cashmere",
    "polyester",
    "nylon",
    "polyamide",
    "elastane",
    "spandex",
    "lycra",
    "viscose",
    "modal",
    "tencel",
    "lyocell",
    "linen",
    "acrylic",
    "fleece",
    "twill",
    "pique",
    "poplin",
    "oxford",
    "corduroy",
    "jersey",
    "composition",
    "material",
    "fabric",
    "lining",
    "shell",
    "outer:",
    "upper",
    "outsole",
    "midsole",
    "sole",
    "rubber",
    "mesh",
    "leather",
    "suede",
    "synthetic",
    "polyurethane",
    "eva",
)


def _decode_ddg_href(href: Optional[str]) -> Optional[str]:
    if not isinstance(href, str):
        return None
    raw = href.strip()
    if not raw:
        return None
    if raw.startswith("//"):
        raw = f"https:{raw}"
    parsed = urlparse(raw)
    if "duckduckgo.com" in parsed.netloc.lower():
        if "y.js" in parsed.path.lower() or "ad_provider=" in parsed.query.lower():
            return None
        qs = parse_qs(parsed.query)
        target_list = qs.get("uddg")
        if target_list:
            return _normalize_http_url(unquote(target_list[0]))
        return None
    return _normalize_http_url(raw)


def _extract_fabric_excerpt(html_text: str, max_chars: int = 1600) -> str:
    if not html_text:
        return ""
    soup = BeautifulSoup(html_text, "html.parser")
    for tag in soup(["script", "style", "noscript", "svg", "nav", "footer"]):
        tag.decompose()
    raw_lines = [
        re.sub(r"\s+", " ", line).strip()
        for line in soup.get_text("\n").splitlines()
    ]
    selected: list[str] = []
    seen: set[str] = set()
    for line in raw_lines:
        if len(line) < 4 or len(line) > 320:
            continue
        low = line.lower()
        has_pct_fabric = bool(re.search(r"\b\d{1,3}\s*%\s*[a-z]{3,}", low))
        if not has_pct_fabric and not any(kw in low for kw in _FABRIC_LINE_KEYWORDS):
            continue
        if low in seen:
            continue
        seen.add(low)
        selected.append(line)
        if sum(len(s) + 3 for s in selected) >= max_chars:
            break
    return " | ".join(selected)[:max_chars]


def _make_lookup_source(url: str, cfg: SourcesConfig) -> Source:
    dom = domain_of(url)
    matched = next(
        (
            s
            for s in cfg.whitelisted_sources
            if s.domain == dom or dom.endswith("." + s.domain) or s.domain.endswith("." + dom)
        ),
        None,
    )
    if matched is not None:
        return matched
    return Source(
        name=dom or "Web Search",
        url=f"https://{dom or 'example.com'}",
        type="crawl4ai",
        tier="high_street",
    )


_NON_PRODUCT_IMG_RE = re.compile(
    r"(?:\b(?:logo|icon|sprite|pixel|spacer|badge|favicon|avatar)\b|\.svg(?:\?|$))",
    re.I,
)


def _make_enrichment_http_client(
    *,
    timeout: float = 5.0,
    accept: str = "text/html,application/xhtml+xml",
) -> httpx.Client:
    """Create a short-lived httpx.Client for web product & thumbnail lookups."""
    return httpx.Client(
        headers={"User-Agent": USER_AGENT, "Accept": accept},
        timeout=httpx.Timeout(timeout),
        follow_redirects=True,
    )


def _extract_primary_image_url(html_text: str, page_url: str) -> Optional[str]:
    """Extract og:image / twitter:image / primary product image URL from a product page."""
    if not html_text:
        return None
    soup = BeautifulSoup(html_text, "html.parser")

    def _resolve(raw: Optional[str]) -> Optional[str]:
        if not isinstance(raw, str):
            return None
        val = raw.strip()
        if not val or val.startswith("data:"):
            return None
        return _normalize_http_url(urljoin(page_url, val))

    def _meta_val(prop: str, attr: str = "property") -> Optional[str]:
        el = soup.find("meta", attrs={attr: prop})
        if el is None or not el.get("content"):
            return None
        return str(el.get("content")).strip() or None

    for prop, attr in (
        ("og:image:secure_url", "property"),
        ("og:image", "property"),
        ("og:image", "name"),
        ("twitter:image", "name"),
        ("twitter:image", "property"),
    ):
        resolved = _resolve(_meta_val(prop, attr))
        if resolved and not _NON_PRODUCT_IMG_RE.search(resolved):
            return resolved

    link_img = soup.find(
        "link",
        attrs={
            "rel": lambda rel_val: bool(
                rel_val
                and "image_src"
                in [
                    str(tok).lower()
                    for tok in (rel_val if isinstance(rel_val, list) else [rel_val])
                ]
            )
        },
    )
    if link_img and link_img.get("href"):
        resolved = _resolve(str(link_img.get("href")))
        if resolved and not _NON_PRODUCT_IMG_RE.search(resolved):
            return resolved

    itemprop_img = soup.find("img", attrs={"itemprop": "image"})
    img_candidates = [itemprop_img] if itemprop_img is not None else []
    img_candidates.extend(soup.find_all("img", limit=15))
    for img in img_candidates:
        if img is None:
            continue
        alt = str(img.get("alt") or "")
        if _NON_PRODUCT_IMG_RE.search(alt):
            continue
        raw_src = img.get("src") or img.get("data-src")
        if not raw_src and img.get("srcset"):
            raw_src = str(img.get("srcset")).split(",")[0].strip().split(" ")[0]
        resolved = _resolve(str(raw_src) if raw_src else None)
        if resolved and not _NON_PRODUCT_IMG_RE.search(resolved):
            return resolved
    return None


def _free_web_product_lookup(
    brand: str,
    title: str,
    limit: int = 5,
    *,
    category: Optional[str] = None,
    sources_cfg: Optional[SourcesConfig] = None,
    timeout: float = 5.0,
    max_results: Optional[int] = None,
    use_cache: bool = True,
    cache_path: Optional[Path] = None,
    http_client: Optional[httpx.Client] = None,
) -> Optional[dict[str, Any]]:
    """Zero-cost product lookup collecting top candidate product pages + images via DuckDuckGo HTML."""
    del use_cache, cache_path
    clean_brand = (brand or "").strip()
    clean_title = (title or "").strip()
    if not clean_brand and not clean_title:
        return None
    effective_limit = max(1, int(max_results if max_results is not None else limit))

    cfg = sources_cfg or load_sources()
    cat_hint = (
        normalize_inspector_category(category).replace("_", " ")
        if isinstance(category, str) and category.strip()
        else ""
    )
    query_parts = [clean_brand, clean_title]
    if cat_hint and cat_hint not in clean_title.lower():
        query_parts.append(cat_hint)
    is_footwear_query = cat_hint == "footwear" or bool(
        re.search(
            r"\b(?:shoes?|trainers?|sneakers?|boots?|futsal|cleats?|loafers?)\b",
            clean_title,
            re.I,
        )
    )
    query_parts.append("mens" if is_footwear_query else "mens fabric composition")
    query = " ".join(p for p in query_parts if p).strip()

    own_client: Optional[httpx.Client] = None
    active_http = http_client
    if active_http is None:
        own_client = _make_enrichment_http_client(timeout=timeout)
        active_http = own_client

    try:
        try:
            ddg_resp = active_http.get(DUCKDUCKGO_HTML_URL, params={"q": query})
        except httpx.HTTPError as exc:
            log.debug("DuckDuckGo HTML search failed: %s", exc)
            return None

        if ddg_resp.status_code != 200 or not ddg_resp.text:
            return None
        ddg_low = ddg_resp.text.lower()
        if any(tok in ddg_low for tok in ("anomaly.js", "g-recaptcha", "cf-turnstile")):
            log.debug("DuckDuckGo returned challenge page; skipping web lookup cleanly")
            return None

        soup = BeautifulSoup(ddg_resp.text, "html.parser")
        raw_hits: list[tuple[str, str, str]] = []
        seen_urls: set[str] = set()

        for res_div in soup.select(".result"):
            cls_str = " ".join(res_div.get("class") or []).lower()
            if "result--ad" in cls_str or "ad" in cls_str.split():
                continue
            link = res_div.select_one("a.result__a") or res_div.find("a", href=True)
            if link is None:
                continue
            url = _decode_ddg_href(link.get("href"))
            if not url or url in seen_urls:
                continue
            res_title = re.sub(r"\s+", " ", link.get_text(" ", strip=True))
            snip_el = res_div.select_one(".result__snippet")
            snippet = re.sub(r"\s+", " ", snip_el.get_text(" ", strip=True)) if snip_el else ""
            seen_urls.add(url)
            raw_hits.append((url, res_title, snippet))

        if not raw_hits:
            for link in soup.find_all("a", href=True):
                href = str(link.get("href") or "")
                if "uddg=" not in href:
                    continue
                url = _decode_ddg_href(href)
                if not url or url in seen_urls:
                    continue
                seen_urls.add(url)
                raw_hits.append((url, re.sub(r"\s+", " ", link.get_text(" ", strip=True)), ""))

        brand_tokens = [
            tok for tok in re.split(r"[^a-z0-9]+", normalize_brand_key(clean_brand) or clean_brand.lower())
            if len(tok) >= 3
        ]
        brand_compact = re.sub(r"[^a-z0-9]+", "", clean_brand.lower())
        whitelisted_domains = {s.domain.lower() for s in cfg.whitelisted_sources}

        filtered_hits: list[tuple[int, int, str, str, str]] = []
        for idx, (url, r_title, snippet) in enumerate(raw_hits):
            dom = domain_of(url).lower()
            if not dom:
                continue
            if any(dom == sd or dom.endswith("." + sd) for sd in _SKIP_WEB_LOOKUP_DOMAINS):
                continue
            if is_blocked_domain(url, cfg.blocked_domains):
                continue
            rank = 0
            dom_compact = re.sub(r"[^a-z0-9]+", "", dom)
            if brand_compact and brand_compact in dom_compact:
                rank += 10
            elif brand_tokens and any(tok in dom_compact for tok in brand_tokens):
                rank += 6
            if any(dom == wd or dom.endswith("." + wd) for wd in whitelisted_domains):
                rank += 4
            if "/p/" in url or "/products/" in url:
                rank += 2
            filtered_hits.append((-rank, idx, url, r_title, snippet))

        if not filtered_hits:
            return None

        filtered_hits.sort(key=lambda item: (item[0], item[1]))
        top_hits = filtered_hits[:effective_limit]
        snippets_list = [
            (h_title + (" — " + h_snip if h_snip else ""))[:350]
            for _, _, _, h_title, h_snip in top_hits
            if h_title or h_snip
        ]

        def _fetch_one_candidate(
            cand_rank: int,
            cand_url: str,
            hit_title: str,
            hit_snippet: str,
            client_override: Optional[httpx.Client],
        ) -> Optional[dict[str, Any]]:
            source = _make_lookup_source(cand_url, cfg)
            cand_prod: Optional[ScrapedProduct] = None
            cand_detail_fab: Optional[str] = None
            cand_excerpt: str = ""
            cand_image: Optional[str] = None

            local_client: Optional[httpx.Client] = None
            client_to_use = client_override
            if client_to_use is None:
                local_client = _make_enrichment_http_client(timeout=timeout)
                client_to_use = local_client

            try:
                parsed_cand = urlparse(cand_url)
                m_shopify = re.search(r"(/products/[^/?#]+)", parsed_cand.path)
                if client_override is None and m_shopify:
                    json_url = (
                        f"{parsed_cand.scheme or 'https'}://{parsed_cand.netloc}"
                        f"{m_shopify.group(1)}.json"
                    )
                    try:
                        r_json = client_to_use.get(
                            json_url,
                            headers={"Accept": "application/json"},
                        )
                        if r_json.status_code == 200:
                            payload_json = r_json.json()
                            if isinstance(payload_json, dict) and isinstance(
                                payload_json.get("product"), dict
                            ):
                                items = parse_shopify_products(
                                    {"products": [payload_json["product"]]}, source
                                )
                                if items:
                                    cand_prod = items[0]
                    except (httpx.HTTPError, ValueError):
                        pass

                if cand_prod is None or not cand_prod.image_url or not cand_prod.fabric:
                    try:
                        page_resp = client_to_use.get(cand_url)
                    except httpx.HTTPError:
                        page_resp = None
                    if page_resp is not None and page_resp.status_code < 400 and page_resp.text:
                        try:
                            _check_block(page_resp.status_code, page_resp.text, None)
                            html_prod = _extract_single_product_from_html(
                                page_resp.text, source, cand_url
                            )
                            if html_prod is not None:
                                if cand_prod is None:
                                    cand_prod = html_prod
                                else:
                                    if not cand_prod.image_url and html_prod.image_url:
                                        cand_prod.image_url = html_prod.image_url
                                    if not cand_prod.fabric and html_prod.fabric:
                                        cand_prod.fabric = html_prod.fabric
                                    if not cand_prod.description and html_prod.description:
                                        cand_prod.description = html_prod.description
                            cand_detail_fab = extract_detail_fabric(page_resp.text)
                            cand_excerpt = _extract_fabric_excerpt(page_resp.text)
                            cand_image = _normalize_http_url(
                                (cand_prod.image_url if cand_prod else None)
                                or _extract_primary_image_url(page_resp.text, cand_url)
                            )
                        except SourceBlocked:
                            if cand_prod is None:
                                return None

                if cand_image is None and cand_prod is not None:
                    cand_image = _normalize_http_url(cand_prod.image_url)

                if (
                    cand_prod is None
                    and not cand_detail_fab
                    and not cand_excerpt
                    and not cand_image
                ):
                    return None

                cand_fabric = (
                    (cand_prod.fabric if cand_prod else None)
                    or cand_detail_fab
                    or extract_fabric(hit_snippet)
                )
                cand_desc = (
                    (cand_prod.description if cand_prod and cand_prod.description else None)
                    or (hit_snippet if hit_snippet else None)
                )
                return {
                    "url": _normalize_http_url(
                        (cand_prod.url if cand_prod else None) or cand_url
                    ),
                    "title": (
                        cand_prod.title if cand_prod and cand_prod.title else hit_title
                    )
                    or "",
                    "brand": cand_prod.brand if cand_prod and cand_prod.brand else None,
                    "image_url": cand_image,
                    "fabric": cand_fabric,
                    "description": cand_desc,
                    "price": cand_prod.current_price if cand_prod else None,
                    "category": cand_prod.category if cand_prod else None,
                    "snippet": hit_snippet[:350],
                    "page_excerpt": cand_excerpt,
                    "search_rank": cand_rank,
                }
            finally:
                if local_client is not None:
                    local_client.close()

        collected_candidates: list[dict[str, Any]] = []
        if http_client is not None or len(top_hits) <= 1:
            for cand_idx, (_, _, cand_url, h_title, h_snip) in enumerate(top_hits):
                res_cand = _fetch_one_candidate(cand_idx, cand_url, h_title, h_snip, http_client)
                if res_cand is not None:
                    collected_candidates.append(res_cand)
        else:
            ordered_results: list[Optional[dict[str, Any]]] = [None] * len(top_hits)
            with ThreadPoolExecutor(max_workers=min(5, len(top_hits))) as pool:
                future_map = {
                    pool.submit(
                        _fetch_one_candidate, cand_idx, cand_url, h_title, h_snip, None
                    ): cand_idx
                    for cand_idx, (_, _, cand_url, h_title, h_snip) in enumerate(top_hits)
                }
                for fut, cand_idx in future_map.items():
                    try:
                        ordered_results[cand_idx] = fut.result()
                    except Exception:
                        ordered_results[cand_idx] = None
            collected_candidates = [c for c in ordered_results if c is not None]

        if not collected_candidates:
            for cand_idx, (_, _, cand_url, h_title, h_snip) in enumerate(top_hits):
                if h_title or h_snip:
                    collected_candidates.append(
                        {
                            "url": _normalize_http_url(cand_url),
                            "title": h_title,
                            "brand": None,
                            "image_url": None,
                            "fabric": extract_fabric(h_snip),
                            "description": h_snip or None,
                            "price": None,
                            "category": None,
                            "snippet": h_snip[:350],
                            "page_excerpt": "",
                            "search_rank": cand_idx,
                        }
                    )

        if not collected_candidates:
            return None

        primary = next(
            (c for c in collected_candidates if c.get("fabric") or c.get("description")),
            collected_candidates[0],
        )
        snippet_fabric = extract_fabric(" ".join(snippets_list))
        resolved_fabric = primary.get("fabric") or snippet_fabric
        out_data: dict[str, Any] = {
            "query": query,
            "matched_url": _normalize_http_url(primary.get("url")),
            "scraped_title": primary.get("title") or None,
            "scraped_brand": primary.get("brand") or None,
            "fabric": resolved_fabric,
            "description": primary.get("description") or None,
            "price": primary.get("price"),
            "image_url": _normalize_http_url(primary.get("image_url")),
            "category": primary.get("category") or None,
            "snippets": snippets_list[:3],
            "page_excerpt": primary.get("page_excerpt") or "",
            "candidates": collected_candidates,
        }
        has_signal = bool(
            out_data["matched_url"]
            and (
                out_data["fabric"]
                or out_data["description"]
                or out_data["page_excerpt"]
                or out_data["snippets"]
                or out_data["image_url"]
            )
        )
        if not has_signal:
            return None
        return out_data
    finally:
        if own_client is not None:
            own_client.close()


def _download_candidate_thumbnail(
    image_url: str,
    *,
    http_client: Optional[httpx.Client] = None,
    timeout: float = ENRICH_CANDIDATE_IMAGE_TIMEOUT_SECONDS,
) -> Optional[Image.Image]:
    """Download and decode a candidate product thumbnail with a strict per-image timeout."""
    norm_url = _normalize_http_url(image_url)
    if not norm_url:
        return None
    own_client: Optional[httpx.Client] = None
    active_client = http_client
    if active_client is None:
        own_client = _make_enrichment_http_client(
            timeout=timeout,
            accept="image/*,*/*;q=0.8",
        )
        active_client = own_client
    try:
        resp = active_client.get(norm_url, timeout=timeout)
        if resp.status_code != 200 or not resp.content:
            return None
        if len(resp.content) > 10 * 1024 * 1024:
            return None
        with Image.open(BytesIO(resp.content)) as im:
            return im.convert("RGB")
    except (httpx.HTTPError, OSError, UnidentifiedImageError, ValueError) as exc:
        log.debug("Candidate thumbnail fetch failed for %s: %s", norm_url, exc)
        return None
    finally:
        if own_client is not None:
            own_client.close()


def _rank_web_candidates_by_image(
    image_bytes: bytes,
    candidates: Sequence[dict[str, Any]],
    *,
    vision_engine: Optional[FashionSigLIPEngine] = None,
    http_client: Optional[httpx.Client] = None,
    image_timeout: float = ENRICH_CANDIDATE_IMAGE_TIMEOUT_SECONDS,
) -> list[dict[str, Any]]:
    """Rank scraped web candidates by Marqo-FashionSigLIP cosine similarity against user photo."""
    if not image_bytes or not candidates:
        return [dict(c) for c in candidates]

    ranked_list = [dict(c) for c in candidates]
    with_images: list[tuple[int, str]] = []
    for idx, cand in enumerate(ranked_list):
        img_u = _normalize_http_url(cand.get("image_url"))
        if img_u:
            cand["image_url"] = img_u
            with_images.append((idx, img_u))

    if not with_images:
        return ranked_list

    query_pil: Optional[Image.Image] = None
    decoded_thumbs: list[tuple[int, Image.Image]] = []
    try:
        query_pil = _decode_rgb_image(image_bytes)
        if http_client is not None or len(with_images) <= 1:
            for idx, img_u in with_images:
                thumb = _download_candidate_thumbnail(
                    img_u,
                    http_client=http_client,
                    timeout=image_timeout,
                )
                if thumb is not None:
                    decoded_thumbs.append((idx, thumb))
        else:
            raw_thumbs: list[tuple[int, Optional[Image.Image]]] = []
            with ThreadPoolExecutor(max_workers=min(5, len(with_images))) as pool:
                fut_map = {
                    pool.submit(
                        _download_candidate_thumbnail,
                        img_u,
                        http_client=None,
                        timeout=image_timeout,
                    ): idx
                    for idx, img_u in with_images
                }
                for fut, idx in fut_map.items():
                    try:
                        raw_thumbs.append((idx, fut.result()))
                    except Exception:
                        raw_thumbs.append((idx, None))
            raw_thumbs.sort(key=lambda item: item[0])
            decoded_thumbs = [(idx, im) for idx, im in raw_thumbs if im is not None]

        if not decoded_thumbs:
            return ranked_list

        vis = vision_engine or get_vision_engine()
        batch = [query_pil, *(im for _, im in decoded_thumbs)]
        vecs = vis.encode_pil_images(batch)
        query_vec = vecs[0]
        for pos, (cand_idx, _) in enumerate(decoded_thumbs, start=1):
            sim = float(cosine_similarity(query_vec, vecs[pos]))
            ranked_list[cand_idx]["visual_similarity"] = round(sim, 4)

        indexed = list(enumerate(ranked_list))
        indexed.sort(
            key=lambda pair: (
                0 if pair[1].get("visual_similarity") is not None else 1,
                -(
                    float(pair[1]["visual_similarity"])
                    if pair[1].get("visual_similarity") is not None
                    else -2.0
                ),
                pair[0],
            )
        )
        return [item for _, item in indexed]
    except Exception as exc:
        log.debug("Visual candidate ranking unavailable; keeping text order: %s", exc)
        return ranked_list
    finally:
        if query_pil is not None:
            query_pil.close()
        for _, im in decoded_thumbs:
            im.close()


# ---------------------------------------------------------------------------
# Lazy-Loaded Apple Silicon Local VLM (mlx-vlm / Qwen2.5-VL-3B-Instruct-4bit)
# ---------------------------------------------------------------------------
_LOCAL_VLM_LOCK = threading.Lock()
_LOCAL_VLM_CACHE: dict[str, tuple[Any, Any, Any]] = {}
_LOCAL_VLM_BG_THREADS: set[str] = set()


def _resolve_local_vlm_model(model_id: Optional[str] = None) -> str:
    if isinstance(model_id, str) and model_id.strip():
        return model_id.strip()
    env_val = os.environ.get("LOCAL_VLM_MODEL", "").strip()
    return env_val or DEFAULT_LOCAL_VLM_MODEL


def _is_apple_silicon() -> bool:
    return sys.platform == "darwin" and platform.machine().lower() in ("arm64", "aarch64")


def _is_mlx_vlm_installed() -> bool:
    if "mlx_vlm" in sys.modules:
        return sys.modules["mlx_vlm"] is not None
    try:
        return importlib.util.find_spec("mlx_vlm") is not None
    except (ImportError, ValueError, AttributeError):
        return False


def _is_local_vlm_cached(model_id: Optional[str] = None) -> bool:
    target = _resolve_local_vlm_model(model_id)
    if target in _LOCAL_VLM_CACHE:
        return True
    try:
        local_dir = Path(target)
        if local_dir.is_dir() and (local_dir / "config.json").is_file():
            return True
    except OSError:
        pass
    try:
        from huggingface_hub import try_to_load_from_cache

        hit = try_to_load_from_cache(target, "config.json")
        return isinstance(hit, str) and bool(hit)
    except Exception:
        return False


def reset_local_vlm_cache() -> None:
    """Clear in-memory loaded MLX VLM model handles (primarily for isolated tests)."""
    with _LOCAL_VLM_LOCK:
        _LOCAL_VLM_CACHE.clear()
        _LOCAL_VLM_BG_THREADS.clear()


def _load_local_mlx_vlm(
    model_id: Optional[str] = None,
    *,
    allow_download: bool = False,
) -> Optional[tuple[Any, Any, Any]]:
    """Lazy-load Apple Silicon MLX VLM without blocking on downloads unless permitted."""
    target = _resolve_local_vlm_model(model_id)
    with _LOCAL_VLM_LOCK:
        cached = _LOCAL_VLM_CACHE.get(target)
        if cached is not None:
            return cached

    if not _is_mlx_vlm_installed():
        return None
    if not allow_download and not _is_local_vlm_cached(target):
        return None

    try:
        import mlx_vlm
        from mlx_vlm.utils import load_config
    except ImportError:
        return None

    with _LOCAL_VLM_LOCK:
        cached = _LOCAL_VLM_CACHE.get(target)
        if cached is not None:
            return cached
        try:
            model, processor = mlx_vlm.load(target)
            try:
                config = load_config(target)
            except Exception:
                config = getattr(model, "config", {})
            bundle = (model, processor, config)
            _LOCAL_VLM_CACHE[target] = bundle
            return bundle
        except Exception as exc:
            log.warning("Local MLX VLM load failed for %s: %s", target, exc)
            return None


def _trigger_local_vlm_background_download(model_id: Optional[str] = None) -> bool:
    """Kick off background download/load of the Apple Silicon MLX VLM without blocking HTTP."""
    target = _resolve_local_vlm_model(model_id)
    if not _is_apple_silicon() or not _is_mlx_vlm_installed():
        return False
    if _is_local_vlm_cached(target):
        return False
    with _LOCAL_VLM_LOCK:
        if target in _LOCAL_VLM_BG_THREADS or target in _LOCAL_VLM_CACHE:
            return False
        _LOCAL_VLM_BG_THREADS.add(target)

    def _worker() -> None:
        try:
            log.info("Starting background warm-up of local Apple Silicon VLM: %s", target)
            _load_local_mlx_vlm(target, allow_download=True)
        finally:
            with _LOCAL_VLM_LOCK:
                _LOCAL_VLM_BG_THREADS.discard(target)

    thread = threading.Thread(target=_worker, name=f"warmup-{target}", daemon=True)
    thread.start()
    return True


def warmup_local_vlm(model_id: Optional[str] = None) -> tuple[Any, Any, Any]:
    """Synchronously download and warm up the local Apple Silicon MLX VLM."""
    target = _resolve_local_vlm_model(model_id)
    if not _is_mlx_vlm_installed():
        raise RuntimeError(
            "mlx-vlm is not installed in this environment (Apple Silicon macOS arm64 required)."
        )
    prev_hf_offline = os.environ.get("HF_HUB_OFFLINE")
    hf_const_mod = sys.modules.get("huggingface_hub.constants")
    has_hf_const = hf_const_mod is not None and hasattr(hf_const_mod, "HF_HUB_OFFLINE")
    prev_hf_const = getattr(hf_const_mod, "HF_HUB_OFFLINE", None) if has_hf_const else None
    os.environ["HF_HUB_OFFLINE"] = "0"
    if has_hf_const:
        hf_const_mod.HF_HUB_OFFLINE = False  # type: ignore[attr-defined]
    try:
        loaded = _load_local_mlx_vlm(target, allow_download=True)
    finally:
        if prev_hf_offline is None:
            os.environ.pop("HF_HUB_OFFLINE", None)
        else:
            os.environ["HF_HUB_OFFLINE"] = prev_hf_offline
        hf_const_after = sys.modules.get("huggingface_hub.constants")
        if hf_const_after is not None and hasattr(hf_const_after, "HF_HUB_OFFLINE"):
            if has_hf_const:
                hf_const_after.HF_HUB_OFFLINE = prev_hf_const  # type: ignore[attr-defined]
            elif prev_hf_offline is not None:
                hf_const_after.HF_HUB_OFFLINE = (  # type: ignore[attr-defined]
                    prev_hf_offline.strip().lower() in ("1", "true", "yes", "on")
                )
            else:
                hf_const_after.HF_HUB_OFFLINE = False  # type: ignore[attr-defined]
    if loaded is None:
        raise RuntimeError(f"Failed to download or load local MLX VLM '{target}'.")
    return loaded


def _run_mlx_vlm_generation(
    loaded: tuple[Any, Any, Any],
    prompt: str,
    *,
    image_path: Optional[str] = None,
    max_tokens: int = 512,
) -> dict[str, Any]:
    import mlx_vlm
    try:
        from mlx_vlm.prompt_utils import apply_chat_template
    except ImportError:
        prompt_utils = getattr(mlx_vlm, "prompt_utils", None)
        if prompt_utils is None:
            raise
        apply_chat_template = prompt_utils.apply_chat_template

    model, processor, config = loaded
    num_images = 1 if image_path else 0
    formatted_prompt = apply_chat_template(
        processor,
        config,
        prompt,
        num_images=num_images,
    )
    if not isinstance(formatted_prompt, str):
        formatted_prompt = str(formatted_prompt)

    image_arg = [image_path] if image_path else None
    try:
        output = mlx_vlm.generate(
            model,
            processor,
            formatted_prompt,
            image=image_arg,
            max_tokens=max_tokens,
            temperature=0.1,
            verbose=False,
        )
    except TypeError:
        output = mlx_vlm.generate(
            model,
            processor,
            formatted_prompt,
            image=image_arg,
            max_tokens=max_tokens,
            verbose=False,
        )
    raw_text = getattr(output, "text", None)
    if raw_text is None:
        raw_text = str(output)
    return _extract_response_payload(SimpleNamespace(text=raw_text))


def _inspect_with_local_mlx_vlm(
    image_bytes: bytes,
    filename: str = "",
    *,
    model_id: Optional[str] = None,
    allow_download: bool = False,
    trigger_bg_download: bool = False,
    max_tokens: int = 512,
) -> Optional[GarmentInspectionResult]:
    """Tier-3 local Apple Silicon MLX VLM (Qwen2.5-VL-3B-Instruct-4bit) garment extractor."""
    if not image_bytes:
        return None
    target = _resolve_local_vlm_model(model_id)
    loaded = _load_local_mlx_vlm(target, allow_download=allow_download)
    if loaded is None:
        if trigger_bg_download and LOCAL_VLM_AUTO_DOWNLOAD:
            _trigger_local_vlm_background_download(target)
        return None

    safe_hint = (
        "uploaded_garment"
        if is_screenshot_filename(filename)
        else (Path(filename).name if filename else "garment_photo")
    )
    prompt = (
        f"{_IMAGE_PROMPT}\n"
        f"Filename hint (may be generic): {safe_hint}\n"
        "Output ONLY a single valid JSON object matching those exact keys."
    )
    jpeg_bytes = _prepare_image_for_gemini(image_bytes)
    tmp_path: Optional[str] = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
            tmp.write(jpeg_bytes)
            tmp_path = tmp.name
        payload = _run_mlx_vlm_generation(
            loaded,
            prompt,
            image_path=tmp_path,
            max_tokens=max_tokens,
        )
        res = _build_result_from_payload(
            payload,
            source="local_vlm",
            model_used=target,
            grounded=False,
            cached=False,
        )
        if not res.reasoning_notes:
            res = res.model_copy(
                update={"reasoning_notes": f"Analyzed locally on Apple Silicon via {target}."}
            )
        return res
    except Exception as exc:
        log.warning("Local MLX VLM image inspection failed; falling back to FashionSigLIP: %s", exc)
        return None
    finally:
        if tmp_path:
            try:
                Path(tmp_path).unlink(missing_ok=True)
            except OSError:
                pass


def _summarize_text_with_local_mlx_vlm(
    prompt: str,
    *,
    image_bytes: Optional[bytes] = None,
    model_id: Optional[str] = None,
    max_tokens: int = 400,
) -> Optional[dict[str, Any]]:
    """Use already-cached local Apple Silicon MLX VLM to summarize web-scraped product text."""
    target = _resolve_local_vlm_model(model_id)
    loaded = _load_local_mlx_vlm(target, allow_download=False)
    if loaded is None:
        return None
    tmp_path: Optional[str] = None
    try:
        if image_bytes:
            jpeg_bytes = _prepare_image_for_gemini(image_bytes)
            with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
                tmp.write(jpeg_bytes)
                tmp_path = tmp.name
        return _run_mlx_vlm_generation(
            loaded,
            prompt,
            image_path=tmp_path,
            max_tokens=max_tokens,
        )
    except Exception as exc:
        log.warning("Local MLX VLM text summarization failed: %s", exc)
        return None
    finally:
        if tmp_path:
            try:
                Path(tmp_path).unlink(missing_ok=True)
            except OSError:
                pass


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
    pil_img: Image.Image | bytes,
    filename: str = "",
    *,
    use_vision_hints: bool = True,
    vision_engine: Optional[FashionSigLIPEngine] = None,
    fallback_reason: Optional[str] = None,
) -> GarmentInspectionResult:
    owned_pil: Optional[Image.Image] = None
    if isinstance(pil_img, (bytes, bytearray)):
        owned_pil = _decode_rgb_image(bytes(pil_img))
        img = owned_pil
    else:
        img = pil_img

    try:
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
                    img, vision_engine=vision_engine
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

        colour_hint = _dominant_colour_hint(img)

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
    finally:
        if owned_pil is not None:
            owned_pil.close()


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
    """Resolve brand-specific measurements (cm & inches) via cache, built-in charts, or pure Gemini JSON."""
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
    if is_gemini_in_cooldown():
        return None

    key = _resolve_api_key(api_key)
    if client is None and not key:
        return None

    brand_disp = canonical_brand_display(raw_brand)
    prompt = (
        "You are a menswear & apparel sizing specialist.\n"
        "Provide the official menswear size guide measurements for:\n"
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
        payload, _used_model = _call_gemini_structured(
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
                source="gemini",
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
        if _is_rate_limit_error(exc):
            record_gemini_cooldown()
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


def _finalize_enrichment_payload(
    payload: dict[str, Any],
    *,
    clean_brand: str,
    clean_title: str,
    clean_cat: str,
    clean_size: str,
    web_lookup: Optional[dict[str, Any]],
    source: Literal["gemini", "local_vlm"],
    model_used: Optional[str],
    use_cache: bool,
    cache_path: Optional[Path],
    visual_match_score: Optional[float] = None,
) -> GarmentInspectionResult:
    candidates = (
        web_lookup.get("candidates")
        if web_lookup and isinstance(web_lookup.get("candidates"), list)
        else []
    )
    payload_url = _normalize_http_url(payload.get("matched_url"))
    matched_cand: Optional[dict[str, Any]] = None
    if payload_url and candidates:
        payload_canon = canonical_url(payload_url)
        matched_cand = next(
            (
                c
                for c in candidates
                if c.get("url")
                and (c.get("url") == payload_url or canonical_url(str(c["url"])) == payload_canon)
            ),
            None,
        )

    web_url = _normalize_http_url(
        (matched_cand.get("url") if matched_cand else None)
        or (web_lookup.get("matched_url") if web_lookup else None)
    )
    web_title = str(
        (matched_cand.get("title") if matched_cand else None)
        or (web_lookup.get("scraped_title") if web_lookup else "")
        or ""
    ).strip()
    web_fabric = str(
        (matched_cand.get("fabric") if matched_cand else None)
        or (web_lookup.get("fabric") if web_lookup else "")
        or ""
    ).strip()
    web_desc = str(
        (matched_cand.get("description") if matched_cand else None)
        or (web_lookup.get("description") if web_lookup else "")
        or ""
    ).strip()
    web_price = (
        matched_cand.get("price")
        if matched_cand and matched_cand.get("price") is not None
        else (web_lookup.get("price") if web_lookup else None)
    )
    web_image_url = _normalize_http_url(
        (matched_cand.get("image_url") if matched_cand else None)
        or (web_lookup.get("image_url") if web_lookup else None)
    )
    resolved_visual_score: Optional[float] = (
        float(matched_cand["visual_similarity"])
        if matched_cand and matched_cand.get("visual_similarity") is not None
        else visual_match_score
    )
    has_web_hit = bool(
        web_lookup
        and (
            web_url
            or web_fabric
            or web_lookup.get("snippets")
            or web_lookup.get("page_excerpt")
            or web_image_url
        )
    )

    payload_brand = str(payload.get("brand") or "").strip()
    out_brand = clean_brand or payload_brand
    sub_range_raw = payload.get("sub_range")
    sub_range = sub_range_raw.strip() or None if isinstance(sub_range_raw, str) else None
    if (
        clean_brand
        and payload_brand
        and payload_brand.lower() not in clean_brand.lower()
        and clean_brand.lower() not in payload_brand.lower()
    ):
        sub_range = None

    payload_title = str(payload.get("title") or "").strip()
    if resolved_visual_score is not None:
        out_title = payload_title or web_title or clean_title or "Inspected Garment"
    else:
        out_title = clean_title or payload_title or web_title or "Inspected Garment"

    if not sub_range:
        det_b, det_sub, _ = _detect_brand_and_subrange(f"{out_brand} {out_title}")
        if det_sub and (
            not det_b
            or not out_brand
            or det_b.lower() == out_brand.lower()
            or det_b.lower() in out_brand.lower()
        ):
            sub_range = det_sub

    raw_cat = str(payload.get("category") or clean_cat or "").strip()
    out_cat = normalize_inspector_category(raw_cat)
    matched_url = web_url or payload_url

    fab_comp = str(payload.get("fabric_composition") or "").strip() or web_fabric
    fab_summary = str(payload.get("fabric_summary") or "").strip()
    desc = str(payload.get("description") or "").strip() or web_desc[:220]
    notes = str(payload.get("reasoning_notes") or "").strip()
    fabric_context = " ".join(p for p in (fab_summary, fab_comp, desc) if p)
    out_cat = _reconcile_category_with_fabric(out_cat, fabric_context, notes, out_title)
    if resolved_visual_score is not None and "fashionsiglip" not in notes.lower():
        vis_note = f"Visually matched via Marqo-FashionSigLIP ({resolved_visual_score:.2f} cosine similarity)."
        notes = f"{vis_note} {notes}".strip()
    if has_web_hit:
        web_note = (
            f"Verified via free web product lookup ({matched_url})."
            if matched_url
            else "Verified via free web product lookup."
        )
        if "web product lookup" not in notes.lower():
            notes = f"{web_note} {notes}".strip()
    elif not notes:
        engine_label = "local M3 VLM" if source == "local_vlm" else "free-tier Gemini Flash"
        notes = f"Enriched via {engine_label}."

    default_brand_conf = 88 if clean_brand else 75
    brand_conf = _clamp_conf(payload.get("brand_confidence"), default_brand_conf)
    if clean_brand:
        brand_conf = max(brand_conf, 85 if has_web_hit else 80)

    res = GarmentInspectionResult(
        title=out_title,
        brand=out_brand,
        sub_range=sub_range,
        category=out_cat,
        estimated_size=clean_size,
        fabric_composition=fab_comp,
        description=desc,
        fabric_summary=fab_summary,
        title_confidence=_clamp_conf(payload.get("title_confidence"), 88 if has_web_hit else 80),
        brand_confidence=brand_conf,
        category_confidence=_clamp_conf(payload.get("category_confidence"), 86 if has_web_hit else 78),
        size_confidence=0,
        fabric_confidence=_clamp_conf(payload.get("fabric_confidence"), 86 if has_web_hit else 72),
        reasoning_notes=notes,
        price=float(web_price) if isinstance(web_price, (int, float)) else None,
        image_url=web_image_url,
        matched_url=matched_url,
        visual_match_score=resolved_visual_score,
        grounded=has_web_hit,
        cached=False,
        source=source,
        model_used=(
            _normalize_model_name(model_used) or _resolve_primary_model()
            if source == "gemini"
            else (model_used or _resolve_local_vlm_model())
        ),
    )
    res = _attach_size_guide_if_present(
        res,
        size_override=clean_size or None,
        use_cache=use_cache,
        cache_path=cache_path,
    )
    return res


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
    bypass_cache: bool = False,
    cache_path: Optional[Path] = None,
    allow_web_lookup: bool = True,
    http_client: Optional[httpx.Client] = None,
    use_local_vlm: bool = True,
    vision_engine: Optional[FashionSigLIPEngine] = None,
    image_timeout: float = ENRICH_CANDIDATE_IMAGE_TIMEOUT_SECONDS,
) -> GarmentInspectionResult:
    """Enrich product details fresh via free web lookup + visual candidate ranking + Gemini or Local VLM."""
    del bypass_cache
    clean_brand = (brand or "").strip()
    clean_title = (title or "").strip()
    clean_cat = category.strip() if isinstance(category, str) and category.strip() else ""
    clean_size = (size_label or "").strip()
    if not clean_brand and not clean_title:
        raise ValueError("Please enter a brand or garment title to enrich.")

    web_lookup: Optional[dict[str, Any]] = None
    if allow_web_lookup:
        try:
            web_lookup = _free_web_product_lookup(
                clean_brand,
                clean_title,
                limit=5,
                category=clean_cat or None,
                http_client=http_client,
            )
        except Exception as exc:
            log.debug("Free web product lookup failed cleanly: %s", exc)
            web_lookup = None

    effective_web_lookup: Optional[dict[str, Any]] = dict(web_lookup) if web_lookup else None
    visual_match_score: Optional[float] = None
    if effective_web_lookup is not None and image_bytes:
        raw_candidates = effective_web_lookup.get("candidates")
        if not isinstance(raw_candidates, list) or not raw_candidates:
            raw_candidates = [
                {
                    "url": effective_web_lookup.get("matched_url"),
                    "title": effective_web_lookup.get("scraped_title") or clean_title,
                    "brand": effective_web_lookup.get("scraped_brand") or clean_brand,
                    "image_url": effective_web_lookup.get("image_url"),
                    "fabric": effective_web_lookup.get("fabric"),
                    "description": effective_web_lookup.get("description"),
                    "price": effective_web_lookup.get("price"),
                    "category": effective_web_lookup.get("category"),
                    "page_excerpt": effective_web_lookup.get("page_excerpt") or "",
                    "search_rank": 0,
                }
            ]
        ranked_candidates = _rank_web_candidates_by_image(
            image_bytes,
            raw_candidates,
            vision_engine=vision_engine,
            http_client=http_client,
            image_timeout=image_timeout,
        )
        effective_web_lookup["candidates"] = ranked_candidates
        if ranked_candidates and ranked_candidates[0].get("visual_similarity") is not None:
            top = ranked_candidates[0]
            visual_match_score = float(top["visual_similarity"])
            effective_web_lookup.update(
                {
                    "matched_url": top.get("url") or effective_web_lookup.get("matched_url"),
                    "scraped_title": top.get("title") or effective_web_lookup.get("scraped_title"),
                    "scraped_brand": top.get("brand") or effective_web_lookup.get("scraped_brand"),
                    "fabric": top.get("fabric") or effective_web_lookup.get("fabric"),
                    "description": top.get("description") or effective_web_lookup.get("description"),
                    "price": (
                        top.get("price")
                        if top.get("price") is not None
                        else effective_web_lookup.get("price")
                    ),
                    "image_url": top.get("image_url") or effective_web_lookup.get("image_url"),
                    "category": top.get("category") or effective_web_lookup.get("category"),
                    "page_excerpt": top.get("page_excerpt")
                    or effective_web_lookup.get("page_excerpt")
                    or "",
                    "visual_similarity": visual_match_score,
                }
            )

    cat_hint = normalize_inspector_category(clean_cat) if clean_cat else "auto"
    if effective_web_lookup:
        web_payload: dict[str, Any] = {
            "matched_url": effective_web_lookup.get("matched_url"),
            "scraped_title": effective_web_lookup.get("scraped_title"),
            "scraped_brand": effective_web_lookup.get("scraped_brand"),
            "fabric": effective_web_lookup.get("fabric"),
            "description": (effective_web_lookup.get("description") or "")[:900],
            "snippets": effective_web_lookup.get("snippets") or [],
            "page_excerpt": (effective_web_lookup.get("page_excerpt") or "")[:1200],
        }
        if visual_match_score is not None:
            web_payload["visual_similarity"] = visual_match_score
            cands = effective_web_lookup.get("candidates")
            if isinstance(cands, list) and cands:
                web_payload["ranked_candidates"] = [
                    {
                        "url": c.get("url"),
                        "title": c.get("title"),
                        "brand": c.get("brand"),
                        "fabric": c.get("fabric"),
                        "description": (c.get("description") or "")[:300],
                        "visual_similarity": c.get("visual_similarity"),
                    }
                    for c in cands[:3]
                ]
        public_web_block = json.dumps(web_payload, ensure_ascii=False)
    else:
        public_web_block = "{}"

    photo_rules = (
        "- Compare the attached garment photo (including non-text brand marks, shoe tongue/heel tabs, "
        "chest crests, zipper pulls, panelling, stitching, colourway, and fabric) against the visually ranked "
        "product candidates below, and choose the specific product model that visually matches the uploaded photo "
        "rather than a generic keyword result.\n"
        if image_bytes
        else ""
    )
    prompt = (
        "You are a menswear & apparel product research specialist.\n"
        "Synthesize accurate retail details ONLY from the product identity, attached garment photo (if provided), "
        "and fetched public web listing metadata below:\n"
        f"- Brand: {clean_brand or '(unspecified)'}\n"
        f"- Item Title: {clean_title or '(unspecified)'}\n"
        f"- Category Hint: {cat_hint}\n"
        f"- Fetched Public Product Listing Data JSON:\n{public_web_block}\n\n"
        "Rules:\n"
        f"{photo_rules}"
        "- Keep the user's supplied brand and product identity intact rather than substituting an unrelated brand.\n"
        "- Leave sub_range empty (\"\") unless a sub-range, sports line, or sub-brand is explicitly printed on a visible label/listing or identified alongside a parent brand by a visual emblem.\n"
        "- Extract the retail fabric/material composition and weave/construction summary from the fetched public listing data (or visual/garment clues if unavailable).\n"
        "- Output ONLY a single valid JSON object (no surrounding prose) with keys:\n"
        f"  title, brand, sub_range (empty \"\" unless printed on a label/listing or clearly identified sub-brand), category ({_CATEGORY_GUIDANCE}), "
        "fabric_composition, fabric_summary, description, matched_url (fetched product URL or null), "
        "title_confidence (0-100), brand_confidence (0-100), category_confidence (0-100), "
        "fabric_confidence (0-100), reasoning_notes."
    )

    key = _resolve_api_key(api_key)
    gemini_err_reason: Optional[str] = None
    if is_gemini_in_cooldown():
        gemini_err_reason = f"Gemini Flash in 5-min 429 cooldown ({int(round(gemini_cooldown_remaining()))}s left)"
    elif client is not None or key:
        from google.genai import types

        contents: list[Any] = []
        if image_bytes:
            gemini_bytes = _prepare_image_for_gemini(image_bytes)
            contents.append(types.Part.from_bytes(data=gemini_bytes, mime_type="image/jpeg"))
        contents.append(prompt)

        try:
            gemini_kwargs: dict[str, Any] = {
                "api_key": key,
                "client": client,
                "preferred_model": preferred_model,
                "response_schema": _GeminiEnrichmentSchema,
            }
            if use_local_vlm and _is_local_vlm_cached():
                gemini_kwargs["skip_transient_retry"] = True
            payload, used_model = _call_gemini_structured(contents, **gemini_kwargs)
            return _finalize_enrichment_payload(
                payload,
                clean_brand=clean_brand,
                clean_title=clean_title,
                clean_cat=clean_cat,
                clean_size=clean_size,
                web_lookup=effective_web_lookup,
                source="gemini",
                model_used=used_model,
                use_cache=use_cache,
                cache_path=cache_path,
                visual_match_score=visual_match_score,
            )
        except Exception as exc:
            if _is_rate_limit_error(exc):
                record_gemini_cooldown()
            err_detail = str(exc).strip() or type(exc).__name__
            log.warning("Gemini enrichment failed; trying local VLM / web heuristics: %s", err_detail)
            gemini_err_reason = f"Gemini API error: {err_detail[:320]}"
    else:
        gemini_err_reason = NO_API_KEY_MESSAGE

    # Tier 3: Summarize fetched web listing via already-cached local Apple Silicon MLX VLM
    if use_local_vlm:
        vlm_payload = _summarize_text_with_local_mlx_vlm(prompt, image_bytes=image_bytes)
        if vlm_payload is not None:
            return _finalize_enrichment_payload(
                vlm_payload,
                clean_brand=clean_brand,
                clean_title=clean_title,
                clean_cat=clean_cat,
                clean_size=clean_size,
                web_lookup=effective_web_lookup,
                source="local_vlm",
                model_used=_resolve_local_vlm_model(),
                use_cache=use_cache,
                cache_path=cache_path,
                visual_match_score=visual_match_score,
            )

    # Tier 4: Free web-scraped metadata + deterministic heuristics
    web_cat = (
        effective_web_lookup.get("category")
        if effective_web_lookup
        and effective_web_lookup.get("category") not in (None, "", "other")
        else None
    )
    resolved_fb_cat = clean_cat or web_cat
    if (
        not resolved_fb_cat
        and effective_web_lookup
        and effective_web_lookup.get("scraped_title")
    ):
        cls_web_title = classify_category(str(effective_web_lookup.get("scraped_title")))
        if cls_web_title != "other":
            resolved_fb_cat = cls_web_title

    fb_res = fallback_enrich_garment_fast(
        clean_brand,
        clean_title,
        category=resolved_fb_cat,
        fallback_reason=gemini_err_reason,
    )
    if effective_web_lookup:
        w_url = _normalize_http_url(effective_web_lookup.get("matched_url"))
        w_title = str(effective_web_lookup.get("scraped_title") or "").strip()
        w_brand = str(effective_web_lookup.get("scraped_brand") or "").strip()
        w_fab = str(effective_web_lookup.get("fabric") or "").strip() or extract_fabric(
            str(effective_web_lookup.get("page_excerpt") or ""),
            " ".join(effective_web_lookup.get("snippets") or []),
        )
        w_desc = str(effective_web_lookup.get("description") or "").strip()
        w_price = effective_web_lookup.get("price")
        w_img = _normalize_http_url(effective_web_lookup.get("image_url"))
        has_hit = bool(
            w_url
            and (
                w_fab
                or w_desc
                or effective_web_lookup.get("page_excerpt")
                or effective_web_lookup.get("snippets")
                or w_img
            )
        )
        updates: dict[str, Any] = {
            "matched_url": w_url,
            "grounded": has_hit,
            "price": float(w_price) if isinstance(w_price, (int, float)) else fb_res.price,
            "image_url": w_img or fb_res.image_url,
            "estimated_size": clean_size,
            "visual_match_score": visual_match_score,
        }
        if visual_match_score is not None and w_title:
            updates["title"] = w_title
            updates["title_confidence"] = max(fb_res.title_confidence, 90)
        resolved_fb_title = str(updates.get("title", fb_res.title))
        if not fb_res.brand and w_brand:
            updates["brand"] = w_brand
        resolved_fb_brand = str(updates.get("brand", fb_res.brand))
        if not fb_res.sub_range:
            det_b, det_s, _ = _detect_brand_and_subrange(
                f"{resolved_fb_brand} {resolved_fb_title}"
            )
            if det_s and (
                not det_b
                or not resolved_fb_brand
                or det_b.lower() == resolved_fb_brand.lower()
                or det_b.lower() in resolved_fb_brand.lower()
            ):
                updates["sub_range"] = det_s
        if w_fab:
            updates["fabric_composition"] = w_fab
            updates["fabric_summary"] = f"{w_fab} — {w_desc[:120]}" if w_desc else w_fab
            updates["fabric_confidence"] = max(fb_res.fabric_confidence, 82)
        if w_desc:
            updates["description"] = w_desc[:220]
        note_bits: list[str] = []
        if has_hit:
            note_bits.append(f"Verified via free web product lookup ({w_url}).")
        if visual_match_score is not None:
            note_bits.append(
                f"Visually matched via Marqo-FashionSigLIP ({visual_match_score:.2f} cosine similarity)."
            )
        if fb_res.reasoning_notes:
            note_bits.append(fb_res.reasoning_notes)
        if note_bits:
            updates["reasoning_notes"] = " ".join(note_bits).strip()

        raw_dict = fb_res.model_dump()
        raw_dict.update(updates)
        if "sub_range" in updates or "brand" in updates:
            raw_dict["brand_display"] = ""
        if "fabric_composition" in updates or "description" in updates:
            if "fabric_summary" not in updates:
                raw_dict["fabric_summary"] = ""
        raw_dict["category"] = _reconcile_category_with_fabric(
            normalize_inspector_category(raw_dict.get("category")),
            raw_dict.get("fabric_summary") or raw_dict.get("fabric_composition"),
            raw_dict.get("reasoning_notes"),
            raw_dict.get("title"),
        )
        fb_res = GarmentInspectionResult.model_validate(raw_dict)
    elif clean_size:
        fb_res = fb_res.model_copy(update={"estimated_size": clean_size})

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
    bypass_cache: bool = False,
    cache_path: Optional[Path] = None,
    use_local_vlm: bool = True,
    allow_vlm_download: bool = False,
    trigger_vlm_bg_download: Optional[bool] = None,
) -> GarmentInspectionResult:
    """3-Tier Zero-Billing Hybrid Inspector: Pure Gemini Flash -> Local M3 VLM -> FashionSigLIP."""
    del auto_enrich, bypass_cache
    if not image_bytes:
        raise ValueError("Empty image upload")

    key = _resolve_api_key(api_key)
    tier_note: Optional[str] = None

    # Tier 2: Pure Gemini Flash Vision (NO paid google_search tools) with 5-min 429 cooldown
    if is_gemini_in_cooldown():
        rem = int(max(1, round(gemini_cooldown_remaining())))
        tier_note = f"Gemini Flash skipped (5-min 429 cooldown active, {rem}s remaining)"
    elif client is not None or key:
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
            gemini_kwargs: dict[str, Any] = {
                "api_key": key,
                "client": active_client,
                "response_schema": _GeminiExtractionSchema,
            }
            if use_local_vlm and _is_local_vlm_cached():
                gemini_kwargs["skip_transient_retry"] = True
            payload, used_model = _call_gemini_structured(contents, **gemini_kwargs)
            final_res = _build_result_from_payload(
                payload,
                source="gemini",
                matched_url=None,
                grounded=False,
                cached=False,
                model_used=used_model,
            )
            final_res = _attach_size_guide_if_present(
                final_res,
                use_cache=use_cache,
                cache_path=cache_path,
            )

            return final_res
        except Exception as exc:
            if _is_rate_limit_error(exc):
                record_gemini_cooldown()
            err_detail = str(exc).strip() or type(exc).__name__
            log.warning("Gemini image inspection failed; routing to Tier 3/4: %s", err_detail)
            tier_note = f"Gemini API error: {err_detail[:320]}"
        finally:
            if local_client is not None and hasattr(local_client, "close"):
                try:
                    local_client.close()
                except Exception:
                    pass
    else:
        tier_note = NO_API_KEY_MESSAGE

    # Tier 3: Unlimited Local Apple Silicon VLM (Qwen2.5-VL-3B via mlx-vlm)
    if use_local_vlm:
        should_bg = (
            LOCAL_VLM_AUTO_DOWNLOAD
            if trigger_vlm_bg_download is None
            else bool(trigger_vlm_bg_download)
        )
        vlm_res = _inspect_with_local_mlx_vlm(
            image_bytes,
            filename,
            allow_download=allow_vlm_download,
            trigger_bg_download=should_bg,
        )
        if vlm_res is not None:
            if tier_note and tier_note not in vlm_res.reasoning_notes:
                vlm_notes = f"{tier_note}; {vlm_res.reasoning_notes}".strip("; ")
                vlm_res = vlm_res.model_copy(update={"reasoning_notes": vlm_notes})
            vlm_res = _attach_size_guide_if_present(
                vlm_res,
                use_cache=use_cache,
                cache_path=cache_path,
            )
            return vlm_res

    # Tier 4: Graceful Local Marqo-FashionSigLIP + Filename/Colour Heuristics
    pil_img = _decode_rgb_image(image_bytes)
    fb_res = _fallback_inspect_image(
        pil_img,
        filename=filename,
        use_vision_hints=use_vision_hints,
        vision_engine=vision_engine,
        fallback_reason=tier_note,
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
    bypass_cache: bool = False,
    cache_path: Optional[Path] = None,
) -> GarmentInspectionResult:
    """Inspect a product URL via public metadata + Gemini Flash (with self-healing discovery), falling back offline."""
    del bypass_cache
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
    fallback_note = NO_API_KEY_MESSAGE
    if is_gemini_in_cooldown():
        rem = int(max(1, round(gemini_cooldown_remaining())))
        fallback_note = f"Gemini Flash skipped (5-min 429 cooldown active, {rem}s remaining)"
    elif client is not None or key:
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
            "- brand: manufacturer brand name if present in the URL or listing metadata, else empty string \"\".\n"
            "- sub_range: leave empty (\"\") unless a sub-range or collection is explicitly printed on a label or listing.\n"
            f"- category: {_CATEGORY_GUIDANCE}\n"
            "- estimated_size: explicit size from URL/title if single-size listing, else '' with size_confidence 0 (NEVER guess '32x30' or another size).\n"
            "- fabric_composition: material composition or likely weave (e.g. '80% Cotton, 20% Polyester', '100% Merino Wool', 'brushed cotton-blend fleece', 'woven polyester').\n"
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
            res = _build_result_from_payload(
                payload,
                source="gemini",
                price=resolved_scraped.current_price if resolved_scraped else None,
                image_url=resolved_scraped.image_url if resolved_scraped else None,
                model_used=used_model,
            )
            res = _attach_size_guide_if_present(
                res,
                use_cache=use_cache,
                cache_path=cache_path,
            )
            return res
        except Exception as exc:
            if _is_rate_limit_error(exc):
                record_gemini_cooldown()
            err_detail = str(exc).strip() or type(exc).__name__
            log.warning("Gemini URL inspection failed; using local fallback: %s", err_detail)
            fallback_note = f"Gemini API error: {err_detail[:320]}"

    fb_res = _fallback_inspect_url(
        canon,
        scraped=resolved_scraped,
        sources_cfg=cfg,
        fallback_reason=fallback_note,
    )
    return _attach_size_guide_if_present(
        fb_res,
        use_cache=use_cache,
        cache_path=cache_path,
    )


# ---------------------------------------------------------------------------
# Pass & Teach Plain-English Reason Parser (Gemini Flash-Lite + Offline Fallback)
# ---------------------------------------------------------------------------
_PASS_GARMENT_TOKENS: tuple[tuple[str, str], ...] = (
    ("quarter-zips", "quarter zip"),
    ("quarter zips", "quarter zip"),
    ("quarter-zip", "quarter zip"),
    ("quarter zip", "quarter zip"),
    ("1/4 zip", "quarter zip"),
    ("half-zips", "half zip"),
    ("half zips", "half zip"),
    ("half-zip", "half zip"),
    ("half zip", "half zip"),
    ("1/2 zip", "half zip"),
    ("sweatshirts", "sweatshirt"),
    ("sweatshirt", "sweatshirt"),
    ("hoodies", "hoodie"),
    ("hoodie", "hoodie"),
    ("polo shirts", "polo"),
    ("polo shirt", "polo"),
    ("polos", "polo"),
    ("polo", "polo"),
    ("overshirts", "overshirt"),
    ("overshirt", "overshirt"),
    ("shackets", "overshirt"),
    ("shacket", "overshirt"),
    ("turtlenecks", "turtleneck"),
    ("turtleneck", "turtleneck"),
    ("roll necks", "turtleneck"),
    ("roll neck", "turtleneck"),
    ("cardigans", "cardigan"),
    ("cardigan", "cardigan"),
    ("joggers", "joggers"),
    ("jogger", "joggers"),
    ("track pants", "track pants"),
    ("chinos", "chinos"),
    ("chino", "chinos"),
    ("puffers", "puffer"),
    ("puffer", "puffer"),
    ("gilets", "gilet"),
    ("gilet", "gilet"),
    ("blazers", "blazer"),
    ("blazer", "blazer"),
    ("cargos", "cargo"),
    ("cargo", "cargo"),
    ("jumpers", "jumper"),
    ("jumper", "jumper"),
    ("sweaters", "jumper"),
    ("sweater", "jumper"),
    ("shorts", "shorts"),
    ("jeans", "jeans"),
)

_PASS_FABRIC_TOKENS: tuple[tuple[str, str], ...] = (
    ("french terry", "french terry"),
    ("merino wool", "merino"),
    ("merino", "merino"),
    ("cashmere", "cashmere"),
    ("lambswool", "wool"),
    ("polyester", "polyester"),
    ("polyamide", "polyamide"),
    ("acrylic", "acrylic"),
    ("fleece", "fleece"),
    ("sherpa", "sherpa"),
    ("borg", "borg"),
    ("nylon", "nylon"),
    ("viscose", "viscose"),
    ("elastane", "elastane"),
    ("cotton", "cotton"),
    ("linen", "linen"),
    ("wool", "wool"),
    ("corduroy", "corduroy"),
    ("denim", "denim"),
    ("velour", "velour"),
    ("loopback", "loopback"),
    ("mesh", "mesh"),
)

_PASS_PATTERN_TOKENS: tuple[str, ...] = (
    "camouflage",
    "camo",
    "neon",
    "floral",
    "paisley",
    "tie-dye",
    "tie dye",
    "leopard",
    "checkered",
    "tartan",
    "plaid",
    "striped",
    "polka dot",
    "colourblock",
    "colorblock",
)

_PASS_COLOUR_TOKENS: tuple[str, ...] = (
    "black",
    "white",
    "grey",
    "gray",
    "navy",
    "blue",
    "red",
    "green",
    "olive",
    "khaki",
    "beige",
    "stone",
    "cream",
    "brown",
    "tan",
    "yellow",
    "orange",
    "pink",
    "purple",
    "burgundy",
    "maroon",
    "teal",
    "mint",
    "mustard",
    "lilac",
    "coral",
)

_PASS_CATEGORY_PHRASES: tuple[tuple[str, str], ...] = (
    ("hoodie_sweatshirt", "hoodie_sweatshirt"),
    ("hoodies", "hoodie_sweatshirt"),
    ("hoodie", "hoodie_sweatshirt"),
    ("sweatshirts", "hoodie_sweatshirt"),
    ("sweatshirt", "hoodie_sweatshirt"),
    ("tracksuits", "tracksuit"),
    ("tracksuit", "tracksuit"),
    ("track pants", "track_pants"),
    ("joggers", "track_pants"),
    ("polos", "polo"),
    ("polo", "polo"),
    ("shorts", "shorts"),
    ("jeans", "jeans"),
    ("chinos", "chinos"),
    ("smart trousers", "smart_trousers"),
    ("trousers", "smart_trousers"),
    ("t-shirts", "tshirt"),
    ("tshirts", "tshirt"),
    ("outerwear", "outerwear"),
    ("footwear", "footwear"),
    ("accessories", "accessories"),
)

_PASS_AVOID_MARKERS = re.compile(
    r"\b(?:don't\s+like|dont\s+like|do\s+not\s+like|dislike|hate|avoid|never|no|not\s+a\s+fan|not\s+into|skip|stop\s+showing|can't\s+stand|cant\s+stand|too)\b",
    re.I,
)
_PASS_PREFER_MARKERS = re.compile(
    r"\b(?:prefer|love|want|rather\s+have|only\s+want|only\s+like)\b",
    re.I,
)
_BACK_GRAPHIC_RE = re.compile(
    r"\b(?:on\s+the\s+back|back\s+graphic|back\s+print|back\s+logo|rear\s+print|rear\s+graphic|loud\s+back|big\s+back)\b",
    re.I,
)
_BIG_LOGO_RE = re.compile(
    r"\b(?:big\s+logo|large\s+logo|large\s+chest\s+logo|huge\s+logo|chest\s+logo|oversized\s+logo|loud\s+logo|too\s+much\s+branding|heavy\s+branding|branding|graphic\s+print|too\s+loud|flashy|loud\s+print)\b",
    re.I,
)
_SLIM_FIT_RE = re.compile(
    r"\b(?:too\s+slim|slim\s+fit|slim-fit|too\s+tight|tight\s+fit|skinny|muscle\s+fit|spray\s+on|compression|too\s+fitted|fitted)\b",
    re.I,
)
_BOXY_FIT_RE = re.compile(
    r"\b(?:too\s+boxy|boxy\s+fit|boxy|oversized|too\s+baggy|baggy|drop\s+shoulder|dropped\s+shoulder|too\s+wide|too\s+loose)\b",
    re.I,
)
_CROPPED_FIT_RE = re.compile(r"\b(?:cropped|too\s+short|short\s+body|short\s+length)\b", re.I)
_LONGLINE_FIT_RE = re.compile(r"\b(?:longline|long-line|too\s+long)\b", re.I)
_OVERPRICED_RE = re.compile(
    r"\b(?:overpriced|too\s+expensive|too\s+pricey|pricey|not\s+enough\s+discount|deeper\s+sale|deeper\s+discount)\b",
    re.I,
)

_ALLOWED_RULE_TYPES: frozenset[str] = frozenset(
    {"avoid_trait", "prefer_trait", "avoid_brand", "avoid_category", "max_price_ratio"}
)


def _normalize_parsed_rules(
    raw_rules: Sequence[dict[str, Any]],
    *,
    source_text: str,
) -> list[dict[str, Any]]:
    seen: set[tuple[str, str]] = set()
    out: list[dict[str, Any]] = []
    for item in raw_rules:
        rtype = str(item.get("rule_type") or "").strip()
        target = re.sub(r"\s+", " ", str(item.get("target_value") or "")).strip()[:200]
        if rtype not in _ALLOWED_RULE_TYPES or not target:
            continue
        try:
            weight = float(item.get("weight", -12.0))
        except (TypeError, ValueError):
            weight = -12.0

        if rtype == "prefer_trait":
            weight = float(np.clip(abs(weight), 4.0, 15.0))
        elif rtype == "max_price_ratio":
            try:
                ratio = float(target)
            except ValueError:
                ratio = 0.75
            ratio = float(np.clip(ratio, 0.30, 0.95))
            target = f"{ratio:.2f}"
            weight = float(np.clip(-abs(weight), -25.0, -4.0))
        else:
            weight = float(np.clip(-abs(weight), -25.0, -4.0))

        dedupe_key = (rtype, target.lower())
        if dedupe_key in seen:
            continue
        seen.add(dedupe_key)
        out.append(
            {
                "rule_type": rtype,
                "target_value": target,
                "weight": round(weight, 2),
                "source_text": source_text,
            }
        )
    return out


def _extract_tokens_from_text(
    text: str,
    mapping: Sequence[tuple[str, str]],
) -> list[str]:
    low = (text or "").lower()
    found: list[str] = []
    for pat, canonical in mapping:
        if re.search(rf"(?<![a-z0-9]){re.escape(pat)}(?![a-z0-9])", low):
            if canonical not in found:
                found.append(canonical)
    return found


def _fallback_parse_pass_reason(
    reason_code: Optional[str],
    reason_text: Optional[str],
    product_context: Optional[dict[str, Any]] = None,
) -> list[dict[str, Any]]:
    ctx = product_context or {}
    clean_code = (reason_code or "").strip().lower()
    clean_text = (reason_text or "").strip()
    source_text = clean_text or clean_code

    ctx_brand = str(ctx.get("brand") or "").strip()
    ctx_fabric = str(ctx.get("fabric") or "").strip()
    ctx_title = str(ctx.get("title") or "").strip()
    ctx_colour = str(ctx.get("colour") or "").strip()

    rules: list[dict[str, Any]] = []

    if clean_text:
        clauses = [
            c.strip()
            for c in re.split(r"[.;!\n]+|\b(?:but|yet|however)\b", clean_text, flags=re.I)
            if c and c.strip()
        ]
        for clause in clauses:
            low = clause.lower()
            clause_rules_before = len(rules)

            # Handle "prefer X over Y" / "rather X than Y"
            m_over = re.search(
                r"\b(?:prefer|rather\s+have|want)\s+(.+?)\s+(?:over|instead\s+of|rather\s+than|than)\s+(.+)$",
                low,
            )
            if m_over:
                pos_part, neg_part = m_over.group(1), m_over.group(2)
                for fab in _extract_tokens_from_text(pos_part, _PASS_FABRIC_TOKENS):
                    rules.append({"rule_type": "prefer_trait", "target_value": fab, "weight": 8.0})
                for fab in _extract_tokens_from_text(neg_part, _PASS_FABRIC_TOKENS):
                    rules.append({"rule_type": "avoid_trait", "target_value": fab, "weight": -12.0})
                if len(rules) > clause_rules_before:
                    continue

            is_prefer = bool(_PASS_PREFER_MARKERS.search(low)) and not bool(
                _PASS_AVOID_MARKERS.search(low)
            )
            garments = _extract_tokens_from_text(low, _PASS_GARMENT_TOKENS)
            fabrics = _extract_tokens_from_text(low, _PASS_FABRIC_TOKENS)

            # 1) Compound garment + fabric (e.g., "don't like quarter zips in polyester")
            if garments and fabrics and not is_prefer:
                for g_tok in garments[:2]:
                    for f_tok in fabrics[:2]:
                        rules.append(
                            {
                                "rule_type": "avoid_trait",
                                "target_value": f"{g_tok} + {f_tok}",
                                "weight": -16.0,
                            }
                        )
            elif fabrics:
                for f_tok in fabrics:
                    if is_prefer:
                        rules.append({"rule_type": "prefer_trait", "target_value": f_tok, "weight": 8.0})
                    else:
                        rules.append({"rule_type": "avoid_trait", "target_value": f_tok, "weight": -12.0})

            # 2) Fit traits
            if _SLIM_FIT_RE.search(low):
                rules.append({"rule_type": "avoid_trait", "target_value": "slim fit", "weight": -12.0})
            if _BOXY_FIT_RE.search(low):
                rules.append({"rule_type": "avoid_trait", "target_value": "boxy fit", "weight": -12.0})
            if _CROPPED_FIT_RE.search(low):
                rules.append({"rule_type": "avoid_trait", "target_value": "cropped", "weight": -12.0})
            if _LONGLINE_FIT_RE.search(low):
                rules.append({"rule_type": "avoid_trait", "target_value": "longline", "weight": -10.0})

            # 3) Graphics / Logos / Back prints
            if _BACK_GRAPHIC_RE.search(low):
                rules.append({"rule_type": "avoid_trait", "target_value": "back graphic", "weight": -14.0})
            elif _BIG_LOGO_RE.search(low):
                rules.append({"rule_type": "avoid_trait", "target_value": "large logo", "weight": -12.0})

            # 4) Price sensitivity
            if _OVERPRICED_RE.search(low):
                rules.append({"rule_type": "max_price_ratio", "target_value": "0.70", "weight": -10.0})

            # 5) Explicit brand avoidance
            if _PASS_AVOID_MARKERS.search(low):
                if ctx_brand and re.search(rf"(?<![a-z0-9]){re.escape(ctx_brand.lower())}(?![a-z0-9])", low):
                    rules.append({"rule_type": "avoid_brand", "target_value": ctx_brand, "weight": -15.0})
                elif re.search(r"\b(?:this\s+brand|the\s+brand|avoid\s+brand)\b", low) and ctx_brand:
                    rules.append({"rule_type": "avoid_brand", "target_value": ctx_brand, "weight": -15.0})
                else:
                    for pat, label in _KNOWN_BRANDS:
                        if re.search(rf"(?<![a-z0-9]){re.escape(pat)}(?![a-z0-9])", low):
                            rules.append({"rule_type": "avoid_brand", "target_value": label, "weight": -15.0})
                            break

            # 6) Explicit standalone category rejection (when not qualified by fabric/fit/logo)
            if (
                not fabrics
                and len(rules) == clause_rules_before
                and _PASS_AVOID_MARKERS.search(low)
            ):
                for cat_pat, cat_code in _PASS_CATEGORY_PHRASES:
                    if re.search(rf"(?<![a-z0-9]){re.escape(cat_pat)}(?![a-z0-9])", low):
                        rules.append({"rule_type": "avoid_category", "target_value": cat_code, "weight": -14.0})
                        break

            # 7) Pattern & colour avoidance
            for pat in _PASS_PATTERN_TOKENS:
                if re.search(rf"(?<![a-z0-9]){re.escape(pat)}(?![a-z0-9])", low):
                    rules.append({"rule_type": "avoid_trait", "target_value": pat, "weight": -11.0})
            if _PASS_AVOID_MARKERS.search(low):
                for col in _PASS_COLOUR_TOKENS:
                    if re.search(rf"(?<![a-z0-9]){re.escape(col)}(?![a-z0-9])", low):
                        rules.append({"rule_type": "avoid_trait", "target_value": col, "weight": -10.0})

        # 8) Generic phrase fallback if plain-English note yielded no structured rules
        if not rules:
            cleaned_phrase = re.sub(
                r"^(?:i\s+)?(?:don't\s+like|dont\s+like|do\s+not\s+like|dislike|hate|avoid|never|no|not\s+into|not\s+a\s+fan\s+of|too)\s+",
                "",
                clean_text.strip(),
                flags=re.I,
            ).strip(" .,:;!?")
            if cleaned_phrase and cleaned_phrase.lower() not in {"other", "not my style", "already have similar"}:
                rules.append(
                    {
                        "rule_type": "avoid_trait",
                        "target_value": cleaned_phrase.lower()[:120],
                        "weight": -10.0,
                    }
                )

    if not rules and clean_code:
        if clean_code == "too_slim":
            rules.append({"rule_type": "avoid_trait", "target_value": "slim fit", "weight": -10.0})
        elif clean_code == "too_boxy":
            rules.append({"rule_type": "avoid_trait", "target_value": "boxy fit", "weight": -10.0})
        elif clean_code == "fleece":
            rules.append({"rule_type": "avoid_trait", "target_value": "fleece", "weight": -10.0})
        elif clean_code == "wrong_fabric":
            fab_tokens = _extract_tokens_from_text(ctx_fabric or ctx_title, _PASS_FABRIC_TOKENS)
            if fab_tokens:
                rules.append({"rule_type": "avoid_trait", "target_value": fab_tokens[0], "weight": -10.0})
        elif clean_code in {"big_logo", "too_loud"}:
            rules.append({"rule_type": "avoid_trait", "target_value": "large logo", "weight": -10.0})
        elif clean_code == "colour_pattern":
            col_src = f"{ctx_colour} {ctx_title}".lower()
            matched_pat = [
                p
                for p in _PASS_PATTERN_TOKENS
                if re.search(rf"(?<![a-z0-9]){re.escape(p)}(?![a-z0-9])", col_src)
            ]
            if matched_pat:
                rules.append({"rule_type": "avoid_trait", "target_value": matched_pat[0], "weight": -8.0})
            else:
                for col in _PASS_COLOUR_TOKENS:
                    if re.search(rf"(?<![a-z0-9]){re.escape(col)}(?![a-z0-9])", col_src):
                        rules.append({"rule_type": "avoid_trait", "target_value": col, "weight": -8.0})
                        break
        elif clean_code == "overpriced":
            rules.append({"rule_type": "max_price_ratio", "target_value": "0.75", "weight": -8.0})

    return _normalize_parsed_rules(rules, source_text=source_text)


def parse_pass_feedback_reason(
    reason_code: Optional[str],
    reason_text: Optional[str],
    product_context: Optional[dict[str, Any]] = None,
    *,
    api_key: Optional[str] = None,
    client: Any = None,
    timeout_ms: int = 10_000,
) -> list[dict[str, Any]]:
    """Extract structured LearnedPreferenceRule dicts from plain-English Pass feedback.

    Uses Gemini Flash-Lite (10s timeout) when ``reason_text`` is provided and a key/client
    is available, falling back cleanly to deterministic keyword/phrase extraction offline.
    Privacy rule: sends ONLY ``reason_code``, ``reason_text``, and anonymized product fields.
    """
    clean_code = (reason_code or "").strip().lower()
    clean_text = (reason_text or "").strip()
    ctx = product_context or {}
    safe_context = {
        k: str(ctx[k]).strip()[:200]
        for k in ("title", "brand", "sub_range", "category", "fabric", "colour")
        if ctx.get(k) is not None and str(ctx.get(k)).strip()
    }
    source_text = clean_text or clean_code

    key = _resolve_api_key(api_key)
    if clean_text and not is_gemini_in_cooldown() and (client is not None or key):
        from google import genai
        from google.genai import types

        prompt = (
            "You extract concise menswear preference rules from a user's Pass feedback on one garment.\n"
            "Return JSON matching the schema with a list of `rules`. Each rule has:\n"
            "- rule_type: one of 'avoid_trait', 'prefer_trait', 'avoid_brand', 'avoid_category', 'max_price_ratio'\n"
            "- target_value: concise lowercase phrase. For compound garment+fabric dislikes like "
            "'don't like quarter zips in polyester', combine with ' + ' (e.g. 'quarter zip + polyester') "
            "instead of banning the garment or fabric separately.\n"
            "  For fit use 'slim fit' or 'boxy fit'; for back prints use 'back graphic'; for chest/big logos use 'large logo'; "
            "for avoid_category use canonical category ('hoodie_sweatshirt', 'knitwear_top', 'shirts', 'polo', "
            "'outerwear', 'smart_trousers', 'track_pants', 'jeans', 'shorts', 'footwear', 'accessories'); "
            "for max_price_ratio use a decimal ratio string like '0.70'.\n"
            "- weight: negative float between -18.0 and -6.0 for avoid_* / max_price_ratio, positive float 6.0..12.0 for prefer_trait.\n"
            "Extract ONLY rules supported by the user note and garment context; return [] if generic.\n\n"
            f"Feedback payload:\n{json.dumps({'reason_code': clean_code, 'reason_text': clean_text, 'product': safe_context}, ensure_ascii=False)}"
        )

        local_client = None
        active_client = client
        if active_client is None:
            local_client = genai.Client(
                api_key=key,
                http_options=types.HttpOptions(timeout=max(10_000, int(timeout_ms))),
            )
            active_client = local_client
        try:
            payload, _ = _call_gemini_structured(
                [prompt],
                api_key=key,
                client=active_client,
                preferred_model=DEFAULT_GEMINI_LITE_MODEL,
                response_schema=_GeminiPassRulesSchema,
                skip_transient_retry=True,
            )
            raw_rules = payload.get("rules") if isinstance(payload, dict) else None
            if isinstance(raw_rules, list) and raw_rules:
                normalized = _normalize_parsed_rules(raw_rules, source_text=source_text)
                if normalized:
                    return normalized
        except Exception as exc:
            if _is_rate_limit_error(exc):
                record_gemini_cooldown()
            log.debug("Gemini Pass feedback parsing failed; using deterministic fallback: %s", exc)
        finally:
            if local_client is not None and hasattr(local_client, "close"):
                try:
                    local_client.close()
                except Exception:
                    pass

    return _fallback_parse_pass_reason(clean_code, clean_text, safe_context)


# ---------------------------------------------------------------------------
# Brand & Sub-Range Resolver + UK Sale Feed Discovery
# ---------------------------------------------------------------------------
_VALID_BRAND_TIERS: frozenset[str] = frozenset(
    {
        "high_end_high_street",
        "high_street",
        "sportswear",
        "specialist_sport",
        "value_staple",
        "discount_aggregator",
        "budget_trend",
    }
)

_BRAND_AFFINITY_BOOST_MAP: dict[str, float] = {
    "love": 12.0,
    "like": 6.0,
    "dislike": -10.0,
}

# (canonical_brand_lower, sub_range_lower) -> (canonical_brand, canonical_sub_range, tier, rationale, domains, known_sale_urls)
_BRAND_CATALOG_META: dict[str, dict[str, Any]] = {
    "m&s": {
        "brand": "M&S",
        "tier": "high_street",
        "rationale": "Reliable British high-street wardrobe staples spanning merino knitwear, chinos, and smart-casual outerwear.",
        "domains": ("www.marksandspencer.com",),
        "urls": ("https://www.marksandspencer.com/l/offers/mens",),
    },
    "uniqlo": {
        "brand": "Uniqlo",
        "tier": "value_staple",
        "rationale": "Functional Japanese everyday essentials known for consistent proportions and technical fabrics.",
        "domains": ("www.uniqlo.com",),
        "urls": ("https://www.uniqlo.com/uk/en/men/limited-offers",),
    },
    "percival": {
        "brand": "Percival",
        "tier": "high_end_high_street",
        "rationale": "Contemporary London menswear mixing tailored overshirts, textured knitwear, and modern British tailoring.",
        "domains": ("www.percivalclo.com",),
        "urls": ("https://www.percivalclo.com/collections/sale",),
    },
    "wax london": {
        "brand": "Wax London",
        "tier": "high_end_high_street",
        "rationale": "London-based contemporary label celebrated for textured overshirts, relaxed trousers, and tactile weaves.",
        "domains": ("waxlondon.com",),
        "urls": ("https://waxlondon.com/collections/mens-sale", "https://waxlondon.com/collections/sale"),
    },
    "folk clothing": {
        "brand": "Folk Clothing",
        "tier": "high_end_high_street",
        "rationale": "Understated London menswear focused on architectural cuts, natural yarns, and subtle textural details.",
        "domains": ("www.folkclothing.com",),
        "urls": ("https://www.folkclothing.com/collections/mens-sale",),
    },
    "folk": {
        "brand": "Folk Clothing",
        "tier": "high_end_high_street",
        "rationale": "Understated London menswear focused on architectural cuts, natural yarns, and subtle textural details.",
        "domains": ("www.folkclothing.com",),
        "urls": ("https://www.folkclothing.com/collections/mens-sale",),
    },
    "nike": {
        "brand": "Nike",
        "tier": "sportswear",
        "rationale": "Performance and lifestyle athleticwear combining technical synthetics, sneakers, and heritage silhouettes.",
        "domains": ("www.nike.com",),
        "urls": ("https://www.nike.com/gb/w/mens-sale-3yaepznik1",),
    },
    "adidas": {
        "brand": "Adidas",
        "tier": "sportswear",
        "rationale": "Classic athletic apparel and footwear spanning breathable training layers and archival sportswear.",
        "domains": ("www.adidas.co.uk",),
        "urls": ("https://www.adidas.co.uk/men-outlet",),
    },
    "reiss": {
        "brand": "Reiss",
        "tier": "high_end_high_street",
        "rationale": "Sleek modern British tailoring and refined neutral-toned smart-casual knitwear and outerwear.",
        "domains": ("www.reiss.com",),
        "urls": ("https://www.reiss.com/shop/feat-sale/gender-men",),
    },
    "cos": {
        "brand": "COS",
        "tier": "high_end_high_street",
        "rationale": "Architectural minimalist menswear featuring clean proportions, crisp poplins, and merino essentials.",
        "domains": ("www.cos.com",),
        "urls": ("https://www.cos.com/en_gbp/men/sale.html",),
    },
    "arket": {
        "brand": "Arket",
        "tier": "high_end_high_street",
        "rationale": "Nordic functional wardrobe staples crafted from heavyweight organic cottons, wool blends, and clean weaves.",
        "domains": ("www.arket.com",),
        "urls": ("https://www.arket.com/en_gbp/men/sale.html",),
    },
    "massimo dutti": {
        "brand": "Massimo Dutti",
        "tier": "high_end_high_street",
        "rationale": "Refined European smart-casual tailoring, fine knitwear, and neutral earth-tone outerwear.",
        "domains": ("www.massimodutti.com",),
        "urls": ("https://www.massimodutti.com/gb/men-sale-n1400",),
    },
    "crew clothing": {
        "brand": "Crew Clothing",
        "tier": "high_street",
        "rationale": "British coastal smart-casual shirting, quarter-zips, and relaxed cotton knitwear.",
        "domains": ("www.crewclothing.co.uk",),
        "urls": ("https://www.crewclothing.co.uk/collections/all-mens-clothing-sale",),
    },
    "lyle & scott": {
        "brand": "Lyle & Scott",
        "tier": "high_street",
        "rationale": "Scottish heritage knitwear, classic polos, and smart-casual outerwear.",
        "domains": ("www.lyleandscott.com",),
        "urls": ("https://www.lyleandscott.com/collections/sale",),
    },
    "tm lewin": {
        "brand": "TM Lewin",
        "tier": "high_street",
        "rationale": "Tailored Jermyn Street shirts, chinos, and sharp smart-casual menswear staples.",
        "domains": ("www.tmlewin.co.uk",),
        "urls": ("https://www.tmlewin.co.uk/collections/mens-sale",),
    },
    "charles tyrwhitt": {
        "brand": "Charles Tyrwhitt",
        "tier": "high_street",
        "rationale": "Structured British tailoring, breathable non-iron poplins, and smart-casual chinos.",
        "domains": ("www.charlestyrwhitt.com",),
        "urls": ("https://www.charlestyrwhitt.com/uk/clearance/",),
    },
    "gymshark": {
        "brand": "Gymshark",
        "tier": "sportswear",
        "rationale": "Athletic performance training gear and fitted stretch activewear.",
        "domains": ("uk.gymshark.com",),
        "urls": ("https://uk.gymshark.com/collections/outlet/mens",),
    },
    "castore": {
        "brand": "Castore",
        "tier": "sportswear",
        "rationale": "Engineered UK performance sportswear with lightweight stretch and moisture-wicking weaves.",
        "domains": ("castore.com",),
        "urls": ("https://castore.com/collections/steal-of-the-day",),
    },
    "under armour": {
        "brand": "Under Armour",
        "tier": "sportswear",
        "rationale": "Technical sweat-wicking athletic apparel and training footwear.",
        "domains": ("www.underarmour.co.uk",),
        "urls": ("https://www.underarmour.co.uk/en-gb/c/outlet/mens/",),
    },
    "asics": {
        "brand": "Asics",
        "tier": "specialist_sport",
        "rationale": "Precision-cushioned court, running, and athletic performance footwear and apparel.",
        "domains": ("www.asics.com",),
        "urls": ("https://www.asics.com/gb/en-gb/outlet-mens/c/ao10500000/",),
    },
    "canterbury": {
        "brand": "Canterbury",
        "tier": "specialist_sport",
        "rationale": "Durable heritage rugby and court training staples engineered for athletic builds.",
        "domains": ("www.canterbury.com",),
        "urls": ("https://www.canterbury.com/clearance.list",),
    },
    "new balance": {
        "brand": "New Balance",
        "tier": "sportswear",
        "rationale": "Heritage suede runners and clean athleisure staples built for everyday comfort.",
        "domains": ("www.newbalance.co.uk",),
        "urls": ("https://www.newbalance.co.uk/men/outlet/",),
    },
    "abercrombie & fitch": {
        "brand": "Abercrombie & Fitch",
        "tier": "high_street",
        "rationale": "Relaxed modern essentials with washed poplins, tailored trousers, and textured knits.",
        "domains": ("www.abercrombie.com",),
        "urls": ("https://www.abercrombie.com/shop/uk/mens-clearance",),
    },
    "hollister": {
        "brand": "Hollister",
        "tier": "high_street",
        "rationale": "Casual everyday tees, lightweight hoodies, and laid-back weekend staples.",
        "domains": ("www.hollisterco.com",),
        "urls": ("https://www.hollisterco.com/shop/uk/mens-clearance",),
    },
    "barbour": {
        "brand": "Barbour",
        "tier": "high_end_high_street",
        "rationale": "Heritage British waxed outerwear, quilted layers, and country-smart knitwear.",
        "domains": ("www.barbour.com",),
        "urls": ("https://www.barbour.com/uk/mens/offers",),
    },
    "fred perry": {
        "brand": "Fred Perry",
        "tier": "high_street",
        "rationale": "Iconic British piqué polos, zip-through track tops, and sharp knitwear.",
        "domains": ("www.fredperry.com",),
        "urls": ("https://www.fredperry.com/men/sale",),
    },
    "carhartt wip": {
        "brand": "Carhartt WIP",
        "tier": "high_end_high_street",
        "rationale": "Contemporary workwear-inspired overshirts, heavyweight canvas jackets, and relaxed-fit trousers.",
        "domains": ("www.carhartt-wip.com",),
        "urls": ("https://www.carhartt-wip.com/en/men-sale",),
    },
    "ralph lauren": {
        "brand": "Ralph Lauren",
        "tier": "high_end_high_street",
        "rationale": "Preppy heritage menswear anchored by oxford cloth shirting, cable knits, and piqué polos.",
        "domains": ("www.ralphlauren.co.uk",),
        "urls": ("https://www.ralphlauren.co.uk/en/men/sale/1020",),
    },
    "lululemon": {
        "brand": "Lululemon",
        "tier": "specialist_sport",
        "rationale": "Four-way stretch tailored commuter trousers and breathable technical athletic staples.",
        "domains": ("www.lululemon.co.uk",),
        "urls": ("https://www.lululemon.co.uk/en-gb/c/men/we-made-too-much",),
    },
    "patagonia": {
        "brand": "Patagonia",
        "tier": "specialist_sport",
        "rationale": "Durable outdoor technical layers, weatherproof shells, and sustainable everyday staples.",
        "domains": ("eu.patagonia.com",),
        "urls": ("https://eu.patagonia.com/gb/en/shop/web-specials-mens",),
    },
    "the north face": {
        "brand": "The North Face",
        "tier": "specialist_sport",
        "rationale": "Technical alpine outerwear, weather-sealed shells, and outdoor utility apparel.",
        "domains": ("www.thenorthface.co.uk",),
        "urls": ("https://www.thenorthface.co.uk/shop/en-gb/tnf-gb/men-outlet",),
    },
    "next": {
        "brand": "Next",
        "tier": "high_street",
        "rationale": "Accessible British high-street wardrobe staples across tailoring, casual shirting, and chinos.",
        "domains": ("www.next.co.uk",),
        "urls": ("https://www.next.co.uk/clearance/gender-men",),
    },
    "moss bros": {
        "brand": "Moss Bros",
        "tier": "high_street",
        "rationale": "Contemporary UK tailoring, wool-blend blazers, and smart-casual pleated trousers.",
        "domains": ("www.moss.co.uk",),
        "urls": ("https://www.moss.co.uk/sale",),
    },
    "boohooman": {
        "brand": "boohooMAN",
        "tier": "budget_trend",
        "rationale": "Trend-led budget menswear across casual separates and seasonal sale drops.",
        "domains": ("www.boohooman.com",),
        "urls": ("https://www.boohooman.com/categories/mens-sale",),
    },
}

_SUBRANGE_RESOLVER_RULES: tuple[dict[str, Any], ...] = (
    {
        "patterns": ("autograph",),
        "brand": "M&S",
        "sub_range": "Autograph",
        "tier": "high_end_high_street",
        "rationale": "Elevated quiet-luxury UK tailoring, merino knitwear, and structured smart-casual staples from M&S Autograph.",
        "domains": ("www.marksandspencer.com",),
        "urls": ("https://www.marksandspencer.com/l/autograph?filter=Categories%253DSubCategory_32834717",),
    },
    {
        "patterns": ("goodmove", "good move"),
        "brand": "M&S",
        "sub_range": "GoodMove",
        "tier": "sportswear",
        "rationale": "Breathable, quick-dry technical activewear and stretch athleisure designed for comfort and movement.",
        "domains": ("www.marksandspencer.com",),
        "urls": ("https://www.marksandspencer.com/l/goodmove/mens",),
    },
    {
        "patterns": ("blue harbour",),
        "brand": "M&S",
        "sub_range": "Blue Harbour",
        "tier": "high_street",
        "rationale": "Classic coastal-inspired casual cotton shirts, polos, and relaxed weekend essentials from M&S.",
        "domains": ("www.marksandspencer.com",),
        "urls": ("https://www.marksandspencer.com/l/men/blue-harbour",),
    },
    {
        "patterns": ("next self",),
        "brand": "Next",
        "sub_range": "Self",
        "tier": "high_street",
        "rationale": "Minimalist, elevated everyday menswear with clean silhouettes and soft contemporary fabrics.",
        "domains": ("www.next.co.uk",),
        "urls": ("https://www.next.co.uk/shop/gender-men-brand-self",),
    },
    {
        "patterns": ("airism",),
        "brand": "Uniqlo",
        "sub_range": "AIRism",
        "tier": "value_staple",
        "rationale": "Ultra-breathable, moisture-wicking Japanese innerwear and smooth lightweight everyday tops.",
        "domains": ("www.uniqlo.com",),
        "urls": ("https://www.uniqlo.com/uk/en/men/airism",),
    },
    {
        "patterns": ("dry-ex", "dry ex"),
        "brand": "Uniqlo",
        "sub_range": "DRY-EX",
        "tier": "value_staple",
        "rationale": "Fast-drying technical knit polos and athletic tees engineered for warm-weather breathability.",
        "domains": ("www.uniqlo.com",),
        "urls": ("https://www.uniqlo.com/uk/en/men/sport-utility-wear",),
    },
    {
        "patterns": ("heattech",),
        "brand": "Uniqlo",
        "sub_range": "Heattech",
        "tier": "value_staple",
        "rationale": "Lightweight heat-retaining Japanese base layers for cold-weather layering.",
        "domains": ("www.uniqlo.com",),
        "urls": ("https://www.uniqlo.com/uk/en/men/heattech",),
    },
    {
        "patterns": ("acg", "all conditions gear"),
        "brand": "Nike",
        "sub_range": "ACG",
        "tier": "specialist_sport",
        "rationale": "Nike All Conditions Gear technical outdoor menswear built with weather-resistant shells and utility cuts.",
        "domains": ("www.nike.com",),
        "urls": ("https://www.nike.com/gb/w/mens-acg-sale-3yaepznik1z93si",),
    },
    {
        "patterns": ("terrex",),
        "brand": "Adidas",
        "sub_range": "Terrex",
        "tier": "specialist_sport",
        "rationale": "Technical trail and outdoor performance apparel engineered for rugged, breathable protection.",
        "domains": ("www.adidas.co.uk",),
        "urls": ("https://www.adidas.co.uk/terrex-men-outlet",),
    },
    {
        "patterns": ("originals",),
        "brand": "Adidas",
        "sub_range": "Originals",
        "tier": "sportswear",
        "rationale": "Heritage archival sportswear blending classic track silhouettes with retro streetwear details.",
        "domains": ("www.adidas.co.uk",),
        "urls": ("https://www.adidas.co.uk/men-originals-outlet",),
    },
    {
        "patterns": ("protek",),
        "brand": "Castore",
        "sub_range": "Protek",
        "tier": "specialist_sport",
        "rationale": "Technical stretch weather-protective training layers from Castore.",
        "domains": ("castore.com",),
        "urls": ("https://castore.com/collections/steal-of-the-day",),
    },
    {
        "patterns": ("polo ralph lauren", "ralph lauren polo"),
        "brand": "Ralph Lauren",
        "sub_range": "Polo",
        "tier": "high_end_high_street",
        "rationale": "Preppy heritage menswear anchored by oxford cloth shirting, cable knits, and piqué polos.",
        "domains": ("www.ralphlauren.co.uk",),
        "urls": ("https://www.ralphlauren.co.uk/en/men/sale/1020",),
    },
)

_BRAND_RESOLVE_ALIASES: tuple[tuple[str, str], ...] = (
    ("marks & spencer", "M&S"),
    ("marks and spencer", "M&S"),
    ("m & s", "M&S"),
    ("m&s", "M&S"),
    ("abercrombie & fitch", "Abercrombie & Fitch"),
    ("abercrombie and fitch", "Abercrombie & Fitch"),
    ("abercrombie", "Abercrombie & Fitch"),
    ("folk clothing", "Folk Clothing"),
    ("folk", "Folk Clothing"),
    ("wax london", "Wax London"),
    ("crew clothing", "Crew Clothing"),
    ("charles tyrwhitt", "Charles Tyrwhitt"),
    ("massimo dutti", "Massimo Dutti"),
    ("lyle & scott", "Lyle & Scott"),
    ("lyle and scott", "Lyle & Scott"),
    ("t.m. lewin", "TM Lewin"),
    ("tm lewin", "TM Lewin"),
    ("carhartt wip", "Carhartt WIP"),
    ("under armour", "Under Armour"),
    ("new balance", "New Balance"),
    ("the north face", "The North Face"),
    ("ralph lauren", "Ralph Lauren"),
    ("fred perry", "Fred Perry"),
    ("moss bros", "Moss Bros"),
    ("boohooman", "boohooMAN"),
    ("percival", "Percival"),
    ("uniqlo", "Uniqlo"),
    ("nike", "Nike"),
    ("adidas", "Adidas"),
    ("reiss", "Reiss"),
    ("cos", "COS"),
    ("arket", "Arket"),
    ("gymshark", "Gymshark"),
    ("castore", "Castore"),
    ("asics", "Asics"),
    ("canterbury", "Canterbury"),
    ("hollister", "Hollister"),
    ("barbour", "Barbour"),
    ("lululemon", "Lululemon"),
    ("patagonia", "Patagonia"),
    ("next", "Next"),
)


def _normalize_brand_tier(raw_tier: Optional[str]) -> str:
    cleaned = re.sub(r"[\s-]+", "_", (raw_tier or "").strip().lower())
    if cleaned in _VALID_BRAND_TIERS:
        return cleaned
    if "luxury" in cleaned or "premium" in cleaned or "contemporary" in cleaned:
        return "high_end_high_street"
    if "outdoor" in cleaned or "technical" in cleaned or "specialist" in cleaned:
        return "specialist_sport"
    if "sport" in cleaned or "athletic" in cleaned or "active" in cleaned:
        return "sportswear"
    if "value" in cleaned or "basic" in cleaned or "essential" in cleaned:
        return "value_staple"
    if "budget" in cleaned:
        return "budget_trend"
    return "high_street"


def _clean_brand_title_case(text: str) -> str:
    cleaned = re.sub(r"\s+", " ", (text or "").strip())
    if not cleaned:
        return ""
    tokens = []
    for tok in cleaned.split(" "):
        if tok.upper() in {"M&S", "COS", "ACG", "WIP", "TM"}:
            tokens.append(tok.upper())
        elif tok.islower() or tok.isupper():
            tokens.append(tok.capitalize())
        else:
            tokens.append(tok)
    return " ".join(tokens)


def _fallback_resolve_brand_and_subrange(user_input: str) -> dict[str, Any]:
    raw = re.sub(r"\s+", " ", (user_input or "").strip())
    low = raw.lower()
    if not raw:
        return {
            "canonical_brand": "",
            "sub_range": "",
            "tier": "high_street",
            "rationale": "",
            "candidate_domains": [],
            "seed_urls": [],
        }

    # 1) Check exact sub-range patterns first
    for rule in _SUBRANGE_RESOLVER_RULES:
        for pat in rule["patterns"]:
            if re.search(rf"(?<![a-z0-9]){re.escape(pat)}(?![a-z0-9])", low):
                return {
                    "canonical_brand": rule["brand"],
                    "sub_range": rule["sub_range"],
                    "tier": rule["tier"],
                    "rationale": rule["rationale"],
                    "candidate_domains": list(rule["domains"]),
                    "seed_urls": list(rule.get("urls", ())),
                }

    # 2) Check known canonical brands
    for pat, canonical in _BRAND_RESOLVE_ALIASES:
        if re.search(rf"(?<![a-z0-9]){re.escape(pat)}(?![a-z0-9])", low):
            meta = _BRAND_CATALOG_META.get(canonical.lower(), {})
            remainder = re.sub(
                rf"(?<![a-z0-9]){re.escape(pat)}(?![a-z0-9])", "", raw, count=1, flags=re.I
            ).strip(" -–—:/")
            # Only treat trailing words as a sub-range when they aren't generic filler
            if remainder.lower() in {"mens", "men", "menswear", "uk", "sale", "outlet", "clothing"}:
                remainder = ""
            sub_range = _clean_brand_title_case(remainder) if remainder else ""
            if sub_range.upper() in {"ACG", "AIRISM", "DRY-EX"}:
                sub_range = {"ACG": "ACG", "AIRISM": "AIRism", "DRY-EX": "DRY-EX"}[sub_range.upper()]
            tier = meta.get("tier", "high_street")
            rationale = meta.get(
                "rationale",
                f"Curated UK menswear pieces from {canonical}{' ' + sub_range if sub_range else ''}.",
            )
            return {
                "canonical_brand": meta.get("brand", canonical),
                "sub_range": sub_range,
                "tier": tier,
                "rationale": rationale,
                "candidate_domains": list(meta.get("domains", ())),
                "seed_urls": list(meta.get("urls", ())),
            }

    # 3) Unknown brand — preserve clean casing, brand-wide
    canonical = _clean_brand_title_case(raw)
    slug = re.sub(r"[^a-z0-9]+", "", canonical.lower())
    domains = [f"www.{slug}.co.uk", f"www.{slug}.com"] if slug else []
    return {
        "canonical_brand": canonical,
        "sub_range": "",
        "tier": "high_street",
        "rationale": f"Contemporary UK menswear label {canonical} tracked for smart-casual and seasonal sale value.",
        "candidate_domains": domains,
        "seed_urls": [],
    }


def _probe_candidate_sale_urls(
    canonical_brand: str,
    sub_range: str,
    candidate_domains: Sequence[str],
    *,
    seed_urls: Sequence[str] = (),
    timeout_s: float = 4.0,
    http_client: Any = None,
) -> list[dict[str, Any]]:
    """Probe 2-3 likely UK menswear sale / Shopify JSON collection feeds safely."""
    del sub_range
    bases: list[str] = []
    seen_hosts: set[str] = set()

    def _add_host(raw_host: str) -> None:
        host = (raw_host or "").strip().lower()
        host = re.sub(r"^https?://", "", host).split("/", 1)[0]
        if not host or "." not in host or host in seen_hosts:
            return
        seen_hosts.add(host)
        bases.append(f"https://{host}")

    for dom in candidate_domains:
        _add_host(dom)
    for su in seed_urls:
        parsed = urlparse(su)
        if parsed.netloc:
            _add_host(parsed.netloc)

    slug = re.sub(r"[^a-z0-9]+", "", (canonical_brand or "").lower())
    if not bases and slug:
        _add_host(f"www.{slug}.co.uk")
        _add_host(f"www.{slug}.com")

    bases = bases[:2]
    results: list[dict[str, Any]] = []
    seen_urls: set[str] = set()

    def _add_candidate(scrape_type: str, url: str, verified: bool) -> None:
        clean_u = url.rstrip("/")
        if not clean_u or clean_u in seen_urls:
            return
        seen_urls.add(clean_u)
        results.append(
            {"scrape_type": scrape_type, "url": clean_u, "verified": bool(verified)}
        )

    own_client = None
    active_http = http_client
    if active_http is None:
        own_client = httpx.Client(
            timeout=timeout_s,
            follow_redirects=True,
            headers={"User-Agent": USER_AGENT},
        )
        active_http = own_client

    probes_used = 0
    max_probes = 6
    try:
        # 1) Probe native Shopify collection JSON feeds first (preferred zero-browser path)
        unreachable_bases: set[str] = set()
        for base in bases:
            found_shopify_for_base = False
            for col in ("mens-sale", "sale"):
                if probes_used >= max_probes:
                    break
                probes_used += 1
                json_url = f"{base}/collections/{col}/products.json?limit=1"
                collection_url = f"{base}/collections/{col}"
                try:
                    resp = active_http.get(json_url)
                    if resp.status_code == 200:
                        data = resp.json()
                        if isinstance(data, dict) and isinstance(data.get("products"), list):
                            _add_candidate("shopify_or_crawl", collection_url, True)
                            found_shopify_for_base = True
                            break
                except (httpx.ConnectError, httpx.TimeoutException):
                    unreachable_bases.add(base)
                    break
                except Exception:
                    continue
            if found_shopify_for_base and len(results) >= 1:
                break

        # 2) Probe known / standard UK sale collection URLs via HEAD (falling back to GET on 405)
        html_candidates: list[str] = []
        for u in seed_urls:
            if u not in html_candidates:
                html_candidates.append(u)
        if not results:
            for base in bases:
                if base in unreachable_bases:
                    continue
                for path in ("/collections/mens-sale", "/collections/sale", "/mens/sale"):
                    cand = f"{base}{path}"
                    if cand not in html_candidates:
                        html_candidates.append(cand)

        for cand_url in html_candidates:
            if len(results) >= 3 or probes_used >= max_probes:
                break
            if cand_url.rstrip("/") in seen_urls:
                continue
            cand_parsed = urlparse(cand_url)
            cand_base = f"{cand_parsed.scheme}://{cand_parsed.netloc}" if cand_parsed.netloc else ""
            if cand_base in unreachable_bases:
                continue
            probes_used += 1
            try:
                resp = active_http.head(cand_url)
                if resp.status_code == 405:
                    resp = active_http.get(cand_url)
                final_url = str(getattr(resp, "url", cand_url) or cand_url)
                body_text = getattr(resp, "text", "") or ""
                try:
                    _check_block(resp.status_code, body_text, None)
                    blocked = False
                except SourceBlocked:
                    blocked = True
                if 200 <= resp.status_code < 400 and not blocked:
                    _add_candidate("crawl4ai", final_url, True)
            except (httpx.ConnectError, httpx.TimeoutException):
                if cand_base:
                    unreachable_bases.add(cand_base)
                continue
            except Exception:
                continue

        # 3) Always provide unverified suggestions if nothing verified and seed URLs exist
        for su in seed_urls:
            if len(results) >= 3:
                break
            if su.rstrip("/") not in seen_urls:
                is_shopify_guess = "/collections/" in su
                _add_candidate(
                    "shopify_or_crawl" if is_shopify_guess else "crawl4ai",
                    su,
                    False,
                )
    finally:
        if own_client is not None:
            try:
                own_client.close()
            except Exception:
                pass

    results.sort(key=lambda item: (0 if item["verified"] else 1, 0 if item["scrape_type"] == "shopify_or_crawl" else 1))
    return results[:3]


def resolve_brand_and_subrange(
    user_input: str,
    *,
    affinity: str = "love",
    probe_urls: bool = True,
    api_key: Optional[str] = None,
    client: Any = None,
    timeout_ms: int = 12_000,
    http_client: Any = None,
) -> dict[str, Any]:
    """Resolve plain-English brand / sub-range input into canonical metadata and UK sale feed URLs.

    Uses Gemini Flash-Lite (12s timeout) when available, falling back cleanly to deterministic
    UK menswear catalog rules offline. Sends ONLY ``user_input`` to Gemini (no personal profile data).
    """
    clean_input = re.sub(r"\s+", " ", (user_input or "").strip())
    clean_aff = (affinity or "love").strip().lower()
    if clean_aff not in _BRAND_AFFINITY_BOOST_MAP:
        clean_aff = "love"
    suggested_boost = _BRAND_AFFINITY_BOOST_MAP[clean_aff]

    fallback = _fallback_resolve_brand_and_subrange(clean_input)
    resolved_brand = fallback["canonical_brand"]
    resolved_sub_range = fallback["sub_range"]
    resolved_tier = fallback["tier"]
    resolved_rationale = fallback["rationale"]
    candidate_domains: list[str] = list(fallback["candidate_domains"])
    seed_urls: list[str] = list(fallback["seed_urls"])

    key = _resolve_api_key(api_key)
    if clean_input and not is_gemini_in_cooldown() and (client is not None or key):
        from google import genai
        from google.genai import types

        prompt = (
            "You normalize plain-English UK menswear brand or sub-range requests into structured JSON.\n"
            "Rules:\n"
            "- canonical_brand: official parent brand name (e.g. 'M&S' for Marks & Spencer, 'Uniqlo', 'Nike', 'Percival', 'Wax London').\n"
            "- sub_range: exact official sub-range/diffusion line ONLY if the user named one (e.g. 'Autograph', 'AIRism', 'ACG'), otherwise empty string ''.\n"
            "- tier: one of 'high_end_high_street', 'high_street', 'sportswear', 'specialist_sport', 'value_staple', 'budget_trend'.\n"
            "- rationale: exactly 1 concise sentence summarizing the brand/range aesthetic, fabrics, and fit style.\n"
            "- candidate_domains: 1 to 2 official UK storefront domains (hostnames only, e.g. ['waxlondon.com']).\n\n"
            f"User input: {json.dumps(clean_input, ensure_ascii=False)}"
        )

        local_client = None
        active_client = client
        if active_client is None:
            local_client = genai.Client(
                api_key=key,
                http_options=types.HttpOptions(timeout=max(10_000, int(timeout_ms))),
            )
            active_client = local_client
        try:
            payload, _ = _call_gemini_structured(
                [prompt],
                api_key=key,
                client=active_client,
                preferred_model=DEFAULT_GEMINI_LITE_MODEL,
                response_schema=_GeminiBrandResolveSchema,
                skip_transient_retry=True,
            )
            if isinstance(payload, dict):
                gem_brand = str(payload.get("canonical_brand") or "").strip()
                gem_sub = str(payload.get("sub_range") or "").strip()
                gem_tier = str(payload.get("tier") or "").strip()
                gem_rat = str(payload.get("rationale") or "").strip()
                gem_doms = payload.get("candidate_domains") or []

                # Normalize Gemini brand/sub-range through deterministic aliases
                re_norm = _fallback_resolve_brand_and_subrange(
                    f"{gem_brand} {gem_sub}".strip() if gem_brand else clean_input
                )
                if re_norm["canonical_brand"]:
                    resolved_brand = re_norm["canonical_brand"]
                elif gem_brand:
                    resolved_brand = gem_brand

                if gem_sub:
                    resolved_sub_range = re_norm["sub_range"] or gem_sub
                elif not fallback["sub_range"]:
                    resolved_sub_range = ""

                if gem_tier:
                    resolved_tier = _normalize_brand_tier(gem_tier)
                if gem_rat:
                    resolved_rationale = gem_rat[:280]
                if isinstance(gem_doms, list):
                    for d in gem_doms:
                        ds = str(d or "").strip().lower()
                        if ds and ds not in candidate_domains:
                            candidate_domains.append(ds)
        except Exception as exc:
            if _is_rate_limit_error(exc):
                record_gemini_cooldown()
            log.debug("Gemini brand/sub-range resolution failed; using deterministic fallback: %s", exc)
        finally:
            if local_client is not None and hasattr(local_client, "close"):
                try:
                    local_client.close()
                except Exception:
                    pass

    candidate_sale_urls: list[dict[str, Any]] = []
    if probe_urls and resolved_brand:
        candidate_sale_urls = _probe_candidate_sale_urls(
            resolved_brand,
            resolved_sub_range,
            candidate_domains,
            seed_urls=seed_urls,
            timeout_s=4.0,
            http_client=http_client,
        )

    return {
        "canonical_brand": resolved_brand,
        "sub_range": resolved_sub_range,
        "tier": resolved_tier,
        "suggested_boost": float(suggested_boost),
        "rationale": resolved_rationale,
        "candidate_sale_urls": candidate_sale_urls,
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Wardrobe Scout AI Inspector utilities")
    parser.add_argument(
        "--warmup-vlm",
        action="store_true",
        help="Download and warm up local Apple Silicon MLX VLM",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Override LOCAL_VLM_MODEL repository id",
    )
    args = parser.parse_args()
    if args.warmup_vlm:
        target = _resolve_local_vlm_model(args.model)
        print(f"Warming up local MLX VLM: {target} ...")
        warmup_local_vlm(target)
        print("Local MLX VLM ready.")
