"""AI Garment Inspector powered by Gemini 2.5 Flash with deterministic offline fallback.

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

import json
import logging
import os
import re
import threading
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
)

log = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
# Load .env once at import time with override=False so callers/tests can unset GEMINI_API_KEY.
load_dotenv(PROJECT_ROOT / ".env", override=False)

GEMINI_MODEL = "gemini-2.5-flash"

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

_CATEGORY_PROMPTS: dict[InspectorCategory, str] = {
    "knitwear_top": "a knitted sweater, jumper, cardigan, or half-zip knitwear top",
    "smart_trousers": "tailored smart trousers, chinos, or dress pants",
    "track_pants": "athletic joggers, sweatpants, or sportswear track pants",
    "footwear": "a pair of trainers, sneakers, shoes, or boots",
    "outerwear": "a jacket, coat, puffer, gilet, or outerwear layer",
    "shirts": "a collared shirt, button-down oxford, polo shirt, overshirt, or t-shirt",
    "jeans": "a pair of denim jeans",
    "shorts": "a pair of casual or athletic shorts",
    "hoodie_sweatshirt": "a hooded sweatshirt, fleece pullover, or crewneck sweatshirt",
    "accessories": "a fashion accessory such as a cap, beanie, belt, scarf, or bag",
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

_CONSERVATIVE_FALLBACK_SIZE: dict[InspectorCategory, str] = {
    "knitwear_top": "M",
    "smart_trousers": "32R",
    "track_pants": "M",
    "footwear": "",
    "outerwear": "M",
    "shirts": "M",
    "jeans": "32x30",
    "shorts": "M",
    "hoodie_sweatshirt": "M",
    "accessories": "One Size",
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

_GENERIC_FILENAME_RE = re.compile(
    r"^(?:img|dsc|pxl|photo|image|pic|upload|screenshot|screen[_\s-]?shot|capture|untitled|garment|item)"
    r"(?:[_\s-]?\d+)*$",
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


# ---------------------------------------------------------------------------
# Pydantic Schemas
# ---------------------------------------------------------------------------
class _GeminiExtractionSchema(BaseModel):
    """Structured JSON schema requested from Gemini 2.5 Flash."""

    title: str
    brand: str = ""
    sub_range: Optional[str] = None
    category: InspectorCategory
    estimated_size: str = ""
    fabric_composition: str = ""
    description: str = ""
    title_confidence: int = Field(ge=0, le=100)
    brand_confidence: int = Field(ge=0, le=100)
    category_confidence: int = Field(ge=0, le=100)
    size_confidence: int = Field(ge=0, le=100)
    fabric_confidence: int = Field(ge=0, le=100)
    reasoning_notes: str = ""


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
    source: Literal["gemini", "local_fallback"] = "local_fallback"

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


def _extract_size_from_text(text: str, category: InspectorCategory) -> tuple[str, int]:
    raw = (text or "").strip()
    if raw:
        m_shoe = re.search(r"\b((?:UK|EU)\s*\d{1,2}(?:\.\d)?)\b", raw, re.I)
        if m_shoe:
            val = re.sub(r"\s+", " ", m_shoe.group(1).upper())
            return val, 68

        m_wx = re.search(r"\bW?(\d{2})\s*[xX/]\s*L?(\d{2})\b", raw)
        if m_wx and 26 <= int(m_wx.group(1)) <= 44 and 26 <= int(m_wx.group(2)) <= 36:
            return f"{m_wx.group(1)}x{m_wx.group(2)}", 68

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

    return _CONSERVATIVE_FALLBACK_SIZE.get(category, "M"), 24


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
                vec = cache.get(f"text:inspector_cat:{cat}", model_id=model_id)
                if vec is not None:
                    out[cat] = vec  # type: ignore[index]
                else:
                    missing_cats.append(cat)  # type: ignore[arg-type]
        else:
            missing_cats = list(VALID_INSPECTOR_CATEGORIES)  # type: ignore[arg-type]

        if missing_cats:
            prompts = [_CATEGORY_PROMPTS[c] for c in missing_cats]
            vecs = engine.encode_texts(prompts)
            to_store: list[tuple[str, np.ndarray]] = []
            for cat, vec in zip(missing_cats, vecs):
                out[cat] = vec
                to_store.append((f"text:inspector_cat:{cat}", vec))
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
# Gemini Structured Extraction
# ---------------------------------------------------------------------------
_IMAGE_PROMPT = (
    "You are a menswear & apparel garment cataloguing specialist. "
    "Analyze ONLY the garment visible in this single photo (and the filename hint if provided). "
    "Return structured JSON with:\n"
    "- title: concise item name (e.g. 'Navy Merino Half-Zip Jumper').\n"
    "- brand: manufacturer brand if visible or strongly identifiable (e.g. 'M&S', 'Crew Clothing', 'Hollister', 'Castore', 'Next', 'Uniqlo', 'Reiss'), else empty string.\n"
    "- sub_range: specific sub-range/collection if applicable (e.g. 'Autograph', 'GoodMove', 'Self', 'AIRism'), else null.\n"
    "- category: map strictly to one of: knitwear_top, smart_trousers, track_pants, footwear, outerwear, shirts, jeans, shorts, hoodie_sweatshirt, accessories.\n"
    "- estimated_size: read any visible neck/waist/shoe size tag accurately (high confidence 80-98); if no tag is readable, provide a conservative typical size estimate with low confidence (20-55).\n"
    "- fabric_composition: identify likely fabric or weave even without a care label (e.g. 'brushed cotton-blend fleece', 'extra-fine merino', 'quilted nylon', 'woven polyester', 'heavy cotton pique').\n"
    "- description: 1 concise sentence describing fabric feel/weight, collar/silhouette, and colour.\n"
    "- title_confidence, brand_confidence, category_confidence, size_confidence, fabric_confidence: integers 0-100 reflecting true certainty.\n"
    "- reasoning_notes: brief 1-2 sentence explanation of visual cues used or uncertainties."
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
    data = json.loads(fenced)
    if not isinstance(data, dict):
        raise ValueError("Gemini JSON output was not an object")
    return data


def _call_gemini_structured(
    contents: list[Any],
    *,
    api_key: str,
    client: Any = None,
) -> dict[str, Any]:
    from google import genai
    from google.genai import types

    local_client = None
    active_client = client
    if active_client is None:
        local_client = genai.Client(api_key=api_key)
        active_client = local_client

    try:
        config = types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=_GeminiExtractionSchema,
            temperature=0.2,
        )
        response = active_client.models.generate_content(
            model=GEMINI_MODEL,
            contents=contents,
            config=config,
        )
        return _extract_response_payload(response)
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
) -> GarmentInspectionResult:
    cat = normalize_inspector_category(str(payload.get("category") or ""))
    sub_range = payload.get("sub_range")
    if isinstance(sub_range, str):
        sub_range = sub_range.strip() or None
    else:
        sub_range = None

    return GarmentInspectionResult(
        title=str(payload.get("title") or "Inspected Garment").strip() or "Inspected Garment",
        brand=str(payload.get("brand") or "").strip(),
        sub_range=sub_range,
        category=cat,
        estimated_size=str(payload.get("estimated_size") or "").strip(),
        fabric_composition=str(payload.get("fabric_composition") or "").strip(),
        description=str(payload.get("description") or "").strip(),
        title_confidence=_clamp_conf(payload.get("title_confidence"), 75),
        brand_confidence=_clamp_conf(payload.get("brand_confidence"), 60),
        category_confidence=_clamp_conf(payload.get("category_confidence"), 80),
        size_confidence=_clamp_conf(payload.get("size_confidence"), 40),
        fabric_confidence=_clamp_conf(payload.get("fabric_confidence"), 65),
        reasoning_notes=str(payload.get("reasoning_notes") or "").strip(),
        price=price,
        image_url=image_url,
        source="gemini",
    )


# ---------------------------------------------------------------------------
# Deterministic Local Fallbacks
# ---------------------------------------------------------------------------
def _prepare_image(image_bytes: bytes) -> tuple[Image.Image, bytes, str]:
    if not image_bytes:
        raise ValueError("Empty image upload")
    try:
        with Image.open(BytesIO(image_bytes)) as raw_img:
            rgb = raw_img.convert("RGB")
    except (OSError, UnidentifiedImageError) as exc:
        raise ValueError(f"Invalid image file: {exc}") from exc

    # Resize large photos to keep memory & upload size bounded
    resized = rgb.copy()
    resized.thumbnail((1600, 1600))
    buf = BytesIO()
    resized.save(buf, format="JPEG", quality=90)
    return rgb, buf.getvalue(), "image/jpeg"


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
    is_generic_name = not clean_stem or bool(_GENERIC_FILENAME_RE.match(stem.strip()))

    brand, sub_range, brand_conf = _detect_brand_and_subrange(clean_stem)

    # Category from filename keywords + optional FashionSigLIP zero-shot hint
    raw_cls = classify_category(clean_stem) if not is_generic_name else "other"
    text_cat: Optional[InspectorCategory] = (
        normalize_inspector_category(raw_cls) if raw_cls != "other" else None
    )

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
    else:
        cat_label = category.replace("_", " ").title()
        prefix = f"{brand} " if brand else ""
        title = f"{prefix}{colour_hint} {cat_label}".strip()
        title_conf = 42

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

    notes_parts = [
        "Offline local fallback used (no Gemini API call)."
        if not fallback_reason
        else f"Local fallback used ({fallback_reason})."
    ]
    if text_cat is not None and vision_cat is not None:
        notes_parts.append(
            f"Filename matched '{text_cat}' and FashionSigLIP visual hint suggested '{vision_cat}'."
        )
    elif vision_cat is not None:
        notes_parts.append(f"Category inferred via local FashionSigLIP image-text match ('{vision_cat}').")
    if size_conf < 50:
        notes_parts.append("No size tag parsed from filename; please confirm size.")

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

    # Size from scraped sizes or URL slug; never infer from user personal stats
    if scraped and scraped.sizes_available:
        est_size = str(scraped.sizes_available[0]).strip()
        size_conf = 52
        size_note = f"Multiple retail sizes found ({', '.join(scraped.sizes_available[:4])}); please select yours."
    else:
        est_size, size_conf = _extract_size_from_text(f"{title} {slug_clean}", category)
        size_note = "No explicit size in listing metadata; please verify."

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

    notes_parts = [
        "Offline/metadata local fallback used."
        if not fallback_reason
        else f"Local fallback used ({fallback_reason})."
    ]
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


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def inspect_garment_image(
    image_bytes: bytes,
    filename: str = "",
    *,
    api_key: Optional[str] = None,
    use_vision_hints: bool = True,
    vision_engine: Optional[FashionSigLIPEngine] = None,
    client: Any = None,
) -> GarmentInspectionResult:
    """Inspect a garment image via Gemini 2.5 Flash, with deterministic local fallback."""
    pil_img, normalized_bytes, mime_type = _prepare_image(image_bytes)
    key = _resolve_api_key(api_key)

    if client is not None or key:
        from google.genai import types

        safe_hint = Path(filename).name if filename else "garment_photo"
        prompt = f"{_IMAGE_PROMPT}\nFilename hint (may be generic): {safe_hint}"
        contents = [
            types.Part.from_bytes(data=normalized_bytes, mime_type=mime_type),
            prompt,
        ]
        try:
            payload = _call_gemini_structured(contents, api_key=key, client=client)
            return _build_result_from_gemini_payload(payload)
        except Exception as exc:
            log.warning("Gemini image inspection failed; using local fallback: %s", exc)
            return _fallback_inspect_image(
                pil_img,
                filename=filename,
                use_vision_hints=use_vision_hints,
                vision_engine=vision_engine,
                fallback_reason=f"Gemini unavailable: {type(exc).__name__}",
            )

    return _fallback_inspect_image(
        pil_img,
        filename=filename,
        use_vision_hints=use_vision_hints,
        vision_engine=vision_engine,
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
) -> GarmentInspectionResult:
    """Inspect a product URL via public metadata + Gemini 2.5 Flash, with offline fallback."""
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
            "- estimated_size: explicit size from URL/title if single-size listing, else conservative standard size if unclear (with low confidence 20-50).\n"
            "- fabric_composition: material composition or likely weave (e.g. '100% Extra-Fine Merino Wool', 'brushed cotton-blend fleece', 'woven polyester').\n"
            "- description: concise 1-sentence garment & fabric summary.\n"
            "- title_confidence, brand_confidence, category_confidence, size_confidence, fabric_confidence: integers 0-100.\n"
            "- reasoning_notes: brief note on metadata cues.\n\n"
            f"Product metadata JSON:\n{json.dumps(meta, ensure_ascii=False)}"
        )
        try:
            payload = _call_gemini_structured([prompt], api_key=key, client=client)
            return _build_result_from_gemini_payload(
                payload,
                price=resolved_scraped.current_price if resolved_scraped else None,
                image_url=resolved_scraped.image_url if resolved_scraped else None,
            )
        except Exception as exc:
            log.warning("Gemini URL inspection failed; using local fallback: %s", exc)
            return _fallback_inspect_url(
                canon,
                scraped=resolved_scraped,
                sources_cfg=cfg,
                fallback_reason=f"Gemini unavailable: {type(exc).__name__}",
            )

    return _fallback_inspect_url(canon, scraped=resolved_scraped, sources_cfg=cfg)
