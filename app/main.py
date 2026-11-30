"""FastAPI + HTMX + Tailwind CSS web application for Wardrobe Scout (Milestone 4).

Run locally on http://127.0.0.1:8420:
    .venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8420
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import uuid
from contextlib import asynccontextmanager
from io import BytesIO
from pathlib import Path
from typing import Any, Optional, Sequence
from urllib.parse import parse_qs, urlparse

import httpx
import numpy as np
import yaml
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from PIL import Image, UnidentifiedImageError
from pydantic import ValidationError
from sqlalchemy import delete, func, select
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, selectinload

from app.ai_inspector import (
    VALID_INSPECTOR_CATEGORIES,
    InspectorCache,
    _fallback_inspect_image,
    enrich_garment_from_details,
    fallback_enrich_garment_fast,
    fallback_inspect_url_fast,
    inspect_garment_image,
    inspect_garment_url,
    is_screenshot_filename,
    resolve_brand_and_subrange,
    resolve_brand_size_guide,
)
from app.config_loader import (
    CONFIG_DIR,
    AppConfig,
    BrandAffinity,
    BrandDiscount,
    ConfigError,
    DiscountsConfig,
    ProfileConfig,
    Source,
    SourcesConfig,
    StudentPortal,
    load_all_configs,
)
from app.database import (
    DEFAULT_DB_PATH,
    FeedbackAction,
    LearnedPreferenceRule,
    LearnedWeights,
    PriceHistory,
    Product,
    UserFeedback,
    WardrobeItem,
    init_db,
    utcnow,
)
from app.fit_engine import (
    FIT_RATING_SCALE,
    FitProfile,
    canonical_brand_display,
    combine_wardrobe_notes,
    deduce_fit_profile,
    deduce_single_garment_measurements,
    detect_brand_from_text,
    fit_feedback_to_rating,
    fit_rating_short_label,
    normalize_brand_key,
    normalize_fit_feedback,
    parse_plain_english_size,
)
from app.ingestor import (
    USER_AGENT,
    Ingestor,
    RuleEngine,
    ScrapedProduct,
    SourceBlocked,
    canonical_url,
    classify_category,
    default_brand,
    detect_gender,
    domain_of,
    extract_fabric,
    extract_products_from_html,
    get_90_day_low,
    get_90_day_lows,
    get_90_day_price_stats,
    get_90_day_price_stats_map,
    ingest_single_product_url,
    is_blocked_domain,
    run_ingestion,
    save_products,
)
from app.scoring_engine import (
    _AFFINITY_DELTA,
    _FIT_CATEGORY_FALLBACK,
    _brand_matches,
    _normalize_size_set,
    _term_matches,
    ContextualFabricProfile,
    ContextualFitNotesProfile,
    ContextualStylingProfile,
    ScoredProduct,
    calculate_effective_price,
    is_size_mismatch,
    load_contextual_fabric_affinities,
    load_fit_note_preferences,
    load_learned_preference_rules,
    load_styling_usage_preferences,
    matching_sizes_for_product,
    predict_vfm_utility,
    record_feedback,
    score_all_products,
    score_product,
    update_rocchio_taste_vector,
)
from app.vision_engine import (
    DEFAULT_ANCHOR_DIR,
    DEFAULT_CACHE_PATH,
    RATING_WEIGHTS,
    EmbeddingCache,
    VisualDupe,
    _file_cache_key,
    bytes_to_embedding,
    compute_visual_similarity,
    cosine_similarity,
    embed_anchor_images,
    embed_product,
    embed_products_batch,
    embedding_to_bytes,
    find_visual_dupes,
    get_positive_taste_centroid,
    get_vision_engine,
    is_effective_visual_anchor,
    sync_benchmark_wardrobe,
)

log = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(dotenv_path=PROJECT_ROOT / ".env", override=False)
TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"
STATIC_DIR = Path(__file__).resolve().parent / "static"
DEFAULT_WISHLIST_DIR = PROJECT_ROOT / "data" / "wishlist_images"
INSPECT_ENDPOINT_TIMEOUT_SECONDS = 45.0

templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

PASS_REASONS: list[tuple[str, str]] = [
    ("too_slim", "Too Slim / Tight"),
    ("too_boxy", "Too Boxy / Oversized"),
    ("wrong_fabric", "Wrong Fabric"),
    ("colour_pattern", "Colour / Pattern"),
    ("big_logo", "Big Logo / Graphic"),
    ("overpriced", "Overpriced"),
    ("already_have_similar", "Already Have Similar"),
    ("not_my_style", "Not My Style"),
]

WARDROBE_CATEGORIES: list[str] = list(VALID_INSPECTOR_CATEGORIES)

VALID_CATEGORIES: list[str] = [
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
    "tshirt",
    "polo",
    "chinos",
    "base_layer",
    "tracksuit",
]

FIT_FEEDBACK_OPTIONS: list[str] = [
    "ideal",
    "ideal_thigh_room",
    "slightly_tight",
    "slightly_loose",
    "too_tight",
    "too_loose",
    "tight_thigh",
    "loose_waist",
    "too_short",
    "too_long",
]


# ---------------------------------------------------------------------------
# App lifecycle & state helpers
# ---------------------------------------------------------------------------
def _ensure_initial_state(
    engine: Engine,
    *,
    config_dir: Path,
    anchor_dir: Path,
    cache_path: Path,
) -> None:
    """Ensure benchmark wardrobe items and initial scores exist without blocking startup."""
    cfg = load_all_configs(config_dir)
    with Session(engine) as session:
        sync_benchmark_wardrobe(session, profile=cfg.profile, anchor_dir=anchor_dir)
        embed_anchor_images(
            session,
            anchor_dir=anchor_dir,
            profile=cfg.profile,
            cache_path=cache_path,
        )
        update_rocchio_taste_vector(
            session,
            anchor_dir=anchor_dir,
            cache_path=cache_path,
        )
        unscored = session.scalars(
            select(Product).where(
                (Product.goodness_score.is_(None)) | (Product.deal_score.is_(None))
            )
        ).all()
        if unscored:
            wardrobe_items = session.scalars(select(WardrobeItem)).all()
            fp = deduce_fit_profile(cfg.profile, wardrobe_items=wardrobe_items)
            lw = session.execute(
                select(LearnedWeights).where(LearnedWeights.name == "default")
            ).scalar_one_or_none()
            centroid = bytes_to_embedding(lw.taste_embedding) if lw and lw.taste_embedding else None
            low_stats = get_90_day_price_stats_map(session)
            fab_aff = load_contextual_fabric_affinities(session)
            fit_note_prefs = load_fit_note_preferences(session)
            styling_prefs = load_styling_usage_preferences(session)
            learned_rules = load_learned_preference_rules(session)
            for prod in unscored:
                stat = low_stats.get(prod.id)
                score_product(
                    prod,
                    session=session,
                    profile=cfg.profile,
                    discounts_cfg=cfg.discounts,
                    sources_cfg=cfg.sources,
                    fit_profile=fp,
                    taste_centroid=centroid,
                    low_90d=stat[0] if stat is not None else None,
                    high_90d=stat[1] if stat is not None else None,
                    price_obs_count=stat[2] if stat is not None else 0,
                    weights=lw,
                    fabric_affinities=fab_aff,
                    fit_note_prefs=fit_note_prefs,
                    styling_prefs=styling_prefs,
                    learned_rules=learned_rules,
                    wardrobe_items=wardrobe_items,
                    persist=True,
                )
        session.commit()


@asynccontextmanager
async def lifespan(app: FastAPI):
    db_path = Path(getattr(app.state, "db_path", DEFAULT_DB_PATH))
    config_dir = Path(getattr(app.state, "config_dir", CONFIG_DIR))
    anchor_dir = Path(getattr(app.state, "anchor_dir", DEFAULT_ANCHOR_DIR))
    cache_path = Path(getattr(app.state, "cache_path", DEFAULT_CACHE_PATH))
    wishlist_dir = Path(getattr(app.state, "wishlist_dir", DEFAULT_WISHLIST_DIR))

    engine = getattr(app.state, "engine", None) or init_db(db_path)
    InspectorCache()
    app.state.engine = engine
    app.state.db_path = db_path
    app.state.config_dir = config_dir
    app.state.anchor_dir = anchor_dir
    app.state.cache_path = cache_path
    app.state.wishlist_dir = wishlist_dir

    _ensure_initial_state(
        engine,
        config_dir=config_dir,
        anchor_dir=anchor_dir,
        cache_path=cache_path,
    )
    yield
    engine.dispose()


app = FastAPI(
    title="Wardrobe Scout",
    description="100% local personal shopping & price-intelligence workbench",
    version="0.4.0",
    lifespan=lifespan,
)
STATIC_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
app.state.db_path = DEFAULT_DB_PATH
app.state.config_dir = CONFIG_DIR
app.state.anchor_dir = DEFAULT_ANCHOR_DIR
app.state.cache_path = DEFAULT_CACHE_PATH
app.state.wishlist_dir = DEFAULT_WISHLIST_DIR
app.state.engine = None


def _get_engine(request: Request) -> Engine:
    engine = getattr(request.app.state, "engine", None)
    if engine is None:
        db_path = Path(getattr(request.app.state, "db_path", DEFAULT_DB_PATH))
        engine = init_db(db_path)
        request.app.state.engine = engine
    return engine


def _get_paths(request: Request) -> tuple[Path, Path, Path]:
    config_dir = Path(getattr(request.app.state, "config_dir", CONFIG_DIR))
    anchor_dir = Path(getattr(request.app.state, "anchor_dir", DEFAULT_ANCHOR_DIR))
    cache_path = Path(getattr(request.app.state, "cache_path", DEFAULT_CACHE_PATH))
    return config_dir, anchor_dir, cache_path


def _get_wishlist_dir(request: Request) -> Path:
    return Path(getattr(request.app.state, "wishlist_dir", DEFAULT_WISHLIST_DIR))


def _parse_optional_float(raw: Optional[str], field_name: str) -> Optional[float]:
    if raw is None:
        return None
    stripped = raw.strip()
    if not stripped:
        return None
    try:
        val = float(stripped)
    except ValueError as exc:
        raise ValueError(f"Invalid number for {field_name}: {raw!r}") from exc
    if val <= 0:
        raise ValueError(f"{field_name} must be positive")
    return val


def get_db(request: Request):
    engine = _get_engine(request)
    session = Session(engine, expire_on_commit=False)
    try:
        yield session
    finally:
        session.close()


# ---------------------------------------------------------------------------
# Domain & formatting helpers
# ---------------------------------------------------------------------------
def _slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_") or "item"


def _get_weights(session: Session) -> LearnedWeights:
    lw = session.execute(
        select(LearnedWeights).where(LearnedWeights.name == "default")
    ).scalar_one_or_none()
    if lw is None:
        lw = LearnedWeights(name="default")
        session.add(lw)
        session.flush()
    return lw


def _parse_target_price(reason: Optional[str]) -> Optional[float]:
    if not reason:
        return None
    m = re.match(r"^target_price:(\d+(?:\.\d+)?)$", reason.strip())
    return round(float(m.group(1)), 2) if m else None


def _feedback_state_map(session: Session) -> dict[int, dict[str, Any]]:
    rows = session.scalars(
        select(UserFeedback).order_by(UserFeedback.created_at, UserFeedback.id)
    ).all()
    owned_pids = {
        pid
        for pid in session.scalars(
            select(WardrobeItem.product_id).where(WardrobeItem.product_id.is_not(None))
        ).all()
        if pid is not None
    }
    state: dict[int, dict[str, Any]] = {}
    for fb in rows:
        entry = state.setdefault(
            fb.product_id,
            {
                "is_saved": False,
                "is_owned": fb.product_id in owned_pids,
                "target_price": None,
                "last_action": None,
                "pass_reason": None,
            },
        )
        if fb.action == FeedbackAction.SAVE:
            entry["is_saved"] = True
            entry["last_action"] = "save"
            entry["pass_reason"] = None
            tp = _parse_target_price(fb.reason)
            if tp is not None:
                entry["target_price"] = tp
        elif fb.action == FeedbackAction.OWNED:
            entry["is_owned"] = True
            entry["last_action"] = "owned"
            entry["pass_reason"] = None
        elif fb.action == FeedbackAction.PASS:
            entry["last_action"] = "pass"
            entry["pass_reason"] = fb.reason or "other"

    for pid in owned_pids:
        if pid not in state:
            state[pid] = {
                "is_saved": False,
                "is_owned": True,
                "target_price": None,
                "last_action": "owned",
                "pass_reason": None,
            }
    return state


_ALPHA_SIZE_TOKENS = frozenset({"XS", "S", "M", "L", "XL", "XXL", "XXXL", "2XL", "3XL", "4XL", "5XL"})
_ONE_SIZE_TOKENS = frozenset({"ONESIZE", "OS", "DEFAULTTITLE", "ONE", "FREE"})

_COLOUR_TOKENS: frozenset[str] = frozenset(
    {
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
        "sand",
        "cream",
        "ecru",
        "ivory",
        "brown",
        "tan",
        "camel",
        "charcoal",
        "slate",
        "silver",
        "gold",
        "yellow",
        "orange",
        "pink",
        "purple",
        "burgundy",
        "maroon",
        "wine",
        "teal",
        "turquoise",
        "mint",
        "sage",
        "forest",
        "cobalt",
        "indigo",
        "denim",
        "sky",
        "coral",
        "rust",
        "ochre",
        "plum",
        "lilac",
        "taupe",
        "espresso",
        "oat",
        "oatmeal",
        "chalk",
        "bone",
        "ash",
        "smoke",
        "graphite",
        "onyx",
        "obsidian",
        "pebble",
        "fog",
        "frost",
        "midnight",
        "ink",
        "steel",
        "zinc",
        "copper",
        "bronze",
        "berry",
        "crimson",
        "emerald",
        "jade",
        "lime",
        "mustard",
        "peach",
        "rose",
        "blush",
        "violet",
        "lavender",
        "caviar",
        "papaya",
        "gunmetal",
        "night",
        "surf",
        "web",
        "multi",
        "camo",
        "print",
        "marl",
        "heather",
        "washed",
        "light",
        "dark",
        "pale",
        "deep",
        "bright",
        "muted",
        "soft",
        "warm",
        "cool",
        "metallic",
        "off",
        "pure",
        "jet",
        "core",
        "true",
        "raw",
        "faded",
    }
)
_COLOUR_MODIFIER_ONLY = frozenset(
    {"light", "dark", "pale", "deep", "bright", "muted", "soft", "warm", "cool", "off", "pure", "jet", "core", "true", "raw", "faded", "washed", "marl", "heather", "metallic", "the", "and", "with"}
)
_TRAILING_COLOUR_RE = re.compile(r"\s*[-–—|/]\s*([A-Za-z0-9 &/]+)$")
_PAREN_COLOUR_RE = re.compile(r"\s*\(([A-Za-z0-9 &/]+)\)$")


def _is_colour_phrase(phrase: str) -> bool:
    words = [w.lower() for w in re.split(r"[\s/&]+", phrase.strip()) if w and w.lower() not in {"&", "and"}]
    if not words or len(words) > 5:
        return False
    has_primary_colour = any(w in _COLOUR_TOKENS and w not in _COLOUR_MODIFIER_ONLY for w in words)
    if not has_primary_colour:
        return False
    return all(w in _COLOUR_TOKENS or w in _COLOUR_MODIFIER_ONLY for w in words)


def _split_base_title_and_colour(title: str) -> tuple[str, Optional[str]]:
    clean = (title or "").strip()
    if not clean:
        return "", None
    for pat in (_TRAILING_COLOUR_RE, _PAREN_COLOUR_RE):
        m = pat.search(clean)
        if m:
            candidate = m.group(1).strip()
            if _is_colour_phrase(candidate):
                base = clean[: m.start()].strip(" -–—|/")
                if base:
                    return base, candidate
    return clean, None


def _colour_from_url(url: str) -> Optional[str]:
    if not url:
        return None
    parsed = urlparse(url)
    qs = parse_qs(parsed.query)
    for key in ("colour", "color"):
        vals = qs.get(key)
        if vals and vals[0].strip():
            return vals[0].replace("-", " ").replace("_", " ").strip().title()
    slug = parsed.path.rstrip("/").split("/")[-1].lower()
    if not slug:
        return None
    tokens = [t for t in re.split(r"[-_]+", slug) if t]
    # Scan from right to left for contiguous colour tokens (ignoring season/SKU codes like aw26/ss25)
    found: list[str] = []
    for tok in reversed(tokens):
        if tok in _COLOUR_TOKENS and tok not in _COLOUR_MODIFIER_ONLY:
            found.append(tok)
        elif found and tok in _COLOUR_MODIFIER_ONLY:
            found.append(tok)
        elif found:
            break
    if found:
        return " ".join(reversed(found)).title()
    return None


def _colourway_group_key(product: Product) -> tuple[str, str]:
    norm_brand = re.sub(r"\s+", " ", (product.brand or product.source_name or "").strip().lower())
    base_title, _ = _split_base_title_and_colour(product.title or "")
    norm_title = base_title.replace("’", "'").replace("‘", "'").lower()
    norm_base = re.sub(r"\s+", " ", re.sub(r"[^\w\s']", " ", norm_title)).strip()
    return norm_brand, norm_base


_URL_IN_TEXT_RE = re.compile(r"https?://[^\s<>\"')]+", re.I)


def _normalize_match_url(raw: Optional[str]) -> str:
    clean = (raw or "").strip()
    if not clean:
        return ""
    try:
        canon = canonical_url(clean)
    except Exception:
        canon = clean
    parsed = urlparse(canon)
    host = parsed.netloc.lower()
    if host.startswith("www."):
        host = host[4:]
    path = parsed.path.rstrip("/").lower()
    if parsed.scheme and host:
        return f"{host}{path}"
    return canon.lower().rstrip("/")


def _normalize_identity_text(raw: Optional[str]) -> str:
    s = (raw or "").replace("’", "'").replace("‘", "'").strip().lower()
    s = re.sub(r"[^\w\s']", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _wardrobe_owned_lookup(
    wardrobe_items: Sequence[WardrobeItem],
) -> tuple[set[int], set[str], set[tuple[str, str]]]:
    owned_pids: set[int] = set()
    owned_urls: set[str] = set()
    owned_brand_titles: set[tuple[str, str]] = set()
    for wi in wardrobe_items:
        if wi.product_id is not None:
            owned_pids.add(int(wi.product_id))
        if wi.product is not None and wi.product.url:
            norm_u = _normalize_match_url(wi.product.url)
            if norm_u:
                owned_urls.add(norm_u)
        for text_field in (wi.notes, wi.user_notes):
            if text_field:
                for m in _URL_IN_TEXT_RE.finditer(text_field):
                    norm_u = _normalize_match_url(m.group(0))
                    if norm_u:
                        owned_urls.add(norm_u)
        nb = _normalize_identity_text(wi.brand)
        nt = _normalize_identity_text(wi.name)
        if nb and nt and nb not in {"unknown", "unknown brand"}:
            owned_brand_titles.add((nb, nt))
    return owned_pids, owned_urls, owned_brand_titles


def _is_size_mismatch(product: Product, fit_profile: FitProfile) -> bool:
    return is_size_mismatch(product, fit_profile)


def _matching_sizes_for_product(product: Product, fit_profile: FitProfile) -> list[str]:
    return matching_sizes_for_product(product, fit_profile)


def _build_deal_card(
    product: Product,
    scored: ScoredProduct,
    fb_state: dict[str, Any],
    low_90d: Optional[float],
    fit_profile: FitProfile,
) -> dict[str, Any]:
    cat = (product.category or "").lower()
    is_off_season = (
        "Off-Season Steal" in scored.badges
        or "Warm / Loungewear Only" in scored.badges
        or cat in {"outerwear", "knitwear_top"}
    )
    is_saved = bool(fb_state.get("is_saved"))
    is_owned = bool(fb_state.get("is_owned"))
    last_action = fb_state.get("last_action")
    is_hidden = is_owned or is_saved or (last_action == "pass")
    return {
        "product": product,
        "scored": scored,
        "pb": scored.price_breakdown,
        "badges": scored.badges,
        "subscores": scored.subscores,
        "bucket": scored.bucket,
        "vfm_utility": scored.vfm_utility,
        "match_reason": scored.match_reason,
        "low_90d": low_90d,
        "is_saved": is_saved,
        "is_owned": is_owned,
        "last_action": last_action,
        "pass_reason": fb_state.get("pass_reason"),
        "target_price": fb_state.get("target_price"),
        "is_hidden": is_hidden,
        "matching_sizes": _matching_sizes_for_product(product, fit_profile),
        "is_off_season": is_off_season,
        "is_oos": not bool(product.in_stock),
        "is_size_mismatch": _is_size_mismatch(product, fit_profile),
        "sibling_colourways": [],
    }


def _deal_sort_key(card: dict[str, Any], sort_norm: str) -> tuple[Any, ...]:
    if sort_norm == "goodness":
        return (-card["scored"].goodness_score, -card["scored"].deal_score, card["product"].id or 0)
    if sort_norm == "deal":
        return (-card["scored"].deal_score, -card["scored"].goodness_score, card["product"].id or 0)
    if sort_norm == "price_asc":
        return (card["pb"].effective_price, -card["vfm_utility"], card["product"].id or 0)
    return (-card["vfm_utility"], -card["scored"].goodness_score, -card["scored"].deal_score, card["product"].id or 0)


def _group_colourway_cards(cards: list[dict[str, Any]], sort_norm: str) -> list[dict[str, Any]]:
    # Prefer in-stock items as primary cards, then rank by the active sort order.
    ordered = sorted(
        cards,
        key=lambda c: (0 if not c["is_oos"] else 1, *_deal_sort_key(c, sort_norm)),
    )
    groups: dict[tuple[str, str], dict[str, Any]] = {}
    primaries: list[dict[str, Any]] = []
    for card in ordered:
        prod = card["product"]
        key = _colourway_group_key(prod)
        if not key[1] or key not in groups:
            card["sibling_colourways"] = []
            groups[key] = card
            primaries.append(card)
            continue
        primary = groups[key]
        _, suffix_colour = _split_base_title_and_colour(prod.title or "")
        colour_label = (
            suffix_colour
            or _colour_from_url(prod.url or "")
            or f"Colourway {len(primary['sibling_colourways']) + 2}"
        )
        primary["sibling_colourways"].append(
            {
                "product_id": prod.id,
                "title": prod.title,
                "colour": colour_label,
                "url": prod.url,
                "effective_price": card["pb"].effective_price,
                "sticker_price": card["pb"].sticker_price,
                "in_stock": bool(prod.in_stock),
            }
        )
    primaries.sort(key=lambda c: _deal_sort_key(c, sort_norm))
    return primaries


def _build_sparkline_svg(
    history: Sequence[PriceHistory],
    low_90d: Optional[float],
    target_price: Optional[float],
    current_price: Optional[float],
) -> dict[str, Any]:
    width = 240.0
    height = 64.0
    pad_x = 10.0
    pad_y = 8.0

    prices = [float(h.price) for h in sorted(history, key=lambda r: r.scraped_at) if h.price is not None]
    if not prices and current_price is not None:
        prices = [float(current_price)]
    if not prices:
        prices = [0.0]

    ref_vals = list(prices)
    if low_90d is not None:
        ref_vals.append(float(low_90d))
    if target_price is not None:
        ref_vals.append(float(target_price))

    min_v = min(ref_vals)
    max_v = max(ref_vals)
    if abs(max_v - min_v) < 1e-6:
        min_v = max(0.0, min_v - 2.0)
        max_v = max_v + 2.0

    def to_y(val: float) -> float:
        norm = (val - min_v) / (max_v - min_v)
        return round(height - pad_y - norm * (height - 2.0 * pad_y), 1)

    if len(prices) == 1:
        y = to_y(prices[0])
        coords = [(pad_x, y), (width - pad_x, y)]
    else:
        span = width - 2.0 * pad_x
        coords = [
            (round(pad_x + (idx / (len(prices) - 1)) * span, 1), to_y(val))
            for idx, val in enumerate(prices)
        ]

    points_str = " ".join(f"{x},{y}" for x, y in coords)
    base_y = round(height - pad_y, 1)
    area_str = f"{coords[0][0]},{base_y} {points_str} {coords[-1][0]},{base_y}"

    return {
        "width": int(width),
        "height": int(height),
        "points": points_str,
        "area_points": area_str,
        "last_x": coords[-1][0],
        "last_y": coords[-1][1],
        "low_y": to_y(low_90d) if low_90d is not None else None,
        "target_y": to_y(target_price) if target_price is not None else None,
        "min_price": round(min(prices), 2),
        "max_price": round(max(prices), 2),
        "point_count": len(history),
    }


def _nav_context(
    active_tab: str,
    weights: LearnedWeights,
    cfg: AppConfig,
) -> dict[str, Any]:
    return {
        "active_tab": active_tab,
        "weights": weights,
        "user_name": cfg.profile.user.name,
        "pass_reasons": PASS_REASONS,
    }


def _deduce_fit_profile_for_session(session: Session, profile: ProfileConfig) -> FitProfile:
    wardrobe_items = session.scalars(select(WardrobeItem).order_by(WardrobeItem.id.asc())).all()
    return deduce_fit_profile(profile, wardrobe_items=wardrobe_items)


def _score_single_card(
    session: Session,
    product: Product,
    cfg: AppConfig,
    weights: LearnedWeights,
    fit_profile: Optional[FitProfile] = None,
    fabric_affinities: Optional[ContextualFabricProfile] = None,
    fit_note_prefs: Optional[ContextualFitNotesProfile] = None,
    styling_prefs: Optional[ContextualStylingProfile] = None,
    learned_rules: Optional[Sequence[LearnedPreferenceRule]] = None,
    wardrobe_items: Optional[Sequence[WardrobeItem]] = None,
) -> dict[str, Any]:
    w_items = wardrobe_items if wardrobe_items is not None else session.scalars(select(WardrobeItem)).all()
    fp = fit_profile or deduce_fit_profile(cfg.profile, wardrobe_items=w_items)
    centroid = bytes_to_embedding(weights.taste_embedding)
    low_90d, high_90d, obs_cnt = get_90_day_price_stats(session, product.id)
    fab_aff = fabric_affinities or load_contextual_fabric_affinities(session)
    fit_prefs = fit_note_prefs or load_fit_note_preferences(session)
    style_prefs = styling_prefs or load_styling_usage_preferences(session)
    rules = learned_rules if learned_rules is not None else load_learned_preference_rules(session)
    scored = score_product(
        product,
        session=session,
        profile=cfg.profile,
        discounts_cfg=cfg.discounts,
        sources_cfg=cfg.sources,
        fit_profile=fp,
        taste_centroid=centroid,
        low_90d=low_90d,
        high_90d=high_90d,
        price_obs_count=obs_cnt,
        weights=weights,
        fabric_affinities=fab_aff,
        fit_note_prefs=fit_prefs,
        styling_prefs=style_prefs,
        learned_rules=rules,
        wardrobe_items=w_items,
        persist=True,
    )
    fb_map = _feedback_state_map(session)
    return _build_deal_card(product, scored, fb_map.get(product.id, {}), low_90d, fp)


def _anchor_image_url(
    image_path: Optional[str],
    anchor_dir: Path = DEFAULT_ANCHOR_DIR,
) -> Optional[str]:
    if not image_path:
        return None
    name = Path(image_path).name
    if not name:
        return None
    candidate = Path(anchor_dir) / name
    return f"/anchor-images/{name}" if candidate.is_file() else None


def _unlink_anchor_file(image_path: Optional[str], anchor_dir: Path) -> bool:
    if not image_path:
        return False
    base = anchor_dir.resolve()
    candidate = (base / Path(image_path).name).resolve()
    if candidate.parent == base and candidate.is_file():
        candidate.unlink()
        return True
    return False


def _update_profile_benchmark(
    config_dir: Path,
    name: str,
    *,
    new_name: Optional[str] = None,
    category: Optional[str] = None,
    size_label: Optional[str] = None,
    fit_feedback: Optional[str] = None,
    remove: bool = False,
    visual_anchor: Optional[bool] = None,
) -> ProfileConfig:
    path = config_dir / "profile.yaml"
    cfg = load_all_configs(config_dir)
    data = cfg.profile.model_dump(mode="json")
    benchmarks = data.get("benchmark_garments", [])
    idx = next(
        (i for i, g in enumerate(benchmarks) if g.get("name", "").lower() == name.lower()),
        None,
    )
    if idx is None:
        return cfg.profile
    if remove:
        if len(benchmarks) <= 1:
            raise ValueError("At least one benchmark garment must remain in profile.yaml")
        benchmarks.pop(idx)
    else:
        if new_name is not None:
            benchmarks[idx]["name"] = new_name.strip()
        if category is not None:
            benchmarks[idx]["category"] = category.strip()
        if size_label is not None:
            benchmarks[idx]["size_label"] = size_label.strip()
        if fit_feedback is not None:
            benchmarks[idx]["fit_feedback"] = fit_feedback.strip()
        if visual_anchor is not None:
            benchmarks[idx]["visual_anchor"] = bool(visual_anchor)
    validated = ProfileConfig.model_validate(data)
    _write_yaml_text(path, validated.model_dump(mode="json", exclude_none=True))
    return validated


def _rescore_products_for_wardrobe(
    session: Session,
    cfg: AppConfig,
    *,
    fit_profile: Optional[FitProfile] = None,
) -> None:
    products = session.scalars(select(Product).order_by(Product.id)).all()
    if not products:
        return
    wardrobe_items = session.scalars(select(WardrobeItem).order_by(WardrobeItem.id.asc())).all()
    fp = fit_profile or deduce_fit_profile(cfg.profile, wardrobe_items=wardrobe_items)
    lw = _get_weights(session)
    centroid = bytes_to_embedding(lw.taste_embedding)
    stats_map = get_90_day_price_stats_map(session)
    fab_aff = load_contextual_fabric_affinities(session)
    fit_prefs = load_fit_note_preferences(session)
    styling_prefs = load_styling_usage_preferences(session)
    learned_rules = load_learned_preference_rules(session)
    for prod in products:
        stat = stats_map.get(prod.id)
        score_product(
            prod,
            session=session,
            profile=cfg.profile,
            discounts_cfg=cfg.discounts,
            sources_cfg=cfg.sources,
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


def _resolve_fit_rating_and_feedback(
    fit_rating: Optional[int],
    fit_feedback: Optional[str],
) -> tuple[int, str]:
    if fit_rating is not None:
        if not (1 <= int(fit_rating) <= 5):
            raise HTTPException(status_code=422, detail="fit_rating must be between 1 and 5")
        rating_val = int(fit_rating)
        return rating_val, normalize_fit_feedback(rating_val)
    if fit_feedback is not None and fit_feedback.strip():
        fb = normalize_fit_feedback(fit_feedback)
        return fit_feedback_to_rating(fb), fb
    return 5, "ideal"


def _save_wardrobe_photo(raw: bytes, clean_name: str, anchor_dir: Path) -> tuple[str, str]:
    try:
        with Image.open(BytesIO(raw)) as im:
            rgb = im.convert("RGB")
    except (OSError, UnidentifiedImageError) as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image file: {exc}") from exc

    anchor_dir.mkdir(parents=True, exist_ok=True)
    slug = _slugify(clean_name)
    dest = anchor_dir / f"user_{slug}.png"
    counter = 2
    while dest.exists():
        dest = anchor_dir / f"user_{slug}_{counter}.png"
        counter += 1
    rgb.save(dest, format="PNG")
    try:
        rel_path = str(dest.resolve().relative_to(PROJECT_ROOT.resolve()))
    except ValueError:
        rel_path = str(dest.resolve())
    return rel_path, dest.name


def _recompute_wardrobe_taste(
    session: Session,
    *,
    profile: ProfileConfig,
    anchor_dir: Path,
    cache_path: Path,
) -> None:
    vis = get_vision_engine()
    embed_anchor_images(
        session,
        anchor_dir=anchor_dir,
        profile=profile,
        cache_path=cache_path,
        engine=vis,
    )
    get_positive_taste_centroid(
        session,
        recompute=True,
        anchor_dir=anchor_dir,
        cache_path=cache_path,
        profile=profile,
        engine=vis,
    )
    update_rocchio_taste_vector(
        session,
        anchor_dir=anchor_dir,
        cache_path=cache_path,
        profile=profile,
        vision_engine=vis,
    )


def _read_yaml_text(path: Path) -> str:
    return path.read_text(encoding="utf-8") if path.is_file() else ""


def _write_yaml_text(path: Path, data: dict[str, Any]) -> str:
    dumped = yaml.safe_dump(data, sort_keys=False, allow_unicode=True)
    path.write_text(dumped, encoding="utf-8")
    return dumped


def _split_csv(raw: str) -> list[str]:
    return [part.strip() for part in re.split(r"[,\n]+", raw or "") if part.strip()]


# ---------------------------------------------------------------------------
# Tab 1: Daily Deals & Sync
# ---------------------------------------------------------------------------
@app.get("/", response_class=HTMLResponse)
@app.get("/deals", response_class=HTMLResponse)
def deals_page(
    request: Request,
    bucket: str = Query("all"),
    sort: str = Query("vfm"),
    q: str = Query(""),
    category: str = Query(""),
    include_oos: str = Query(""),
    include_hidden: str = Query(""),
    partial: str = Query(""),
    session: Session = Depends(get_db),
):
    config_dir, _, _ = _get_paths(request)
    cfg = load_all_configs(config_dir)
    wardrobe_items = session.scalars(
        select(WardrobeItem)
        .options(selectinload(WardrobeItem.product))
        .order_by(WardrobeItem.id.asc())
    ).all()
    fp = deduce_fit_profile(cfg.profile, wardrobe_items=wardrobe_items)
    owned_pids, owned_urls, owned_brand_titles = _wardrobe_owned_lookup(wardrobe_items)
    weights = _get_weights(session)
    centroid = bytes_to_embedding(weights.taste_embedding)
    stats_map = get_90_day_price_stats_map(session)
    fb_map = _feedback_state_map(session)
    fab_aff = load_contextual_fabric_affinities(session)
    fit_prefs = load_fit_note_preferences(session)
    styling_prefs = load_styling_usage_preferences(session)
    learned_rules = load_learned_preference_rules(session)

    include_oos_flag = include_oos.strip().lower() in {"1", "true", "yes", "on"}
    include_hidden_flag = include_hidden.strip().lower() in {"1", "true", "yes", "on"}
    sort_norm = sort.strip().lower()
    if sort_norm not in {"vfm", "goodness", "deal", "price_asc"}:
        sort_norm = "vfm"

    products = session.scalars(select(Product).order_by(Product.id)).all()
    eligible_cards: list[dict[str, Any]] = []
    available_categories: set[str] = set()

    for prod in products:
        if prod.category:
            available_categories.add(prod.category)
        stat = stats_map.get(prod.id)
        low_90d = stat[0] if stat is not None else None
        high_90d = stat[1] if stat is not None else None
        obs_cnt = stat[2] if stat is not None else 0
        scored = score_product(
            prod,
            session=session,
            profile=cfg.profile,
            discounts_cfg=cfg.discounts,
            sources_cfg=cfg.sources,
            fit_profile=fp,
            taste_centroid=centroid,
            low_90d=low_90d,
            high_90d=high_90d,
            price_obs_count=obs_cnt,
            weights=weights,
            fabric_affinities=fab_aff,
            fit_note_prefs=fit_prefs,
            styling_prefs=styling_prefs,
            learned_rules=learned_rules,
            wardrobe_items=wardrobe_items,
            persist=False,
        )
        fb_state = dict(fb_map.get(prod.id, {}))
        prod_norm_url = _normalize_match_url(prod.url)
        prod_brand_title = (
            _normalize_identity_text(prod.brand),
            _normalize_identity_text(prod.title),
        )
        if (
            prod.id in owned_pids
            or (prod_norm_url and prod_norm_url in owned_urls)
            or (
                prod_brand_title[0]
                and prod_brand_title[1]
                and prod_brand_title in owned_brand_titles
            )
        ):
            fb_state["is_owned"] = True
            if not fb_state.get("last_action"):
                fb_state["last_action"] = "owned"
        card = _build_deal_card(prod, scored, fb_state, low_90d, fp)
        if not include_oos_flag and (card["is_oos"] or card["is_size_mismatch"]):
            continue
        if not include_hidden_flag and card["is_hidden"]:
            continue
        eligible_cards.append(card)

    all_cards = _group_colourway_cards(eligible_cards, sort_norm)

    counts = {
        "all": len(all_cards),
        "unicorns": sum(1 for c in all_cards if c["bucket"] == "Unicorn"),
        "grails": sum(1 for c in all_cards if c["bucket"] == "Grail"),
        "steals": sum(1 for c in all_cards if c["bucket"] == "Steal"),
        "off_season": sum(1 for c in all_cards if c["is_off_season"]),
    }

    bucket_norm = bucket.strip().lower().replace("-", "_")
    if bucket_norm in {"unicorn", "unicorns"}:
        bucket_norm = "unicorns"
        filtered = [c for c in all_cards if c["bucket"] == "Unicorn"]
    elif bucket_norm in {"grail", "grails"}:
        bucket_norm = "grails"
        filtered = [c for c in all_cards if c["bucket"] == "Grail"]
    elif bucket_norm in {"steal", "steals"}:
        bucket_norm = "steals"
        filtered = [c for c in all_cards if c["bucket"] == "Steal"]
    elif bucket_norm in {"off_season", "offseason"}:
        bucket_norm = "off_season"
        filtered = [c for c in all_cards if c["is_off_season"]]
    else:
        bucket_norm = "all"
        filtered = list(all_cards)

    q_norm = q.strip().lower()
    if q_norm:
        filtered = [
            c
            for c in filtered
            if q_norm in (c["product"].title or "").lower()
            or q_norm in (c["product"].brand or "").lower()
            or q_norm in (c["product"].fabric or "").lower()
            or q_norm in (c["product"].source_name or "").lower()
            or q_norm in (c["product"].category or "").lower()
            or any(
                q_norm in (sib.get("title") or "").lower()
                or q_norm in (sib.get("colour") or "").lower()
                for sib in c.get("sibling_colourways", [])
            )
        ]

    cat_norm = category.strip().lower()
    if cat_norm:
        filtered = [
            c for c in filtered if (c["product"].category or "").lower() == cat_norm
        ]

    filtered.sort(key=lambda c: _deal_sort_key(c, sort_norm))

    ctx = {
        **_nav_context("deals", weights, cfg),
        "cards": filtered,
        "counts": counts,
        "bucket": bucket_norm,
        "sort": sort_norm,
        "q": q,
        "category": cat_norm,
        "include_oos": include_oos_flag,
        "include_hidden": include_hidden_flag,
        "categories": sorted(available_categories),
    }
    if partial == "grid" or (request.headers.get("HX-Request") == "true" and partial == "grid"):
        return templates.TemplateResponse(
            request=request,
            name="partials/deals_grid.html",
            context=ctx,
        )
    return templates.TemplateResponse(request=request, name="deals.html", context=ctx)


@app.get("/design-system", response_class=HTMLResponse)
def design_system_specimen(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="design_system.html",
        context={"request": request},
    )


@app.post("/api/sync", response_class=HTMLResponse)
async def sync_and_rescore(
    request: Request,
    scrape: bool = Form(False),
    session: Session = Depends(get_db),
):
    config_dir, anchor_dir, cache_path = _get_paths(request)
    cfg = load_all_configs(config_dir)
    engine = _get_engine(request)

    ingest_summary = None
    if scrape:
        results = await run_ingestion(
            sources_cfg=cfg.sources,
            engine=engine,
            max_shopify_pages=1,
            max_products_per_source=60,
            detail_fabric_limit=20,
        )
        ok_count = sum(1 for r in results if r.status == "ok")
        saved_count = sum(r.saved for r in results)
        ingest_summary = f"Scraped {ok_count}/{len(results)} sources (+{saved_count} observations)."

    sync_benchmark_wardrobe(session, profile=cfg.profile, anchor_dir=anchor_dir)
    embed_anchor_images(
        session,
        anchor_dir=anchor_dir,
        profile=cfg.profile,
        cache_path=cache_path,
    )
    update_rocchio_taste_vector(
        session,
        anchor_dir=anchor_dir,
        cache_path=cache_path,
    )
    scored = score_all_products(
        session,
        embed_missing=bool(scrape),
        anchor_dir=anchor_dir,
        cache_path=cache_path,
    )
    session.commit()

    weights = _get_weights(session)
    bucket_counts = {
        "unicorns": sum(1 for sp in scored if sp.bucket == "Unicorn"),
        "grails": sum(1 for sp in scored if sp.bucket == "Grail"),
        "steals": sum(1 for sp in scored if sp.bucket == "Steal"),
    }
    resp = templates.TemplateResponse(
        request=request,
        name="partials/sync_banner.html",
        context={
            "total_scored": len(scored),
            "bucket_counts": bucket_counts,
            "weights": weights,
            "ingest_summary": ingest_summary,
            "oob_weights": True,
        },
    )
    resp.headers["HX-Trigger"] = "dealsUpdated"
    return resp


# ---------------------------------------------------------------------------
# HTMX Card Feedback & Visual Dupe Modal
# ---------------------------------------------------------------------------
@app.post("/api/feedback/{product_id}", response_class=HTMLResponse)
def post_feedback(
    request: Request,
    product_id: int,
    action: str = Form(...),
    reason: Optional[str] = Form(None),
    reason_text: Optional[str] = Form(None),
    dismiss: str = Form(""),
    include_hidden: str = Form(""),
    session: Session = Depends(get_db),
):
    config_dir, anchor_dir, cache_path = _get_paths(request)
    product = session.get(Product, product_id)
    if product is None:
        raise HTTPException(status_code=404, detail=f"Product {product_id} not found")

    try:
        fb_action = FeedbackAction(action.strip().lower())
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"Invalid action: {action}") from exc

    cfg = load_all_configs(config_dir)
    weights = record_feedback(
        session,
        product_id=product_id,
        action=fb_action,
        reason=reason,
        reason_text=reason_text,
        profile=cfg.profile,
        discounts_cfg=cfg.discounts,
        sources_cfg=cfg.sources,
        anchor_dir=anchor_dir,
        cache_path=cache_path,
        rescore_products=True,
    )
    session.commit()

    dismiss_flag = dismiss.strip().lower() in {"1", "true", "yes", "on"}
    include_hidden_flag = include_hidden.strip().lower() in {"1", "true", "yes", "on"}

    if fb_action == FeedbackAction.PASS and dismiss_flag and not include_hidden_flag:
        return templates.TemplateResponse(
            request=request,
            name="partials/deal_card_dismissed.html",
            context={
                "product": product,
                "weights": weights,
                "pass_label": (reason_text or reason or "Passed").strip(),
                "oob_weights": True,
            },
        )

    card = _score_single_card(session, product, cfg, weights)
    session.commit()

    return templates.TemplateResponse(
        request=request,
        name="partials/card_actions.html",
        context={
            "card": card,
            "weights": weights,
            "pass_reasons": PASS_REASONS,
            "include_hidden": include_hidden_flag,
            "oob_weights": True,
        },
    )


@app.get("/api/dupes/{product_id}", response_class=HTMLResponse)
def get_visual_dupes(
    request: Request,
    product_id: int,
    max_price: Optional[float] = Query(None),
    session: Session = Depends(get_db),
):
    config_dir, _, cache_path = _get_paths(request)
    cfg = load_all_configs(config_dir)
    target = session.get(Product, product_id)
    if target is None:
        raise HTTPException(status_code=404, detail=f"Product {product_id} not found")

    pb = calculate_effective_price(
        sticker_price=float(target.current_price or 0.0),
        rrp=target.rrp,
        brand=target.brand,
        source_name=target.source_name,
        discounts_cfg=cfg.discounts,
    )

    session.add(
        UserFeedback(
            product_id=target.id,
            action=FeedbackAction.FIND_DUPE,
            goodness_at_time=target.goodness_score,
            deal_at_time=target.deal_score,
            price_at_time=pb.effective_price,
        )
    )
    effective_budget = (
        max_price
        if max_price is not None
        else (pb.effective_price if pb.effective_price > 0 else 150.0)
    )
    dupes = find_visual_dupes(
        target_product_id=product_id,
        max_price=effective_budget,
        top_k=6,
        session=session,
        sources_cfg=cfg.sources,
        discounts_cfg=cfg.discounts,
        cache_path=cache_path,
    )
    session.commit()

    return templates.TemplateResponse(
        request=request,
        name="partials/dupe_modal.html",
        context={
            "target": target,
            "target_pb": pb,
            "dupes": dupes,
            "max_price": effective_budget,
        },
    )


# ---------------------------------------------------------------------------
# AI Garment Inspector Endpoints (Stage 2)
# ---------------------------------------------------------------------------
@app.post("/api/inspect/image")
async def api_inspect_image(
    file: UploadFile = File(...),
    bypass_cache: bool = Form(False),
):
    del bypass_cache
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Empty image upload")
    try:
        result = await asyncio.wait_for(
            asyncio.to_thread(
                inspect_garment_image,
                raw,
                file.filename or "",
            ),
            timeout=INSPECT_ENDPOINT_TIMEOUT_SECONDS,
        )
    except asyncio.TimeoutError:
        log.warning(
            "Image inspection timed out after %ss; falling back to local FashionSigLIP classifier",
            INSPECT_ENDPOINT_TIMEOUT_SECONDS,
        )
        try:
            result = await asyncio.to_thread(
                _fallback_inspect_image,
                raw,
                file.filename or "",
                use_vision_hints=True,
                fallback_reason=(
                    f"AI inspection timed out after {INSPECT_ENDPOINT_TIMEOUT_SECONDS:g}s"
                    " — used local classifier"
                ),
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return JSONResponse(result.to_api_dict())


@app.post("/api/inspect/url")
async def api_inspect_url(
    request: Request,
    url: Optional[str] = Form(None),
    bypass_cache: bool = Form(False),
):
    del bypass_cache
    raw_url = (url or "").strip()
    if "application/json" in request.headers.get("content-type", "").lower():
        try:
            body = await request.json()
            if isinstance(body, dict):
                if not raw_url:
                    raw_url = str(body.get("url") or "").strip()
        except Exception:
            if not raw_url:
                raw_url = ""

    parsed = urlparse(raw_url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise HTTPException(status_code=400, detail="Please enter a valid http/https product URL.")

    config_dir, _, _ = _get_paths(request)
    cfg = load_all_configs(config_dir)
    if is_blocked_domain(raw_url, cfg.sources.blocked_domains):
        raise HTTPException(
            status_code=422,
            detail=f"Domain '{domain_of(raw_url)}' is in blocked_domains.",
        )

    async def _run_url_inspection():
        scraped: Optional[ScrapedProduct] = None
        scrape_timeout = min(6.0, INSPECT_ENDPOINT_TIMEOUT_SECONDS / 2.0)
        try:
            scraped = await asyncio.wait_for(
                ingest_single_product_url(raw_url, cfg.sources, allow_crawl4ai=True),
                timeout=scrape_timeout,
            )
        except TimeoutError:
            log.warning(
                "URL metadata scrape timed out after %ss; continuing with URL fallback",
                scrape_timeout,
            )
            scraped = None

        return await asyncio.to_thread(
            inspect_garment_url,
            raw_url,
            sources_cfg=cfg.sources,
            scraped=scraped,
            fetch_page=False,
        )

    try:
        result = await asyncio.wait_for(
            _run_url_inspection(),
            timeout=INSPECT_ENDPOINT_TIMEOUT_SECONDS,
        )
    except TimeoutError:
        log.warning(
            "URL inspection timed out after %ss; returning fast local fallback",
            INSPECT_ENDPOINT_TIMEOUT_SECONDS,
        )
        result = fallback_inspect_url_fast(
            raw_url,
            sources_cfg=cfg.sources,
            fallback_reason=(
                f"AI inspection timed out after {INSPECT_ENDPOINT_TIMEOUT_SECONDS:g}s"
                " — used local classifier"
            ),
        )
    except SourceBlocked as exc:
        raise HTTPException(status_code=422, detail=f"Blocked domain: {exc}") from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return JSONResponse(result.to_api_dict())


@app.get("/api/size-guide")
async def api_size_guide(
    brand: str = Query(""),
    category: str = Query(""),
    size_label: str = Query(""),
    allow_remote: bool = Query(False),
):
    raw_brand = brand.strip()
    raw_cat = category.strip()
    raw_size = size_label.strip()
    plain = parse_plain_english_size(raw_size, raw_cat or None)
    if not raw_size:
        return JSONResponse(
            {
                "resolved": False,
                "display": "",
                "plain_english": plain,
                "size_guide": None,
            }
        )

    guide = None
    if allow_remote:
        try:
            guide = await asyncio.wait_for(
                asyncio.to_thread(
                    resolve_brand_size_guide,
                    raw_brand,
                    raw_cat or None,
                    raw_size,
                    allow_gemini=True,
                ),
                timeout=10.0,
            )
        except TimeoutError:
            guide = resolve_brand_size_guide(
                raw_brand,
                raw_cat or None,
                raw_size,
                allow_gemini=False,
            )
    else:
        guide = resolve_brand_size_guide(
            raw_brand,
            raw_cat or None,
            raw_size,
            allow_gemini=False,
        )

    if guide is not None and guide.display_summary:
        return JSONResponse(
            {
                "resolved": True,
                "display": guide.display_summary,
                "plain_english": plain,
                "size_guide": guide.model_dump(mode="json"),
            }
        )

    return JSONResponse(
        {
            "resolved": False,
            "display": plain.get("display", ""),
            "plain_english": plain,
            "size_guide": None,
        }
    )


@app.post("/api/inspect/enrich")
async def api_inspect_enrich(
    request: Request,
    brand: str = Form(""),
    title: str = Form(""),
    category: Optional[str] = Form(None),
    size_label: Optional[str] = Form(None),
    item_id: Optional[int] = Form(None),
    bypass_cache: bool = Form(False),
    file: Optional[UploadFile] = File(None),
    session: Session = Depends(get_db),
):
    del bypass_cache
    raw_brand = brand.strip()
    raw_title = title.strip()
    raw_cat = category.strip() if isinstance(category, str) and category.strip() else None
    raw_size = size_label.strip() if isinstance(size_label, str) and size_label.strip() else None
    resolved_item_id = item_id

    if (
        not raw_brand
        and not raw_title
        and "application/json" in request.headers.get("content-type", "").lower()
    ):
        try:
            body = await request.json()
            if isinstance(body, dict):
                raw_brand = str(body.get("brand") or "").strip()
                raw_title = str(body.get("title") or "").strip()
                bcat = body.get("category")
                if isinstance(bcat, str) and bcat.strip():
                    raw_cat = bcat.strip()
                bsz = body.get("size_label")
                if isinstance(bsz, str) and bsz.strip():
                    raw_size = bsz.strip()
                if body.get("item_id") is not None:
                    resolved_item_id = int(body.get("item_id"))
        except Exception:
            pass

    if not raw_brand and not raw_title:
        raise HTTPException(
            status_code=400,
            detail="Please enter a brand or garment title to enrich.",
        )

    image_bytes: Optional[bytes] = None
    if file is not None:
        raw_upload = await file.read()
        if raw_upload:
            image_bytes = raw_upload
    if image_bytes is None and resolved_item_id is not None:
        wi = session.get(WardrobeItem, resolved_item_id)
        if wi is not None:
            if raw_size is None and wi.size_label:
                raw_size = wi.size_label.strip() or None
            if raw_cat is None and wi.category:
                raw_cat = wi.category.strip() or None
            if wi.image_path:
                _, anchor_dir, _ = _get_paths(request)
                anchor_base = anchor_dir.resolve()
                by_anchor = (anchor_base / Path(wi.image_path).name).resolve()
                raw_p = Path(wi.image_path)
                by_raw = raw_p if raw_p.is_absolute() else (PROJECT_ROOT / raw_p).resolve()
                chosen = (
                    by_anchor
                    if (by_anchor.parent == anchor_base and by_anchor.is_file())
                    else by_raw
                )
                if chosen.is_file():
                    try:
                        image_bytes = chosen.read_bytes()
                    except OSError:
                        image_bytes = None
            if image_bytes is None and wi.product_id:
                prod = session.get(Product, wi.product_id)
                if prod and prod.image_url and prod.image_url.startswith("/wishlist-images/"):
                    w_base = _get_wishlist_dir(request).resolve()
                    w_cand = (w_base / Path(prod.image_url).name).resolve()
                    if w_cand.parent == w_base and w_cand.is_file():
                        try:
                            image_bytes = w_cand.read_bytes()
                        except OSError:
                            image_bytes = None

    try:
        result = await asyncio.wait_for(
            asyncio.to_thread(
                enrich_garment_from_details,
                raw_brand,
                raw_title,
                raw_cat,
                image_bytes,
                size_label=raw_size,
            ),
            timeout=INSPECT_ENDPOINT_TIMEOUT_SECONDS,
        )
    except TimeoutError:
        log.warning(
            "Product enrichment timed out after %ss; returning fast local fallback",
            INSPECT_ENDPOINT_TIMEOUT_SECONDS,
        )
        try:
            result = fallback_enrich_garment_fast(
                raw_brand,
                raw_title,
                category=raw_cat,
                fallback_reason=(
                    f"AI enrichment timed out after {INSPECT_ENDPOINT_TIMEOUT_SECONDS:g}s"
                    " — used local classifier"
                ),
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return JSONResponse(result.to_api_dict())


# ---------------------------------------------------------------------------
# Tab 2: My Wardrobe & Wishlist Image Serving
# ---------------------------------------------------------------------------
@app.get("/anchor-images/{filename}")
def serve_anchor_image(request: Request, filename: str):
    _, anchor_dir, _ = _get_paths(request)
    base = anchor_dir.resolve()
    candidate = (base / filename).resolve()
    if candidate.parent != base or not candidate.is_file():
        raise HTTPException(status_code=404, detail="Anchor image not found")
    return FileResponse(candidate)


@app.get("/wishlist-images/{filename}")
def serve_wishlist_image(request: Request, filename: str):
    base = _get_wishlist_dir(request).resolve()
    candidate = (base / filename).resolve()
    if candidate.parent != base or not candidate.is_file():
        raise HTTPException(status_code=404, detail="Wishlist image not found")
    return FileResponse(candidate)


def _wardrobe_context(
    session: Session,
    cfg: AppConfig,
    anchor_dir: Path,
    *,
    upload_message: Optional[str] = None,
    upload_error: Optional[str] = None,
    oob_fit_profile: bool = False,
) -> dict[str, Any]:
    sync_benchmark_wardrobe(session, profile=cfg.profile, anchor_dir=anchor_dir)
    items = session.scalars(
        select(WardrobeItem).order_by(WardrobeItem.id.asc())
    ).all()
    fp = deduce_fit_profile(cfg.profile, wardrobe_items=items)
    weights = _get_weights(session)
    enriched_items = []
    for wi in items:
        img_src = _anchor_image_url(wi.image_path, anchor_dir=anchor_dir)
        if not img_src and wi.product_id:
            prod = session.get(Product, wi.product_id)
            img_src = prod.image_url if prod else None
        is_anchor = is_effective_visual_anchor(wi, anchor_dir=anchor_dir) or bool(
            img_src is not None and int(wi.rating or 4) > 1
        )
        resolved_fit_rating = fit_feedback_to_rating(wi.fit_feedback, wi.fit_rating)
        enriched_items.append(
            {
                "item": wi,
                "image_src": img_src,
                "has_photo": img_src is not None,
                "has_embedding": wi.embedding is not None,
                "use_as_visual_anchor": is_anchor,
                "is_visual_anchor": is_anchor,
                "fit_rating": resolved_fit_rating,
                "fit_rating_label": fit_rating_short_label(resolved_fit_rating, wi.fit_feedback),
                "combined_notes": combine_wardrobe_notes(wi),
                "target": fp.targets.get(wi.category)
                or fp.targets.get(_FIT_CATEGORY_FALLBACK.get(wi.category, wi.category)),
            }
        )

    visual_active_count = sum(1 for e in enriched_items if e["use_as_visual_anchor"])
    return {
        **_nav_context("wardrobe", weights, cfg),
        "fit_profile": fp,
        "wardrobe_items": enriched_items,
        "wardrobe_count": len(items),
        "visual_active_count": visual_active_count,
        "visual_anchor_count": visual_active_count,
        "categories": VALID_CATEGORIES,
        "wardrobe_categories": WARDROBE_CATEGORIES,
        "fit_feedback_options": FIT_FEEDBACK_OPTIONS,
        "fit_rating_options": FIT_RATING_SCALE,
        "rating_weights": RATING_WEIGHTS,
        "upload_message": upload_message,
        "upload_error": upload_error,
        "oob_fit_profile": oob_fit_profile,
    }


@app.get("/wardrobe", response_class=HTMLResponse)
def wardrobe_page(request: Request, session: Session = Depends(get_db)):
    config_dir, anchor_dir, _ = _get_paths(request)
    cfg = load_all_configs(config_dir)
    ctx = _wardrobe_context(session, cfg, anchor_dir)
    session.commit()
    return templates.TemplateResponse(request=request, name="wardrobe.html", context=ctx)


@app.post("/api/wardrobe/upload", response_class=HTMLResponse)
@app.post("/api/wardrobe/add", response_class=HTMLResponse)
async def upload_wardrobe_photo(
    request: Request,
    file: Optional[UploadFile] = File(None),
    name: str = Form(""),
    brand: str = Form(""),
    category: str = Form(""),
    size_label: str = Form(""),
    fit_rating: Optional[str] = Form(None),
    fit_feedback: Optional[str] = Form(None),
    fit_notes: str = Form(""),
    rating: int = Form(4),
    notes: str = Form(""),
    fabric_summary: str = Form(""),
    confirm_unknown_brand: str = Form(""),
    session: Session = Depends(get_db),
):
    if not (1 <= rating <= 5):
        raise HTTPException(status_code=422, detail="rating must be between 1 and 5")
    config_dir, anchor_dir, cache_path = _get_paths(request)
    cfg = load_all_configs(config_dir)

    def _validation_error(msg: str, code: int = 422) -> HTMLResponse:
        ctx = _wardrobe_context(session, cfg, anchor_dir, upload_error=msg)
        return templates.TemplateResponse(
            request=request,
            name="partials/wardrobe_items.html",
            context=ctx,
            status_code=code,
        )

    clean_cat = category.strip()
    if not clean_cat:
        return _validation_error("Please select a category before saving.")

    parsed_fit_rating: Optional[int] = None
    if fit_rating is not None and fit_rating.strip() != "":
        try:
            parsed_fit_rating = int(fit_rating.strip())
        except ValueError:
            return _validation_error("fit_rating must be between 1 and 5")
        if not (1 <= parsed_fit_rating <= 5):
            return _validation_error("fit_rating must be between 1 and 5")
    elif fit_feedback is None or not fit_feedback.strip():
        return _validation_error("Please select a fit rating before saving.")

    clean_brand = brand.strip()
    unknown_confirmed = confirm_unknown_brand.strip().lower() in ("1", "true", "yes", "on")
    if not clean_brand and not unknown_confirmed:
        return _validation_error(
            "No brand entered — click 'Save as Unknown Brand' to confirm, or type the brand above."
        )
    if not clean_brand and unknown_confirmed:
        clean_brand = "Unknown Brand"

    resolved_fit_rating, clean_fb = _resolve_fit_rating_and_feedback(
        parsed_fit_rating, fit_feedback
    )

    raw = b""
    has_filename = bool(file is not None and (file.filename or "").strip())
    if file is not None:
        raw = await file.read()
        if has_filename and not raw:
            raise HTTPException(status_code=400, detail="Empty file upload")

    if not raw and not name.strip():
        raise HTTPException(status_code=400, detail="Please provide a garment name or photo")

    rel_path: Optional[str] = None
    dest_name: Optional[str] = None
    if name.strip():
        clean_name = name.strip()
    elif file is not None and is_screenshot_filename(file.filename):
        clean_name = "Uploaded Garment"
    else:
        clean_name = Path((file.filename if file else None) or "wardrobe_item").stem.replace("_", " ").title()

    if raw:
        rel_path, dest_name = _save_wardrobe_photo(raw, clean_name, anchor_dir)

    # Derive visual anchor automatically from has_image and rating > 1
    visual_anchor_flag = bool(rel_path is not None and int(rating) > 1)

    clean_size = size_label.strip() or None
    resolved_guide = (
        resolve_brand_size_guide(
            clean_brand,
            clean_cat,
            clean_size,
            allow_gemini=False,
        )
        if clean_size
        else None
    )
    fp = _deduce_fit_profile_for_session(session, cfg.profile)
    meas = deduce_single_garment_measurements(
        clean_name,
        clean_cat,
        clean_size,
        clean_fb,
        cfg.profile,
        fit_profile=fp,
        brand=clean_brand,
        size_guide=resolved_guide,
    )

    clean_notes = notes.strip() or None
    clean_fabric_summary = fabric_summary.strip() or None
    clean_fit_notes = fit_notes.strip() or None
    wi = WardrobeItem(
        name=clean_name[:255],
        brand=clean_brand,
        category=clean_cat,
        size_label=clean_size,
        fit_feedback=clean_fb,
        fit_rating=resolved_fit_rating,
        fit_notes=clean_fit_notes,
        is_benchmark=False,
        use_as_visual_anchor=visual_anchor_flag,
        image_path=rel_path,
        measurements=meas,
        size_guide=resolved_guide.model_dump(mode="json") if resolved_guide else None,
        notes=clean_notes,
        rating=int(rating),
        user_notes=clean_notes,
        fabric_summary=clean_fabric_summary,
    )
    session.add(wi)
    session.flush()

    _recompute_wardrobe_taste(
        session,
        profile=cfg.profile,
        anchor_dir=anchor_dir,
        cache_path=cache_path,
    )
    updated_fp = _deduce_fit_profile_for_session(session, cfg.profile)
    _rescore_products_for_wardrobe(session, cfg, fit_profile=updated_fp)
    session.commit()

    if rel_path and visual_anchor_flag:
        msg = (
            f"Saved '{clean_name}' to data/anchor_images/{dest_name}, "
            "embedded locally, and updated your taste centroid."
        )
    elif rel_path:
        msg = (
            f"Saved '{clean_name}' with photo (excluded from visual taste centroid at 1★) "
            "and kept active for fit reference."
        )
    else:
        msg = (
            f"Added '{clean_name}' ({clean_cat}, size {clean_size or '—'}, "
            f"{fit_rating_short_label(resolved_fit_rating, clean_fb)}) to My Wardrobe."
        )

    ctx = _wardrobe_context(session, cfg, anchor_dir, upload_message=msg, oob_fit_profile=True)
    return templates.TemplateResponse(
        request=request,
        name="partials/wardrobe_items.html",
        context=ctx,
    )


@app.post("/api/wardrobe/{item_id}/edit", response_class=HTMLResponse)
async def edit_wardrobe_item(
    request: Request,
    item_id: int,
    name: str = Form(...),
    brand: str = Form(""),
    category: str = Form("knitwear_top"),
    size_label: str = Form(""),
    fit_rating: Optional[int] = Form(None),
    fit_feedback: Optional[str] = Form(None),
    rating: int = Form(4),
    notes: Optional[str] = Form(None),
    user_notes: Optional[str] = Form(None),
    fabric_summary: Optional[str] = Form(None),
    file: Optional[UploadFile] = File(None),
    session: Session = Depends(get_db),
):
    if not (1 <= rating <= 5):
        raise HTTPException(status_code=422, detail="rating must be between 1 and 5")

    config_dir, anchor_dir, cache_path = _get_paths(request)
    cfg = load_all_configs(config_dir)

    wi = session.get(WardrobeItem, item_id)
    if wi is None:
        raise HTTPException(status_code=404, detail=f"Wardrobe item {item_id} not found")

    clean_name = name.strip()
    if not clean_name:
        raise HTTPException(status_code=422, detail="Title cannot be empty")

    resolved_fit_rating, resolved_fit_feedback = _resolve_fit_rating_and_feedback(
        fit_rating,
        fit_feedback if fit_feedback is not None else wi.fit_feedback,
    )
    clean_cat = category.strip() or wi.category or "knitwear_top"
    clean_size = size_label.strip() or None

    raw_file = b""
    has_filename = bool(file is not None and (file.filename or "").strip())
    if file is not None:
        raw_file = await file.read()
        if has_filename and not raw_file:
            raise HTTPException(status_code=400, detail="Empty file upload")

    old_name = wi.name
    old_image_path = wi.image_path
    new_rel_path: Optional[str] = None
    replaced_photo = False
    if raw_file:
        new_rel_path, _ = _save_wardrobe_photo(raw_file, clean_name, anchor_dir)
        replaced_photo = True

    updated_profile = cfg.profile
    if wi.is_benchmark:
        try:
            updated_profile = _update_profile_benchmark(
                config_dir,
                old_name,
                new_name=clean_name[:255],
                category=clean_cat,
                size_label=clean_size or "",
                fit_feedback=resolved_fit_feedback,
                visual_anchor=(True if (replaced_photo and int(rating) > 1) else None),
            )
        except (ValidationError, ValueError, ConfigError) as exc:
            if new_rel_path:
                _unlink_anchor_file(new_rel_path, anchor_dir)
            ctx = _wardrobe_context(
                session,
                cfg,
                anchor_dir,
                upload_error=f"Could not update benchmark '{old_name}': {exc}",
            )
            return templates.TemplateResponse(
                request=request,
                name="partials/wardrobe_items.html",
                context=ctx,
                status_code=422,
            )

    if replaced_photo and new_rel_path:
        if old_image_path and old_image_path != new_rel_path:
            _unlink_anchor_file(old_image_path, anchor_dir)
        wi.image_path = new_rel_path
        wi.embedding = None

    wi.name = clean_name[:255]
    wi.brand = brand.strip() or None
    wi.category = clean_cat
    wi.size_label = clean_size
    wi.fit_feedback = resolved_fit_feedback
    wi.fit_rating = resolved_fit_rating
    wi.rating = int(rating)

    raw_notes = notes if notes is not None else user_notes
    if raw_notes is not None:
        clean_notes = raw_notes.strip() or None
        wi.user_notes = clean_notes
        wi.notes = clean_notes
        wi.fit_notes = None

    if fabric_summary is not None:
        wi.fabric_summary = fabric_summary.strip() or None

    wi.use_as_visual_anchor = is_effective_visual_anchor(wi, anchor_dir=anchor_dir)
    resolved_guide = (
        resolve_brand_size_guide(
            wi.brand or "",
            wi.category,
            wi.size_label,
            allow_gemini=False,
        )
        if wi.size_label
        else None
    )
    wi.size_guide = resolved_guide.model_dump(mode="json") if resolved_guide else None
    fp = _deduce_fit_profile_for_session(session, updated_profile)
    wi.measurements = deduce_single_garment_measurements(
        wi.name,
        wi.category,
        wi.size_label,
        wi.fit_feedback,
        updated_profile,
        fit_profile=fp,
        brand=wi.brand,
        size_guide=resolved_guide,
    )
    session.flush()

    _recompute_wardrobe_taste(
        session,
        profile=updated_profile,
        anchor_dir=anchor_dir,
        cache_path=cache_path,
    )
    refreshed_cfg = load_all_configs(config_dir)
    updated_fp = _deduce_fit_profile_for_session(session, refreshed_cfg.profile)
    _rescore_products_for_wardrobe(session, refreshed_cfg, fit_profile=updated_fp)
    session.commit()

    ctx = _wardrobe_context(
        session,
        refreshed_cfg,
        anchor_dir,
        upload_message=(
            f"Saved changes to '{wi.name}' ({fit_rating_short_label(resolved_fit_rating, resolved_fit_feedback)}), "
            "recomputed fit targets, note affinities, and taste centroid."
        ),
        oob_fit_profile=True,
    )
    return templates.TemplateResponse(
        request=request,
        name="partials/wardrobe_items.html",
        context=ctx,
    )


@app.post("/api/wardrobe/{item_id}/rating", response_class=HTMLResponse)
def update_wardrobe_rating(
    request: Request,
    item_id: int,
    rating: int = Form(...),
    session: Session = Depends(get_db),
):
    if not (1 <= rating <= 5):
        raise HTTPException(status_code=422, detail="rating must be between 1 and 5")
    config_dir, anchor_dir, cache_path = _get_paths(request)
    cfg = load_all_configs(config_dir)

    wi = session.get(WardrobeItem, item_id)
    if wi is None:
        raise HTTPException(status_code=404, detail=f"Wardrobe item {item_id} not found")

    wi.rating = int(rating)
    wi.use_as_visual_anchor = is_effective_visual_anchor(wi, anchor_dir=anchor_dir)
    session.flush()

    _recompute_wardrobe_taste(
        session,
        profile=cfg.profile,
        anchor_dir=anchor_dir,
        cache_path=cache_path,
    )
    _rescore_products_for_wardrobe(session, cfg)
    session.commit()

    weight_val = RATING_WEIGHTS[wi.rating]
    ctx = _wardrobe_context(
        session,
        cfg,
        anchor_dir,
        upload_message=(
            f"Updated '{wi.name}' love rating to {wi.rating}/5 ({weight_val}× taste weight) "
            "and recomputed taste centroid."
        ),
    )
    return templates.TemplateResponse(
        request=request,
        name="partials/wardrobe_items.html",
        context=ctx,
    )


@app.post("/api/wardrobe/{item_id}/notes", response_class=HTMLResponse)
def update_wardrobe_notes(
    request: Request,
    item_id: int,
    user_notes: str = Form(""),
    fabric_summary: Optional[str] = Form(None),
    fit_notes: Optional[str] = Form(None),
    session: Session = Depends(get_db),
):
    config_dir, anchor_dir, cache_path = _get_paths(request)
    cfg = load_all_configs(config_dir)

    wi = session.get(WardrobeItem, item_id)
    if wi is None:
        raise HTTPException(status_code=404, detail=f"Wardrobe item {item_id} not found")

    clean = user_notes.strip() or None
    wi.user_notes = clean
    wi.notes = clean
    if fabric_summary is not None:
        wi.fabric_summary = fabric_summary.strip() or None
    if fit_notes is not None:
        wi.fit_notes = fit_notes.strip() or None
    session.flush()

    _recompute_wardrobe_taste(
        session,
        profile=cfg.profile,
        anchor_dir=anchor_dir,
        cache_path=cache_path,
    )
    _rescore_products_for_wardrobe(session, cfg)
    session.commit()

    ctx = _wardrobe_context(
        session,
        cfg,
        anchor_dir,
        upload_message=f"Saved notes for '{wi.name}'.",
    )
    return templates.TemplateResponse(
        request=request,
        name="partials/wardrobe_items.html",
        context=ctx,
    )


@app.post("/api/wardrobe/{item_id}/delete", response_class=HTMLResponse)
def delete_wardrobe_item(
    request: Request,
    item_id: int,
    session: Session = Depends(get_db),
):
    config_dir, anchor_dir, cache_path = _get_paths(request)
    cfg = load_all_configs(config_dir)

    wi = session.get(WardrobeItem, item_id)
    if wi is None:
        raise HTTPException(status_code=404, detail=f"Wardrobe item {item_id} not found")

    item_name = wi.name
    was_benchmark = bool(wi.is_benchmark)
    updated_profile = cfg.profile
    if was_benchmark:
        try:
            updated_profile = _update_profile_benchmark(config_dir, wi.name, remove=True)
        except ValueError as exc:
            ctx = _wardrobe_context(session, cfg, anchor_dir, upload_error=str(exc))
            return templates.TemplateResponse(
                request=request,
                name="partials/wardrobe_items.html",
                context=ctx,
                status_code=400,
            )

    _unlink_anchor_file(wi.image_path, anchor_dir)
    session.delete(wi)
    session.flush()

    _recompute_wardrobe_taste(
        session,
        profile=updated_profile,
        anchor_dir=anchor_dir,
        cache_path=cache_path,
    )
    refreshed_cfg = load_all_configs(config_dir)
    _rescore_products_for_wardrobe(session, refreshed_cfg)
    session.commit()

    ctx = _wardrobe_context(
        session,
        refreshed_cfg,
        anchor_dir,
        upload_message=f"Removed '{item_name}' from My Wardrobe and recomputed your taste centroid.",
        oob_fit_profile=True,
    )
    return templates.TemplateResponse(
        request=request,
        name="partials/wardrobe_items.html",
        context=ctx,
    )


@app.post("/api/wardrobe/{item_id}/detach-image", response_class=HTMLResponse)
def detach_wardrobe_image(
    request: Request,
    item_id: int,
    session: Session = Depends(get_db),
):
    config_dir, anchor_dir, cache_path = _get_paths(request)
    cfg = load_all_configs(config_dir)

    wi = session.get(WardrobeItem, item_id)
    if wi is None:
        raise HTTPException(status_code=404, detail=f"Wardrobe item {item_id} not found")

    _unlink_anchor_file(wi.image_path, anchor_dir)
    wi.image_path = None
    if wi.product_id is None:
        wi.embedding = None
    wi.use_as_visual_anchor = False

    updated_profile = cfg.profile
    if wi.is_benchmark:
        updated_profile = _update_profile_benchmark(config_dir, wi.name, visual_anchor=False)
    session.flush()

    _recompute_wardrobe_taste(
        session,
        profile=updated_profile,
        anchor_dir=anchor_dir,
        cache_path=cache_path,
    )
    session.commit()

    refreshed_cfg = load_all_configs(config_dir)
    ctx = _wardrobe_context(
        session,
        refreshed_cfg,
        anchor_dir,
        upload_message=f"Detached photo from '{wi.name}' (kept active for fit deduction) and updated taste centroid.",
    )
    return templates.TemplateResponse(
        request=request,
        name="partials/wardrobe_items.html",
        context=ctx,
    )


# ---------------------------------------------------------------------------
# Tab 3: My Wishlist
# ---------------------------------------------------------------------------
def _wishlist_items(
    session: Session,
    cfg: AppConfig,
    weights: LearnedWeights,
) -> list[dict[str, Any]]:
    fp = _deduce_fit_profile_for_session(session, cfg.profile)
    centroid = bytes_to_embedding(weights.taste_embedding)
    saved_rows = session.scalars(
        select(UserFeedback)
        .where(UserFeedback.action == FeedbackAction.SAVE)
        .order_by(UserFeedback.created_at.desc(), UserFeedback.id.desc())
    ).all()

    seen: dict[int, Optional[float]] = {}
    ordered_pids: list[int] = []
    for row in saved_rows:
        tp = _parse_target_price(row.reason)
        if row.product_id not in seen:
            seen[row.product_id] = tp
            ordered_pids.append(row.product_id)
        elif seen[row.product_id] is None and tp is not None:
            seen[row.product_id] = tp

    if not ordered_pids:
        return []

    products = session.scalars(
        select(Product)
        .options(selectinload(Product.price_history))
        .where(Product.id.in_(ordered_pids))
    ).all()
    by_id = {p.id: p for p in products}
    stats_map = get_90_day_price_stats_map(session)
    fab_aff = load_contextual_fabric_affinities(session)
    fit_prefs = load_fit_note_preferences(session)
    styling_prefs = load_styling_usage_preferences(session)
    learned_rules = load_learned_preference_rules(session)
    wardrobe_items = session.scalars(select(WardrobeItem)).all()

    items: list[dict[str, Any]] = []
    for pid in ordered_pids:
        prod = by_id.get(pid)
        if prod is None:
            continue
        stat = stats_map.get(prod.id)
        low_90d = stat[0] if stat is not None else None
        high_90d = stat[1] if stat is not None else None
        obs_cnt = stat[2] if stat is not None else 0
        scored = score_product(
            prod,
            session=session,
            profile=cfg.profile,
            discounts_cfg=cfg.discounts,
            sources_cfg=cfg.sources,
            fit_profile=fp,
            taste_centroid=centroid,
            low_90d=low_90d,
            high_90d=high_90d,
            price_obs_count=obs_cnt,
            weights=weights,
            fabric_affinities=fab_aff,
            fit_note_prefs=fit_prefs,
            styling_prefs=styling_prefs,
            learned_rules=learned_rules,
            wardrobe_items=wardrobe_items,
            persist=False,
        )
        pb = scored.price_breakdown
        target_price = seen[pid]
        spark = _build_sparkline_svg(
            prod.price_history,
            low_90d=low_90d,
            target_price=target_price,
            current_price=prod.current_price,
        )
        best_now = pb.effective_price if pb.effective_price > 0 else pb.sticker_price
        vs_low_diff = round(best_now - low_90d, 2) if low_90d is not None else None
        vs_low_pct = round(((best_now - low_90d) / low_90d) * 100.0, 1) if low_90d and low_90d > 0 else None
        target_hit = target_price is not None and best_now > 0 and best_now <= target_price + 1e-6

        matching_sizes = set(_matching_sizes_for_product(prod, fp))
        size_pills = [
            {"label": str(s), "matches_fit": str(s) in matching_sizes}
            for s in (prod.sizes_available or [])
        ]
        items.append(
            {
                "product": prod,
                "scored": scored,
                "pb": pb,
                "low_90d": low_90d,
                "vs_low_diff": vs_low_diff,
                "vs_low_pct": vs_low_pct,
                "target_price": target_price,
                "target_hit": target_hit,
                "sparkline": spark,
                "size_pills": size_pills,
                "matching_sizes": sorted(matching_sizes),
            }
        )
    return items


def _wishlist_context(
    session: Session,
    cfg: AppConfig,
    weights: LearnedWeights,
    *,
    wishlist_message: Optional[str] = None,
    wishlist_error: Optional[str] = None,
    oob_wishlist_count: bool = False,
    oob_weights: bool = False,
) -> dict[str, Any]:
    items = _wishlist_items(session, cfg, weights)
    return {
        **_nav_context("wishlist", weights, cfg),
        "items": items,
        "categories": WARDROBE_CATEGORIES,
        "wishlist_message": wishlist_message,
        "wishlist_error": wishlist_error,
        "oob_wishlist_count": oob_wishlist_count,
        "oob_weights": oob_weights,
    }


@app.get("/wishlist", response_class=HTMLResponse)
def wishlist_page(request: Request, session: Session = Depends(get_db)):
    config_dir, _, _ = _get_paths(request)
    cfg = load_all_configs(config_dir)
    weights = _get_weights(session)
    ctx = _wishlist_context(session, cfg, weights)
    return templates.TemplateResponse(request=request, name="wishlist.html", context=ctx)


@app.post("/api/wishlist/add-url", response_class=HTMLResponse)
async def add_wishlist_url(
    request: Request,
    url: str = Form(...),
    title: str = Form(""),
    brand: str = Form(""),
    price: Optional[str] = Form(None),
    category: str = Form(""),
    fabric: str = Form(""),
    size_hint: str = Form(""),
    notes: str = Form(""),
    target_price: Optional[str] = Form(None),
    session: Session = Depends(get_db),
):
    config_dir, anchor_dir, cache_path = _get_paths(request)
    cfg = load_all_configs(config_dir)
    weights = _get_weights(session)

    def _err(msg: str, code: int = 400) -> HTMLResponse:
        ctx = _wishlist_context(session, cfg, weights, wishlist_error=msg)
        return templates.TemplateResponse(
            request=request,
            name="partials/wishlist_items.html",
            context=ctx,
            status_code=code,
        )

    raw_url = url.strip()
    parsed = urlparse(raw_url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        return _err("Please enter a valid http/https product URL.", 400)

    if is_blocked_domain(raw_url, cfg.sources.blocked_domains):
        return _err(f"Domain '{domain_of(raw_url)}' is in blocked_domains.", 422)

    try:
        parsed_price = _parse_optional_float(price, "price")
        parsed_target = _parse_optional_float(target_price, "target_price")
    except ValueError as exc:
        return _err(str(exc), 422)

    canon = canonical_url(raw_url)
    existing = session.execute(select(Product).where(Product.url == canon)).scalar_one_or_none()

    scraped: Optional[ScrapedProduct] = None
    if existing is None or not existing.image_url or existing.current_price is None:
        try:
            scraped = await ingest_single_product_url(raw_url, cfg.sources)
        except SourceBlocked as exc:
            return _err(f"Blocked domain: {exc}", 422)

    dom = domain_of(canon)
    matched_source = next(
        (
            s
            for s in cfg.sources.whitelisted_sources
            if s.domain == dom or dom.endswith("." + s.domain) or s.domain.endswith("." + dom)
        ),
        None,
    )
    source_name = matched_source.name if matched_source else (dom or "Manual Wishlist")
    slug_title = (
        Path(parsed.path.rstrip("/")).name.replace("-", " ").replace("_", " ").title()
        or f"Wishlist Item ({dom})"
    )

    resolved_title = (
        title.strip()
        or (scraped.title if scraped else None)
        or (existing.title if existing else None)
        or slug_title
    )
    resolved_brand = (
        brand.strip()
        or (scraped.brand if scraped else None)
        or (existing.brand if existing else None)
        or (default_brand(matched_source) if matched_source else None)
    )
    resolved_price = (
        parsed_price
        if parsed_price is not None
        else (
            scraped.current_price
            if scraped and scraped.current_price is not None
            else (existing.current_price if existing else None)
        )
    )
    resolved_rrp = (
        (scraped.rrp if scraped and scraped.rrp is not None else None)
        or (existing.rrp if existing else None)
        or resolved_price
    )
    if resolved_price is not None and (resolved_rrp is None or resolved_rrp < resolved_price):
        resolved_rrp = resolved_price
    resolved_cat = (
        category.strip()
        or (scraped.category if scraped and scraped.category != "other" else None)
        or (existing.category if existing else None)
        or classify_category(resolved_title)
    )
    resolved_image = (scraped.image_url if scraped else None) or (
        existing.image_url if existing else None
    )
    resolved_fabric = (
        fabric.strip()
        or (scraped.fabric if scraped else None)
        or (existing.fabric if existing else None)
    )
    resolved_desc = (
        notes.strip()
        or (scraped.description if scraped else None)
        or (existing.description if existing else None)
    )
    resolved_gender = (
        (scraped.gender if scraped else None)
        or (existing.gender if existing else None)
        or detect_gender(None, resolved_title, raw_url)
    )
    resolved_sizes = (
        (scraped.sizes_available if scraped and scraped.sizes_available else None)
        or (existing.sizes_available if existing else None)
        or ([size_hint.strip()] if size_hint.strip() else [])
    )

    now = utcnow()
    if existing is None:
        prod = Product(
            url=canon,
            source_name=source_name,
            brand=resolved_brand,
            title=resolved_title[:500],
            category=resolved_cat,
            gender=resolved_gender,
            description=resolved_desc,
            fabric=resolved_fabric,
            image_url=resolved_image,
            sizes_available=resolved_sizes,
            current_price=resolved_price,
            rrp=resolved_rrp,
            in_stock=scraped.in_stock if scraped else True,
            first_seen=now,
            last_seen=now,
        )
        session.add(prod)
        session.flush()
    else:
        prod = existing
        if title.strip() or (not prod.title and resolved_title):
            prod.title = resolved_title[:500]
        if brand.strip() or (not prod.brand and resolved_brand):
            prod.brand = resolved_brand
        if parsed_price is not None or (prod.current_price is None and resolved_price is not None):
            prod.current_price = resolved_price
            prod.rrp = resolved_rrp
        if category.strip() or (not prod.category and resolved_cat):
            prod.category = resolved_cat
        if notes.strip() or (not prod.description and resolved_desc):
            prod.description = resolved_desc
        if not prod.image_url and resolved_image:
            prod.image_url = resolved_image
        if fabric.strip() or (not prod.fabric and resolved_fabric):
            prod.fabric = resolved_fabric
        if size_hint.strip() and not prod.sizes_available:
            prod.sizes_available = [size_hint.strip()]
        prod.last_seen = now
        session.flush()

    if resolved_price is not None:
        session.add(
            PriceHistory(
                product_id=prod.id,
                price=resolved_price,
                rrp=resolved_rrp,
                in_stock=prod.in_stock,
                scraped_at=now,
            )
        )
        session.flush()

    if prod.image_url and not prod.embedding:
        embed_product(prod, session=session, cache_path=cache_path)

    score_product(
        prod,
        session=session,
        profile=cfg.profile,
        discounts_cfg=cfg.discounts,
        sources_cfg=cfg.sources,
        persist=True,
    )
    target_reason = f"target_price:{parsed_target:.2f}" if parsed_target is not None else None
    weights = record_feedback(
        session,
        prod.id,
        FeedbackAction.SAVE,
        reason=target_reason,
        profile=cfg.profile,
        discounts_cfg=cfg.discounts,
        sources_cfg=cfg.sources,
        anchor_dir=anchor_dir,
        cache_path=cache_path,
        rescore_products=True,
    )
    session.commit()

    ctx = _wishlist_context(
        session,
        cfg,
        weights,
        wishlist_message=f"Added '{prod.title}' to My Wishlist and scored G/D.",
        oob_wishlist_count=True,
        oob_weights=True,
    )
    return templates.TemplateResponse(
        request=request,
        name="partials/wishlist_items.html",
        context=ctx,
    )


@app.post("/api/wishlist/add-photo", response_class=HTMLResponse)
async def add_wishlist_photo(
    request: Request,
    file: UploadFile = File(...),
    title: str = Form(""),
    brand: str = Form(""),
    price: Optional[str] = Form(None),
    category: str = Form("knitwear_top"),
    fabric: str = Form(""),
    size_hint: str = Form(""),
    notes: str = Form(""),
    url: str = Form(""),
    target_price: Optional[str] = Form(None),
    session: Session = Depends(get_db),
):
    config_dir, anchor_dir, cache_path = _get_paths(request)
    wishlist_dir = _get_wishlist_dir(request)
    cfg = load_all_configs(config_dir)
    weights = _get_weights(session)

    def _err(msg: str, code: int = 400) -> HTMLResponse:
        ctx = _wishlist_context(session, cfg, weights, wishlist_error=msg)
        return templates.TemplateResponse(
            request=request,
            name="partials/wishlist_items.html",
            context=ctx,
            status_code=code,
        )

    raw = await file.read()
    if not raw:
        return _err("Please select a garment photo to upload.", 400)
    try:
        with Image.open(BytesIO(raw)) as im:
            rgb = im.convert("RGB")
    except (OSError, UnidentifiedImageError) as exc:
        return _err(f"Invalid image file: {exc}", 400)

    try:
        parsed_price = _parse_optional_float(price, "price")
        parsed_target = _parse_optional_float(target_price, "target_price")
    except ValueError as exc:
        return _err(str(exc), 422)

    raw_opt_url = url.strip()
    prod_url: Optional[str] = None
    if raw_opt_url:
        parsed_u = urlparse(raw_opt_url)
        if parsed_u.scheme not in ("http", "https") or not parsed_u.netloc:
            return _err("Optional URL must start with http:// or https://.", 400)
        if is_blocked_domain(raw_opt_url, cfg.sources.blocked_domains):
            return _err(f"Domain '{domain_of(raw_opt_url)}' is in blocked_domains.", 422)
        prod_url = canonical_url(raw_opt_url)

    if title.strip():
        clean_title = title.strip()
    elif is_screenshot_filename(file.filename):
        clean_title = "Uploaded Garment"
    else:
        clean_title = Path(file.filename or "Wishlist Item").stem.replace("_", " ").title()
    slug = _slugify(clean_title)
    token = uuid.uuid4().hex[:8]

    wishlist_dir.mkdir(parents=True, exist_ok=True)
    dest = wishlist_dir / f"wish_{slug}_{token}.png"
    rgb.save(dest, format="PNG")
    image_url = f"/wishlist-images/{dest.name}"

    vis = get_vision_engine()
    vec = vis.encode_pil_image(rgb)
    emb_bytes = embedding_to_bytes(vec)

    final_url = prod_url or f"https://local.wardrobescout/wishlist/{slug}-{token}"
    existing = (
        session.execute(select(Product).where(Product.url == final_url)).scalar_one_or_none()
        if prod_url
        else None
    )
    clean_brand = brand.strip() or None
    clean_cat = category.strip() or classify_category(clean_title)
    clean_notes = notes.strip() or None
    clean_fabric = fabric.strip() or None
    clean_sizes = [size_hint.strip()] if size_hint.strip() else []
    now = utcnow()

    if existing is None:
        prod = Product(
            url=final_url,
            source_name="Manual Wishlist",
            brand=clean_brand,
            title=clean_title[:500],
            category=clean_cat,
            description=clean_notes,
            fabric=clean_fabric,
            sizes_available=clean_sizes,
            image_url=image_url,
            current_price=parsed_price,
            rrp=parsed_price,
            in_stock=True,
            embedding=emb_bytes,
            first_seen=now,
            last_seen=now,
        )
        session.add(prod)
        session.flush()
    else:
        prod = existing
        prod.title = clean_title[:500]
        if clean_brand:
            prod.brand = clean_brand
        prod.category = clean_cat
        if clean_notes:
            prod.description = clean_notes
        if clean_fabric:
            prod.fabric = clean_fabric
        if clean_sizes and not prod.sizes_available:
            prod.sizes_available = clean_sizes
        prod.image_url = image_url
        prod.embedding = emb_bytes
        if parsed_price is not None:
            prod.current_price = parsed_price
            if prod.rrp is None or parsed_price > prod.rrp:
                prod.rrp = parsed_price
        prod.last_seen = now
        session.flush()

    if parsed_price is not None:
        session.add(
            PriceHistory(
                product_id=prod.id,
                price=parsed_price,
                rrp=prod.rrp,
                in_stock=True,
                scraped_at=now,
            )
        )
        session.flush()

    score_product(
        prod,
        session=session,
        profile=cfg.profile,
        discounts_cfg=cfg.discounts,
        sources_cfg=cfg.sources,
        persist=True,
    )
    target_reason = f"target_price:{parsed_target:.2f}" if parsed_target is not None else None
    weights = record_feedback(
        session,
        prod.id,
        FeedbackAction.SAVE,
        reason=target_reason,
        profile=cfg.profile,
        discounts_cfg=cfg.discounts,
        sources_cfg=cfg.sources,
        anchor_dir=anchor_dir,
        cache_path=cache_path,
        vision_engine=vis,
        rescore_products=True,
    )
    session.commit()

    ctx = _wishlist_context(
        session,
        cfg,
        weights,
        wishlist_message=f"Added '{prod.title}' photo to My Wishlist and scored G/D.",
        oob_wishlist_count=True,
        oob_weights=True,
    )
    return templates.TemplateResponse(
        request=request,
        name="partials/wishlist_items.html",
        context=ctx,
    )


@app.post("/api/wishlist/{product_id}/target", response_class=HTMLResponse)
def set_wishlist_target_price(
    request: Request,
    product_id: int,
    target_price: float = Form(...),
    session: Session = Depends(get_db),
):
    if target_price <= 0:
        raise HTTPException(status_code=400, detail="target_price must be positive")
    prod = session.get(Product, product_id)
    if prod is None:
        raise HTTPException(status_code=404, detail=f"Product {product_id} not found")

    latest_save = session.scalars(
        select(UserFeedback)
        .where(
            UserFeedback.product_id == product_id,
            UserFeedback.action == FeedbackAction.SAVE,
        )
        .order_by(UserFeedback.created_at.desc(), UserFeedback.id.desc())
    ).first()

    reason = f"target_price:{target_price:.2f}"
    if latest_save is None:
        session.add(
            UserFeedback(
                product_id=product_id,
                action=FeedbackAction.SAVE,
                reason=reason,
                goodness_at_time=prod.goodness_score,
                deal_at_time=prod.deal_score,
                price_at_time=prod.current_price,
            )
        )
    else:
        latest_save.reason = reason
    session.commit()

    config_dir, _, _ = _get_paths(request)
    cfg = load_all_configs(config_dir)
    pb = calculate_effective_price(
        sticker_price=float(prod.current_price or 0.0),
        rrp=prod.rrp,
        brand=prod.brand,
        source_name=prod.source_name,
        discounts_cfg=cfg.discounts,
    )
    best_now = pb.effective_price if pb.effective_price > 0 else pb.sticker_price
    target_hit = best_now > 0 and best_now <= target_price + 1e-6

    return templates.TemplateResponse(
        request=request,
        name="partials/wishlist_target_status.html",
        context={
            "product": prod,
            "pb": pb,
            "target_price": round(target_price, 2),
            "target_hit": target_hit,
        },
    )


@app.post("/api/wishlist/{product_id}/remove", response_class=HTMLResponse)
def remove_from_wishlist(
    request: Request,
    product_id: int,
    session: Session = Depends(get_db),
):
    config_dir, anchor_dir, cache_path = _get_paths(request)
    cfg = load_all_configs(config_dir)
    session.execute(
        delete(UserFeedback).where(
            UserFeedback.product_id == product_id,
            UserFeedback.action == FeedbackAction.SAVE,
        )
    )
    session.flush()
    _recompute_wardrobe_taste(
        session,
        profile=cfg.profile,
        anchor_dir=anchor_dir,
        cache_path=cache_path,
    )
    _rescore_products_for_wardrobe(session, cfg)
    session.commit()
    return HTMLResponse("")


async def _copy_product_image_to_anchor(
    prod: Product,
    anchor_dir: Path,
    wishlist_dir: Path,
) -> tuple[Optional[str], Optional[Path]]:
    """Copy a local or remote product image into ``data/anchor_images/``."""
    raw_url = (prod.image_url or "").strip()
    if not raw_url:
        return None, None

    raw_bytes: Optional[bytes] = None
    if raw_url.startswith("/wishlist-images/"):
        w_base = wishlist_dir.resolve()
        cand = (w_base / Path(raw_url).name).resolve()
        if cand.parent == w_base and cand.is_file():
            try:
                raw_bytes = cand.read_bytes()
            except OSError:
                raw_bytes = None
    elif raw_url.startswith(("http://", "https://")):
        try:
            async with httpx.AsyncClient(
                headers={"User-Agent": USER_AGENT},
                timeout=5.0,
                follow_redirects=True,
            ) as client:
                resp = await client.get(raw_url)
            if resp.status_code < 400 and resp.content:
                raw_bytes = resp.content
        except httpx.HTTPError:
            raw_bytes = None
    else:
        parsed = urlparse(raw_url)
        cand = Path(parsed.path) if parsed.scheme == "file" else Path(raw_url)
        if cand.is_file():
            try:
                raw_bytes = cand.read_bytes()
            except OSError:
                raw_bytes = None

    if not raw_bytes:
        return None, None
    try:
        rel_path, dest_name = _save_wardrobe_photo(
            raw_bytes, prod.title or "wardrobe_item", anchor_dir
        )
    except HTTPException:
        return None, None
    return rel_path, anchor_dir / dest_name


def _resolve_brand_with_subrange(
    prod: Product,
    sub_range: str,
    cfg: AppConfig,
) -> Optional[str]:
    """Preserve brand and sub_range cleanly when moving a product into WardrobeItem."""
    raw_brand = (prod.brand or "").strip()
    raw_sub = (sub_range or "").strip()
    if not raw_sub and raw_brand:
        haystack = f"{prod.source_name or ''} {prod.title or ''}".lower()
        for rule in cfg.profile.brand_affinities:
            if (
                rule.sub_range
                and rule.brand.lower() == raw_brand.lower()
                and rule.sub_range.lower() in haystack
            ):
                raw_sub = rule.sub_range.strip()
                break
    if raw_brand and raw_sub:
        if raw_sub.lower() in raw_brand.lower():
            return raw_brand[:120]
        return f"{raw_brand} {raw_sub}"[:120]
    combined = (raw_brand or raw_sub).strip()
    return combined[:120] if combined else None


@app.post("/api/wishlist/{item_id}/move-to-wardrobe", response_class=HTMLResponse)
async def move_wishlist_to_wardrobe(
    request: Request,
    item_id: int,
    size_label: str = Form(""),
    rating: int = Form(4),
    fit_rating: int = Form(4),
    sub_range: str = Form(""),
    notes: Optional[str] = Form(None),
    session: Session = Depends(get_db),
):
    if not (1 <= int(rating) <= 5):
        raise HTTPException(status_code=422, detail="rating must be between 1 and 5")
    if not (1 <= int(fit_rating) <= 5):
        raise HTTPException(status_code=422, detail="fit_rating must be between 1 and 5")

    prod = session.get(Product, item_id)
    if prod is None:
        raise HTTPException(status_code=404, detail=f"Product {item_id} not found")

    config_dir, anchor_dir, cache_path = _get_paths(request)
    wishlist_dir = _get_wishlist_dir(request)
    cfg = load_all_configs(config_dir)

    rel_path, saved_img_path = await _copy_product_image_to_anchor(
        prod, anchor_dir, wishlist_dir
    )
    emb_bytes = prod.embedding
    if emb_bytes is not None and saved_img_path is not None and saved_img_path.is_file():
        vec = bytes_to_embedding(emb_bytes)
        if vec is not None:
            EmbeddingCache(cache_path).set(_file_cache_key(saved_img_path), vec)

    clean_size = size_label.strip() or None
    clean_cat = (prod.category or "").strip() or classify_category(prod.title) or "other"
    resolved_brand = _resolve_brand_with_subrange(prod, sub_range, cfg)
    resolved_fit_rating, resolved_fit_feedback = _resolve_fit_rating_and_feedback(
        int(fit_rating), None
    )
    resolved_guide = (
        resolve_brand_size_guide(
            resolved_brand or "",
            clean_cat,
            clean_size,
            allow_gemini=False,
        )
        if clean_size
        else None
    )
    fp = _deduce_fit_profile_for_session(session, cfg.profile)
    meas = deduce_single_garment_measurements(
        prod.title,
        clean_cat,
        clean_size,
        resolved_fit_feedback,
        cfg.profile,
        fit_profile=fp,
        brand=resolved_brand,
        size_guide=resolved_guide,
    )

    clean_notes = (
        notes.strip()
        if notes is not None and notes.strip()
        else ((prod.description or "").strip() or None)
    )
    clean_fabric = (prod.fabric or "").strip() or None
    visual_anchor_flag = bool(
        (rel_path is not None or emb_bytes is not None) and int(rating) > 1
    )

    existing_wi = session.execute(
        select(WardrobeItem).where(WardrobeItem.product_id == prod.id)
    ).scalar_one_or_none()

    if existing_wi is None:
        wi = WardrobeItem(
            name=(prod.title or "Wardrobe Item")[:255],
            brand=resolved_brand,
            category=clean_cat,
            size_label=clean_size,
            fit_feedback=resolved_fit_feedback,
            fit_rating=resolved_fit_rating,
            is_benchmark=False,
            use_as_visual_anchor=visual_anchor_flag,
            image_path=rel_path,
            embedding=emb_bytes,
            measurements=meas,
            size_guide=resolved_guide.model_dump(mode="json") if resolved_guide else None,
            notes=clean_notes,
            user_notes=clean_notes,
            rating=int(rating),
            fabric_summary=clean_fabric,
            product_id=prod.id,
        )
        session.add(wi)
    else:
        existing_wi.name = (prod.title or existing_wi.name)[:255]
        existing_wi.brand = resolved_brand or existing_wi.brand
        existing_wi.category = clean_cat
        if clean_size is not None:
            existing_wi.size_label = clean_size
        existing_wi.fit_feedback = resolved_fit_feedback
        existing_wi.fit_rating = resolved_fit_rating
        if rel_path is not None:
            if existing_wi.image_path and existing_wi.image_path != rel_path:
                _unlink_anchor_file(existing_wi.image_path, anchor_dir)
            existing_wi.image_path = rel_path
        if emb_bytes is not None:
            existing_wi.embedding = emb_bytes
        existing_wi.measurements = meas or existing_wi.measurements
        if resolved_guide is not None:
            existing_wi.size_guide = resolved_guide.model_dump(mode="json")
        if clean_notes is not None:
            existing_wi.notes = clean_notes
            existing_wi.user_notes = clean_notes
        if clean_fabric is not None:
            existing_wi.fabric_summary = clean_fabric
        existing_wi.rating = int(rating)
        existing_wi.use_as_visual_anchor = bool(
            (existing_wi.image_path is not None or existing_wi.embedding is not None)
            and int(rating) > 1
        )

    session.execute(
        delete(UserFeedback).where(
            UserFeedback.product_id == prod.id,
            UserFeedback.action == FeedbackAction.SAVE,
        )
    )
    session.add(
        UserFeedback(
            product_id=prod.id,
            action=FeedbackAction.OWNED,
            goodness_at_time=prod.goodness_score,
            deal_at_time=prod.deal_score,
            price_at_time=prod.current_price,
        )
    )
    session.flush()

    _recompute_wardrobe_taste(
        session,
        profile=cfg.profile,
        anchor_dir=anchor_dir,
        cache_path=cache_path,
    )
    updated_fp = _deduce_fit_profile_for_session(session, cfg.profile)
    _rescore_products_for_wardrobe(session, cfg, fit_profile=updated_fp)
    session.commit()

    weights = _get_weights(session)
    ctx = _wishlist_context(
        session,
        cfg,
        weights,
        wishlist_message=(
            f"Moved '{prod.title}' to My Wardrobe ({int(rating)}★, "
            f"{fit_rating_short_label(resolved_fit_rating, resolved_fit_feedback)}) "
            "and updated taste centroid."
        ),
        oob_wishlist_count=True,
        oob_weights=True,
    )
    return templates.TemplateResponse(
        request=request,
        name="partials/wishlist_items.html",
        context=ctx,
    )


# ---------------------------------------------------------------------------
# Tab 4: Scout & Dupes
# ---------------------------------------------------------------------------
def _inspect_url_trust(url: str, sources_cfg: SourcesConfig) -> dict[str, Any]:
    dom = domain_of(url)
    blocked = is_blocked_domain(url, sources_cfg.blocked_domains)
    matched_source = next(
        (
            s
            for s in sources_cfg.whitelisted_sources
            if s.domain == dom or dom.endswith("." + s.domain) or s.domain.endswith("." + dom)
        ),
        None,
    )
    return {
        "domain": dom,
        "is_blocked": blocked,
        "is_whitelisted": matched_source is not None and not blocked,
        "matched_source": matched_source,
    }


def _try_fetch_product_page(url: str, source: Source) -> Optional[ScrapedProduct]:
    """Quick, polite single-page GET for on-demand URL inspection; fails gracefully."""
    try:
        with httpx.Client(
            headers={"User-Agent": USER_AGENT, "Accept": "text/html,application/json"},
            timeout=4.0,
            follow_redirects=True,
        ) as client:
            resp = client.get(url)
        if resp.status_code >= 400 or not resp.text:
            return None
        extracted = extract_products_from_html(resp.text, source, url)
        if extracted:
            target_canon = canonical_url(url)
            exact = next((p for p in extracted if p.url == target_canon), None)
            return exact or extracted[0]

        soup = BeautifulSoup(resp.text, "html.parser")
        title_el = soup.find("meta", property="og:title") or soup.find("title")
        raw_title = (
            title_el.get("content") if title_el and title_el.name == "meta"
            else (title_el.get_text(" ", strip=True) if title_el else "")
        )
        if not raw_title:
            return None
        img_el = soup.find("meta", property="og:image")
        img_url = img_el.get("content") if img_el else None
        text = soup.get_text(" ")
        prices = [float(m.group(1).replace(",", "")) for m in re.finditer(r"£\s*(\d{1,5}(?:\.\d{1,2})?)", text)]
        return ScrapedProduct(
            title=raw_title.strip()[:250],
            url=canonical_url(url),
            source_name=source.name,
            brand=default_brand(source),
            image_url=img_url,
            current_price=min(prices) if prices else None,
            rrp=max(prices) if prices else None,
            fabric=extract_fabric(text[:5000]),
            category=classify_category(raw_title),
            gender=detect_gender(None, raw_title, url),
        )
    except Exception:
        return None


def _rank_dupes_by_vector(
    session: Session,
    target_vec: Optional[np.ndarray],
    *,
    budget: float,
    category_hint: Optional[str],
    sources_cfg: SourcesConfig,
    discounts_cfg: DiscountsConfig,
    exclude_product_id: Optional[int] = None,
    top_k: int = 6,
) -> list[VisualDupe]:
    whitelisted_names = {s.name.lower() for s in sources_cfg.whitelisted_sources}
    candidates = session.scalars(
        select(Product).where(
            Product.in_stock.is_(True),
            Product.current_price.is_not(None),
        )
    ).all()

    scored_dupes: list[VisualDupe] = []
    for cand in candidates:
        if exclude_product_id is not None and cand.id == exclude_product_id:
            continue
        if is_blocked_domain(cand.url, sources_cfg.blocked_domains):
            continue
        if whitelisted_names and cand.source_name.lower() not in whitelisted_names:
            continue
        sticker = float(cand.current_price or 0.0)
        if sticker <= 0:
            continue
        pb = calculate_effective_price(
            sticker_price=sticker,
            rrp=cand.rrp,
            brand=cand.brand,
            source_name=cand.source_name,
            discounts_cfg=discounts_cfg,
        )
        if budget > 0 and pb.effective_price > budget + 1e-9 and sticker > budget + 1e-9:
            continue

        cvec = bytes_to_embedding(cand.embedding)
        if target_vec is not None and cvec is not None:
            sim = cosine_similarity(target_vec, cvec)
        else:
            sim = 0.72 if (category_hint and cand.category == category_hint) else 0.35
        scored_dupes.append(
            VisualDupe(
                product_id=cand.id,
                title=cand.title,
                brand=cand.brand,
                source_name=cand.source_name,
                url=cand.url,
                image_url=cand.image_url,
                category=cand.category,
                sticker_price=round(sticker, 2),
                effective_price=round(pb.effective_price, 2),
                similarity=round(sim, 4),
                similarity_pct=round(max(0.0, sim) * 100.0, 1),
                savings_vs_target=round(max(0.0, budget - pb.effective_price), 2) if budget > 0 else 0.0,
                product=cand,
            )
        )
    scored_dupes.sort(key=lambda d: (-d.similarity, d.effective_price, d.product_id))
    return scored_dupes[:top_k]


@app.get("/scout", response_class=HTMLResponse)
def scout_page(request: Request, session: Session = Depends(get_db)):
    config_dir, _, _ = _get_paths(request)
    cfg = load_all_configs(config_dir)
    weights = _get_weights(session)
    return templates.TemplateResponse(
        request=request,
        name="scout.html",
        context={
            **_nav_context("scout", weights, cfg),
            "sources": cfg.sources.whitelisted_sources,
            "blocked_domains": cfg.sources.blocked_domains,
            "categories": VALID_CATEGORIES,
        },
    )


@app.post("/api/scout/url", response_class=HTMLResponse)
def scout_inspect_url(
    request: Request,
    url: str = Form(...),
    title: str = Form(""),
    brand: str = Form(""),
    price: Optional[float] = Form(None),
    rrp: Optional[float] = Form(None),
    fabric: str = Form(""),
    category: str = Form(""),
    image_url: str = Form(""),
    sizes: str = Form(""),
    save_to_db: bool = Form(True),
    session: Session = Depends(get_db),
):
    raw_url = url.strip()
    parsed = urlparse(raw_url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise HTTPException(status_code=400, detail="Please enter a valid http/https product URL")

    config_dir, anchor_dir, cache_path = _get_paths(request)
    cfg = load_all_configs(config_dir)
    fp = _deduce_fit_profile_for_session(session, cfg.profile)
    weights = _get_weights(session)
    centroid = bytes_to_embedding(weights.taste_embedding)
    if centroid is None:
        centroid = get_positive_taste_centroid(
            session, anchor_dir=anchor_dir, cache_path=cache_path
        )

    canon = canonical_url(raw_url)
    trust = _inspect_url_trust(canon, cfg.sources)
    matched_src = trust["matched_source"] or Source(
        name=trust["domain"] or "External URL",
        url=f"https://{trust['domain'] or 'example.com'}",
        type="crawl4ai",
        tier="high_street",
    )

    existing = session.execute(select(Product).where(Product.url == canon)).scalar_one_or_none()
    scraped: Optional[ScrapedProduct] = None
    if existing is None and not (title.strip() and price is not None) and not trust["is_blocked"]:
        scraped = _try_fetch_product_page(raw_url, matched_src)

    slug_title = (
        Path(parsed.path.rstrip("/")).name.replace("-", " ").replace("_", " ").title()
        or f"Product from {trust['domain']}"
    )
    resolved_title = (
        title.strip()
        or (scraped.title if scraped else None)
        or (existing.title if existing else slug_title)
    )
    resolved_brand = (
        brand.strip()
        or (scraped.brand if scraped else None)
        or (existing.brand if existing else default_brand(matched_src))
    )
    resolved_price = (
        float(price)
        if price is not None
        else (
            scraped.current_price
            if scraped and scraped.current_price is not None
            else (existing.current_price if existing else 50.0)
        )
    )
    resolved_rrp = (
        float(rrp)
        if rrp is not None
        else (
            scraped.rrp
            if scraped and scraped.rrp is not None
            else (existing.rrp if existing else resolved_price)
        )
    )
    resolved_fabric = (
        fabric.strip()
        or (scraped.fabric if scraped else None)
        or (existing.fabric if existing else None)
    )
    resolved_cat = (
        category.strip()
        or (scraped.category if scraped else None)
        or (existing.category if existing else classify_category(resolved_title))
    )
    resolved_image = (
        image_url.strip()
        or (scraped.image_url if scraped else None)
        or (existing.image_url if existing else None)
    )
    resolved_sizes = (
        _split_csv(sizes)
        if sizes.strip()
        else (
            scraped.sizes_available
            if scraped and scraped.sizes_available
            else (existing.sizes_available if existing else [])
        )
    )
    resolved_gender = (
        scraped.gender
        if scraped
        else (existing.gender if existing else detect_gender(None, resolved_title, raw_url))
    )

    rule_engine = RuleEngine(cfg.sources)
    candidate_scraped = ScrapedProduct(
        title=resolved_title,
        url=canon,
        source_name=matched_src.name,
        brand=resolved_brand,
        image_url=resolved_image,
        current_price=resolved_price,
        rrp=resolved_rrp,
        sizes_available=resolved_sizes,
        fabric=resolved_fabric,
        category=resolved_cat,
        gender=resolved_gender,
    )
    rule_rejection = rule_engine.evaluate(candidate_scraped)

    target_product: Product
    persisted = False
    if existing is not None:
        target_product = existing
        if title.strip():
            target_product.title = resolved_title
        if brand.strip():
            target_product.brand = resolved_brand
        if price is not None:
            target_product.current_price = resolved_price
        if rrp is not None:
            target_product.rrp = resolved_rrp
        if fabric.strip():
            target_product.fabric = resolved_fabric
        if category.strip():
            target_product.category = resolved_cat
        if image_url.strip():
            target_product.image_url = resolved_image
        if sizes.strip():
            target_product.sizes_available = resolved_sizes
        persisted = True
    elif save_to_db and not trust["is_blocked"] and rule_rejection is None:
        save_products(session, [candidate_scraped])
        target_product = session.execute(
            select(Product).where(Product.url == canon)
        ).scalar_one()
        persisted = True
    else:
        target_product = Product(
            url=canon,
            source_name=matched_src.name,
            brand=resolved_brand,
            title=resolved_title,
            category=resolved_cat,
            gender=resolved_gender,
            fabric=resolved_fabric,
            image_url=resolved_image,
            sizes_available=resolved_sizes,
            current_price=resolved_price,
            rrp=resolved_rrp,
            in_stock=True,
        )

    target_vec = (
        embed_product(target_product, session=session if persisted else None, cache_path=cache_path)
        if target_product.image_url or target_product.embedding
        else None
    )
    scored = score_product(
        target_product,
        session=session if persisted else None,
        profile=cfg.profile,
        discounts_cfg=cfg.discounts,
        sources_cfg=cfg.sources,
        fit_profile=fp,
        taste_centroid=centroid,
        weights=weights,
        fabric_affinities=load_contextual_fabric_affinities(session),
        fit_note_prefs=load_fit_note_preferences(session),
        styling_prefs=load_styling_usage_preferences(session),
        persist=persisted,
    )

    budget = scored.price_breakdown.effective_price or float(resolved_price or 0.0)
    if persisted and target_vec is not None:
        dupes = find_visual_dupes(
            target_product.id,
            max_price=budget,
            top_k=6,
            session=session,
            sources_cfg=cfg.sources,
            discounts_cfg=cfg.discounts,
            cache_path=cache_path,
        )
    else:
        dupes = _rank_dupes_by_vector(
            session,
            target_vec,
            budget=budget,
            category_hint=resolved_cat,
            sources_cfg=cfg.sources,
            discounts_cfg=cfg.discounts,
            exclude_product_id=target_product.id if persisted else None,
            top_k=6,
        )

    if persisted:
        session.commit()

    return templates.TemplateResponse(
        request=request,
        name="partials/scout_result.html",
        context={
            "mode": "url",
            "product": target_product,
            "scored": scored,
            "pb": scored.price_breakdown,
            "trust": trust,
            "rule_rejection": rule_rejection,
            "persisted": persisted,
            "dupes": dupes,
            "uploaded_preview": None,
        },
    )


@app.post("/api/scout/photo", response_class=HTMLResponse)
async def scout_inspect_photo(
    request: Request,
    file: UploadFile = File(...),
    title: str = Form("Uploaded Garment"),
    brand: str = Form(""),
    category: str = Form("knitwear_top"),
    fabric: str = Form(""),
    price: float = Form(80.0),
    max_price: Optional[float] = Form(None),
    session: Session = Depends(get_db),
):
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Empty image upload")
    try:
        with Image.open(BytesIO(raw)) as im:
            rgb = im.convert("RGB")
    except (OSError, UnidentifiedImageError) as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image file: {exc}") from exc

    config_dir, anchor_dir, cache_path = _get_paths(request)
    cfg = load_all_configs(config_dir)
    fp = _deduce_fit_profile_for_session(session, cfg.profile)
    weights = _get_weights(session)
    vis = get_vision_engine()

    vec = vis.encode_pil_image(rgb)
    centroid = bytes_to_embedding(weights.taste_embedding)
    if centroid is None:
        centroid = get_positive_taste_centroid(
            session, anchor_dir=anchor_dir, cache_path=cache_path, engine=vis
        )

    if title.strip():
        clean_title = title.strip()
    elif is_screenshot_filename(file.filename):
        clean_title = "Uploaded Garment"
    else:
        clean_title = Path(file.filename or "Uploaded Garment").stem.replace("_", " ").title()
    clean_brand = brand.strip() or None
    temp_prod = Product(
        url="https://local.wardrobescout/uploaded-photo",
        source_name="Local Photo Upload",
        brand=clean_brand,
        title=clean_title,
        category=category.strip() or "knitwear_top",
        fabric=fabric.strip() or None,
        current_price=max(0.01, float(price)),
        rrp=max(0.01, float(price)),
        embedding=vec.tobytes(),
        in_stock=True,
    )
    scored = score_product(
        temp_prod,
        profile=cfg.profile,
        discounts_cfg=cfg.discounts,
        sources_cfg=cfg.sources,
        fit_profile=fp,
        taste_centroid=centroid,
        weights=weights,
        fabric_affinities=load_contextual_fabric_affinities(session),
        fit_note_prefs=load_fit_note_preferences(session),
        styling_prefs=load_styling_usage_preferences(session),
        persist=False,
    )
    budget = float(max_price) if max_price is not None else scored.price_breakdown.effective_price
    dupes = _rank_dupes_by_vector(
        session,
        vec,
        budget=budget,
        category_hint=temp_prod.category,
        sources_cfg=cfg.sources,
        discounts_cfg=cfg.discounts,
        top_k=6,
    )

    return templates.TemplateResponse(
        request=request,
        name="partials/scout_result.html",
        context={
            "mode": "photo",
            "product": temp_prod,
            "scored": scored,
            "pb": scored.price_breakdown,
            "trust": None,
            "rule_rejection": None,
            "persisted": False,
            "dupes": dupes,
            "visual_sim_pct": round(max(0.0, compute_visual_similarity(vec, centroid) or 0.0) * 100.0, 1),
        },
    )


# ---------------------------------------------------------------------------
# Tab 5: Profile & Rules
# ---------------------------------------------------------------------------
def _profile_context(
    session: Session,
    config_dir: Path,
    *,
    status_section: Optional[str] = None,
    status_ok: bool = True,
    status_message: Optional[str] = None,
) -> dict[str, Any]:
    cfg = load_all_configs(config_dir)
    weights = _get_weights(session)
    fb_counts = {
        action.value: session.scalar(
            select(func.count()).select_from(UserFeedback).where(UserFeedback.action == action)
        )
        or 0
        for action in FeedbackAction
    }
    return {
        **_nav_context("profile", weights, cfg),
        "cfg": cfg,
        "brand_affinities": cfg.profile.brand_affinities,
        "affinity_sentiments": [
            ("love", "Love (+12 G)"),
            ("like", "Like (+6 G)"),
            ("dislike", "Dislike (-10 G)"),
        ],
        "profile_yaml": _read_yaml_text(config_dir / "profile.yaml"),
        "sources_yaml": _read_yaml_text(config_dir / "sources.yaml"),
        "discounts_yaml": _read_yaml_text(config_dir / "discounts.yaml"),
        "fb_counts": fb_counts,
        "status_section": status_section,
        "status_ok": status_ok,
        "status_message": status_message,
    }


@app.get("/profile", response_class=HTMLResponse)
def profile_page(request: Request, session: Session = Depends(get_db)):
    config_dir, _, _ = _get_paths(request)
    ctx = _profile_context(session, config_dir)
    return templates.TemplateResponse(request=request, name="profile.html", context=ctx)


def _render_config_status(
    request: Request,
    section: str,
    ok: bool,
    message: str,
    *,
    status_code: int = 200,
    yaml_text: Optional[str] = None,
) -> HTMLResponse:
    return templates.TemplateResponse(
        request=request,
        name="partials/config_status.html",
        context={
            "section": section,
            "ok": ok,
            "message": message,
            "yaml_text": yaml_text,
        },
        status_code=status_code,
    )


@app.post("/api/config/profile", response_class=HTMLResponse)
def update_profile_config(
    request: Request,
    yaml_text: Optional[str] = Form(None),
    name: Optional[str] = Form(None),
    height_cm: Optional[float] = Form(None),
    weight_kg: Optional[float] = Form(None),
    build_notes: Optional[str] = Form(None),
    soft_boost_keywords: Optional[str] = Form(None),
    soft_flag_keywords: Optional[str] = Form(None),
    session: Session = Depends(get_db),
):
    config_dir, anchor_dir, _ = _get_paths(request)
    path = config_dir / "profile.yaml"

    try:
        if yaml_text is not None:
            raw = yaml.safe_load(yaml_text)
            if not isinstance(raw, dict):
                raise ValueError("profile.yaml must be a top-level YAML mapping")
            validated = ProfileConfig.model_validate(raw)
            written = _write_yaml_text(path, validated.model_dump(mode="json", exclude_none=True))
        else:
            current = load_all_configs(config_dir).profile.model_dump(mode="json", exclude_none=True)
            if name is not None:
                current["user"]["name"] = name.strip() or current["user"]["name"]
            if height_cm is not None:
                current["user"]["height_cm"] = float(height_cm)
            if weight_kg is not None:
                current["user"]["weight_kg"] = float(weight_kg)
            if build_notes is not None:
                current["user"]["build_notes"] = build_notes.strip()
            if soft_boost_keywords is not None:
                current["style_preferences"]["soft_boost_keywords"] = _split_csv(soft_boost_keywords)
            if soft_flag_keywords is not None:
                current["style_preferences"]["soft_flag_keywords"] = _split_csv(soft_flag_keywords)
            validated = ProfileConfig.model_validate(current)
            written = _write_yaml_text(path, validated.model_dump(mode="json", exclude_none=True))
    except (yaml.YAMLError, ValidationError, ValueError, ConfigError) as exc:
        return _render_config_status(
            request, "profile", False, f"Validation failed: {exc}", status_code=422
        )

    sync_benchmark_wardrobe(session, profile=validated, anchor_dir=anchor_dir)
    session.commit()
    return _render_config_status(
        request,
        "profile",
        True,
        "Saved config/profile.yaml and refreshed benchmark fit targets.",
        yaml_text=written,
    )


def _render_brand_affinities_card(
    request: Request,
    profile: ProfileConfig,
    *,
    affinity_ok: bool = True,
    affinity_message: Optional[str] = None,
    affinity_error: Optional[str] = None,
    yaml_text: Optional[str] = None,
    status_code: int = 200,
) -> HTMLResponse:
    return templates.TemplateResponse(
        request=request,
        name="partials/brand_affinities_card.html",
        context={
            "brand_affinities": profile.brand_affinities,
            "affinity_sentiments": [
                ("love", "Love (+12 G)"),
                ("like", "Like (+6 G)"),
                ("dislike", "Dislike (-10 G)"),
            ],
            "affinity_ok": affinity_ok,
            "affinity_message": affinity_message,
            "affinity_error": affinity_error,
            "yaml_text": yaml_text,
        },
        status_code=status_code,
    )


@app.post("/api/config/brand-affinities/add", response_class=HTMLResponse)
def add_brand_affinity_rule(
    request: Request,
    brand: str = Form(...),
    sub_range: str = Form(""),
    sentiment: str = Form("like"),
    notes: str = Form(""),
):
    config_dir, _, _ = _get_paths(request)
    path = config_dir / "profile.yaml"
    current_prof = load_all_configs(config_dir).profile
    try:
        rule = BrandAffinity(
            brand=brand,
            sub_range=sub_range or None,
            sentiment=sentiment.strip().lower(),  # type: ignore[arg-type]
            notes=notes or None,
        )
        data = current_prof.model_dump(mode="json", exclude_none=True)
        affinities = list(data.get("brand_affinities", []))
        affinities.append(rule.model_dump(mode="json", exclude_none=True))
        data["brand_affinities"] = affinities
        validated = ProfileConfig.model_validate(data)
        written = _write_yaml_text(path, validated.model_dump(mode="json", exclude_none=True))
    except (ValidationError, ValueError, ConfigError) as exc:
        return _render_brand_affinities_card(
            request,
            current_prof,
            affinity_ok=False,
            affinity_error=f"Validation failed: {exc}",
            status_code=422,
        )
    label = f"{rule.brand} {rule.sub_range}".strip() if rule.sub_range else rule.brand
    return _render_brand_affinities_card(
        request,
        validated,
        affinity_ok=True,
        affinity_message=f"Added brand affinity rule '{label}' ({rule.sentiment}).",
        yaml_text=written,
    )


@app.post("/api/config/brand-affinities/{index}/update", response_class=HTMLResponse)
def update_brand_affinity_rule(
    request: Request,
    index: int,
    brand: str = Form(...),
    sub_range: str = Form(""),
    sentiment: str = Form("like"),
    notes: str = Form(""),
):
    config_dir, _, _ = _get_paths(request)
    path = config_dir / "profile.yaml"
    current_prof = load_all_configs(config_dir).profile
    if index < 0 or index >= len(current_prof.brand_affinities):
        return _render_brand_affinities_card(
            request,
            current_prof,
            affinity_ok=False,
            affinity_error=f"Brand affinity rule index {index} not found.",
            status_code=404,
        )
    try:
        rule = BrandAffinity(
            brand=brand,
            sub_range=sub_range or None,
            sentiment=sentiment.strip().lower(),  # type: ignore[arg-type]
            notes=notes or None,
        )
        data = current_prof.model_dump(mode="json", exclude_none=True)
        affinities = list(data.get("brand_affinities", []))
        affinities[index] = rule.model_dump(mode="json", exclude_none=True)
        data["brand_affinities"] = affinities
        validated = ProfileConfig.model_validate(data)
        written = _write_yaml_text(path, validated.model_dump(mode="json", exclude_none=True))
    except (ValidationError, ValueError, ConfigError) as exc:
        return _render_brand_affinities_card(
            request,
            current_prof,
            affinity_ok=False,
            affinity_error=f"Validation failed: {exc}",
            status_code=422,
        )
    label = f"{rule.brand} {rule.sub_range}".strip() if rule.sub_range else rule.brand
    return _render_brand_affinities_card(
        request,
        validated,
        affinity_ok=True,
        affinity_message=f"Updated brand affinity rule '{label}' ({rule.sentiment}).",
        yaml_text=written,
    )


@app.post("/api/config/brand-affinities/{index}/delete", response_class=HTMLResponse)
def delete_brand_affinity_rule(
    request: Request,
    index: int,
):
    config_dir, _, _ = _get_paths(request)
    path = config_dir / "profile.yaml"
    current_prof = load_all_configs(config_dir).profile
    if index < 0 or index >= len(current_prof.brand_affinities):
        return _render_brand_affinities_card(
            request,
            current_prof,
            affinity_ok=False,
            affinity_error=f"Brand affinity rule index {index} not found.",
            status_code=404,
        )
    data = current_prof.model_dump(mode="json", exclude_none=True)
    affinities = list(data.get("brand_affinities", []))
    removed = affinities.pop(index)
    data["brand_affinities"] = affinities
    validated = ProfileConfig.model_validate(data)
    written = _write_yaml_text(path, validated.model_dump(mode="json", exclude_none=True))
    removed_label = (
        f"{removed['brand']} {removed['sub_range']}".strip()
        if removed.get("sub_range")
        else removed["brand"]
    )
    return _render_brand_affinities_card(
        request,
        validated,
        affinity_ok=True,
        affinity_message=f"Deleted brand affinity rule '{removed_label}'.",
        yaml_text=written,
    )


@app.post("/api/config/sources", response_class=HTMLResponse)
def update_sources_config(
    request: Request,
    yaml_text: Optional[str] = Form(None),
    cross_gender_enabled: Optional[str] = Form(None),
    allowed_womens_categories: Optional[str] = Form(None),
    allowed_womens_sizes: Optional[str] = Form(None),
    blocked_domains: Optional[str] = Form(None),
    add_source_name: Optional[str] = Form(None),
    add_source_url: Optional[str] = Form(None),
    add_source_type: Optional[str] = Form("crawl4ai"),
    add_source_tier: Optional[str] = Form("high_street"),
    toggle_source_name: Optional[str] = Form(None),
):
    config_dir, _, _ = _get_paths(request)
    path = config_dir / "sources.yaml"

    try:
        if yaml_text is not None:
            raw = yaml.safe_load(yaml_text)
            if not isinstance(raw, dict):
                raise ValueError("sources.yaml must be a top-level YAML mapping")
            validated = SourcesConfig.model_validate(raw)
            written = _write_yaml_text(path, validated.model_dump(mode="json", exclude_none=True))
        else:
            current = load_all_configs(config_dir).sources.model_dump(mode="json")
            if cross_gender_enabled is not None:
                current["cross_gender_rules"]["enabled"] = cross_gender_enabled.lower() in {
                    "true",
                    "1",
                    "on",
                    "yes",
                }
            if allowed_womens_categories is not None:
                current["cross_gender_rules"]["allowed_womens_categories"] = _split_csv(
                    allowed_womens_categories
                )
            if allowed_womens_sizes is not None:
                current["cross_gender_rules"]["allowed_womens_sizes"] = _split_csv(
                    allowed_womens_sizes
                )
            if blocked_domains is not None:
                current["blocked_domains"] = _split_csv(blocked_domains)
            if add_source_name and add_source_url:
                current["whitelisted_sources"].append(
                    {
                        "name": add_source_name.strip(),
                        "url": add_source_url.strip(),
                        "type": (add_source_type or "crawl4ai").strip(),
                        "tier": (add_source_tier or "high_street").strip(),
                        "enabled": True,
                    }
                )
            if toggle_source_name:
                target_name = toggle_source_name.strip().lower()
                for src in current["whitelisted_sources"]:
                    if src["name"].lower() == target_name:
                        src["enabled"] = not bool(src.get("enabled", True))
            validated = SourcesConfig.model_validate(current)
            written = _write_yaml_text(path, validated.model_dump(mode="json", exclude_none=True))
    except (yaml.YAMLError, ValidationError, ValueError, ConfigError) as exc:
        return _render_config_status(
            request, "sources", False, f"Validation failed: {exc}", status_code=422
        )

    return _render_config_status(
        request,
        "sources",
        True,
        f"Saved config/sources.yaml ({len(validated.active_sources)}/{len(validated.whitelisted_sources)} sources active).",
        yaml_text=written,
    )


@app.post("/api/config/discounts", response_class=HTMLResponse)
def update_discounts_config(
    request: Request,
    yaml_text: Optional[str] = Form(None),
    toggle_portal: Optional[str] = Form(None),
    add_brand: Optional[str] = Form(None),
    add_discount_pct: Optional[float] = Form(None),
    add_portal: Optional[str] = Form(None),
    add_applies_to_sale: Optional[str] = Form(None),
):
    config_dir, _, _ = _get_paths(request)
    path = config_dir / "discounts.yaml"

    try:
        if yaml_text is not None:
            raw = yaml.safe_load(yaml_text)
            if not isinstance(raw, dict):
                raise ValueError("discounts.yaml must be a top-level YAML mapping")
            validated = DiscountsConfig.model_validate(raw)
            written = _write_yaml_text(path, validated.model_dump(mode="json"))
        else:
            current = load_all_configs(config_dir).discounts.model_dump(mode="json")
            if toggle_portal:
                p_low = toggle_portal.strip().lower()
                for sp in current["student_portals"]:
                    if sp["provider"].lower() == p_low:
                        sp["active"] = not bool(sp.get("active", True))
            if add_brand and add_discount_pct is not None and add_portal:
                b_low = add_brand.strip().lower()
                applies_sale = (add_applies_to_sale or "").lower() in {"true", "1", "on", "yes"}
                updated_existing = False
                for rule in current["brand_discounts"]:
                    if rule["brand"].lower() == b_low:
                        rule["discount_pct"] = float(add_discount_pct)
                        rule["portal"] = add_portal.strip()
                        rule["applies_to_sale"] = applies_sale
                        updated_existing = True
                        break
                if not updated_existing:
                    current["brand_discounts"].append(
                        BrandDiscount(
                            brand=add_brand.strip(),
                            discount_pct=float(add_discount_pct),
                            portal=add_portal.strip(),
                            applies_to_sale=applies_sale,
                        ).model_dump(mode="json")
                    )
            validated = DiscountsConfig.model_validate(current)
            written = _write_yaml_text(path, validated.model_dump(mode="json"))
    except (yaml.YAMLError, ValidationError, ValueError, ConfigError) as exc:
        return _render_config_status(
            request, "discounts", False, f"Validation failed: {exc}", status_code=422
        )

    return _render_config_status(
        request,
        "discounts",
        True,
        f"Saved config/discounts.yaml ({len(validated.brand_discounts)} brand rules).",
        yaml_text=written,
    )


# ---------------------------------------------------------------------------
# Brands & Sources Studio (/sources + Resolver / Affinity / Rule APIs)
# ---------------------------------------------------------------------------
_STUDIO_SUBRANGE_BRANDS: tuple[tuple[str, str, str], ...] = (
    ("m&s autograph", "M&S", "Autograph"),
    ("marks & spencer autograph", "M&S", "Autograph"),
    ("m&s goodmove", "M&S", "GoodMove"),
    ("marks & spencer goodmove", "M&S", "GoodMove"),
    ("m&s blue harbour", "M&S", "Blue Harbour"),
    ("next self", "Next", "Self"),
    ("uniqlo airism", "Uniqlo", "AIRism"),
    ("uniqlo dry-ex", "Uniqlo", "DRY-EX"),
    ("uniqlo heattech", "Uniqlo", "Heattech"),
    ("nike acg", "Nike", "ACG"),
    ("adidas terrex", "Adidas", "Terrex"),
    ("adidas originals", "Adidas", "Originals"),
    ("polo ralph lauren", "Ralph Lauren", "Polo"),
)

_STUDIO_BRAND_CANONICAL: dict[str, str] = {
    "m&s": "M&S",
    "m & s": "M&S",
    "marks & spencer": "M&S",
    "marks and spencer": "M&S",
    "marksandspencer": "M&S",
    "abercrombie": "Abercrombie & Fitch",
    "abercrombie & fitch": "Abercrombie & Fitch",
    "abercrombie and fitch": "Abercrombie & Fitch",
    "lyle & scott": "Lyle & Scott",
    "lyle and scott": "Lyle & Scott",
    "tm lewin": "TM Lewin",
    "t.m. lewin": "TM Lewin",
    "t.m.lewin": "TM Lewin",
    "crew clothing": "Crew Clothing",
    "wax london": "Wax London",
    "percival": "Percival",
    "folk": "Folk Clothing",
    "folk clothing": "Folk Clothing",
    "boohooman": "boohooMAN",
    "under armour": "Under Armour",
    "new balance": "New Balance",
    "the north face": "The North Face",
    "carhartt wip": "Carhartt WIP",
    "charles tyrwhitt": "Charles Tyrwhitt",
    "massimo dutti": "Massimo Dutti",
    "moss bros": "Moss Bros",
    "fred perry": "Fred Perry",
    "ralph lauren": "Ralph Lauren",
    "uniqlo": "Uniqlo",
    "nike": "Nike",
    "adidas": "Adidas",
    "reiss": "Reiss",
    "cos": "COS",
    "arket": "Arket",
    "gymshark": "Gymshark",
    "castore": "Castore",
    "asics": "Asics",
    "canterbury": "Canterbury",
    "hollister": "Hollister",
    "barbour": "Barbour",
    "lululemon": "Lululemon",
    "patagonia": "Patagonia",
    "next": "Next",
}

_RULE_TYPE_LABELS: dict[str, str] = {
    "avoid_trait": "Avoid Trait",
    "prefer_trait": "Prefer Trait",
    "avoid_brand": "Avoid Brand",
    "avoid_category": "Avoid Category",
    "max_price_ratio": "Max Price Ratio",
}

_TIER_LABELS: dict[str, str] = {
    "high_end_high_street": "High-End High Street",
    "high_street": "High Street",
    "sportswear": "Sportswear",
    "specialist_sport": "Specialist Sport",
    "value_staple": "Value Staple",
    "discount_aggregator": "Discount Aggregator",
    "budget_trend": "Budget Trend",
}


def _parse_bool_flag(val: Any, default: bool = False) -> bool:
    if val is None:
        return default
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return bool(val)
    return str(val).strip().lower() in {"1", "true", "yes", "on"}


async def _read_flex_payload(request: Request) -> dict[str, Any]:
    payload: dict[str, Any] = {k: v for k, v in request.query_params.items()}
    ct = (request.headers.get("content-type") or "").lower()
    if "application/json" in ct:
        try:
            body = await request.json()
            if isinstance(body, dict):
                payload.update(body)
        except Exception:
            pass
    elif "application/x-www-form-urlencoded" in ct or "multipart/form-data" in ct:
        try:
            form = await request.form()
            for k, v in form.items():
                if isinstance(v, str):
                    payload[k] = v
        except Exception:
            pass
    else:
        raw_body = await request.body()
        if raw_body:
            try:
                body = json.loads(raw_body)
                if isinstance(body, dict):
                    payload.update(body)
            except Exception:
                pass
    return payload


def _split_studio_brand(raw_brand: Optional[str], title: str = "") -> tuple[str, str]:
    cleaned = re.sub(r"\s+", " ", (raw_brand or "").strip())
    if not cleaned and title:
        detected = detect_brand_from_text(title)
        cleaned = detected.strip()
    if not cleaned:
        return "", ""
    low = cleaned.lower()
    for pat, p_brand, sub_r in _STUDIO_SUBRANGE_BRANDS:
        if low == pat or pat in low:
            return p_brand, sub_r
    if low in _STUDIO_BRAND_CANONICAL:
        return _STUDIO_BRAND_CANONICAL[low], ""
    disp = canonical_brand_display(cleaned)
    low_disp = disp.lower()
    if low_disp in _STUDIO_BRAND_CANONICAL:
        return _STUDIO_BRAND_CANONICAL[low_disp], ""
    return disp, ""


def _studio_context(session: Session, config_dir: Path) -> dict[str, Any]:
    cfg = load_all_configs(config_dir)
    weights = _get_weights(session)

    # Discounts lookup
    active_portals = {
        sp.provider.strip().lower(): bool(sp.active)
        for sp in cfg.discounts.student_portals
    }

    def _portal_is_active(portal_str: str) -> bool:
        low_p = portal_str.lower()
        for p_name, is_act in active_portals.items():
            if p_name in low_p and is_act:
                return True
        return bool(any(active_portals.values()))

    discount_by_brand: dict[str, dict[str, Any]] = {}
    for bd in cfg.discounts.brand_discounts:
        canon_b, _ = _split_studio_brand(bd.brand)
        key_b = (canon_b or bd.brand).strip().lower()
        discount_by_brand[key_b] = {
            "brand": bd.brand,
            "discount_pct": bd.discount_pct,
            "portal": bd.portal,
            "applies_to_sale": bd.applies_to_sale,
            "portal_active": _portal_is_active(bd.portal),
        }

    # Wardrobe items aggregation
    wardrobe_items = session.scalars(select(WardrobeItem).order_by(WardrobeItem.id.asc())).all()
    owned_by_key: dict[tuple[str, str], list[int]] = {}
    owned_by_parent: dict[str, list[int]] = {}
    brand_display_names: dict[str, str] = {}

    for wi in wardrobe_items:
        p_brand, sub_r = _split_studio_brand(wi.brand, wi.name)
        if not p_brand:
            continue
        b_low = p_brand.lower()
        brand_display_names.setdefault(b_low, p_brand)
        rating_val = int(wi.rating or 4)
        owned_by_parent.setdefault(b_low, []).append(rating_val)
        owned_by_key.setdefault((b_low, sub_r.lower()), []).append(rating_val)

    # Products aggregation (for brand directory AND source health)
    all_products = session.scalars(select(Product).order_by(Product.id.asc())).all()
    live_products_by_parent: dict[str, list[Product]] = {}
    source_stats: dict[str, dict[str, Any]] = {}

    for prod in all_products:
        src_name = (prod.source_name or "").strip()
        if src_name:
            st = source_stats.setdefault(
                src_name,
                {
                    "total_count": 0,
                    "live_in_stock_count": 0,
                    "in_stock_scores": [],
                    "all_scores": [],
                    "last_seen": None,
                },
            )
            st["total_count"] += 1
            if prod.goodness_score is not None:
                st["all_scores"].append(float(prod.goodness_score))
            if prod.in_stock:
                st["live_in_stock_count"] += 1
                if prod.goodness_score is not None:
                    st["in_stock_scores"].append(float(prod.goodness_score))
            if prod.last_seen is not None:
                if st["last_seen"] is None or prod.last_seen > st["last_seen"]:
                    st["last_seen"] = prod.last_seen

        if prod.in_stock:
            p_brand, _ = _split_studio_brand(prod.brand, prod.title)
            if p_brand:
                b_low = p_brand.lower()
                brand_display_names.setdefault(b_low, p_brand)
                live_products_by_parent.setdefault(b_low, []).append(prod)

    # Build Unified Preferred & Surfaced Brand Directory
    brand_cards: list[dict[str, Any]] = []
    pinned_keys: set[tuple[str, str]] = set()
    pinned_parents: set[str] = set()

    for rule in cfg.profile.brand_affinities:
        canon_brand, inferred_sub = _split_studio_brand(rule.brand)
        canon_brand = canon_brand or rule.brand.strip()
        sub_r = (rule.sub_range or inferred_sub or "").strip()
        b_low = canon_brand.lower()
        sr_low = sub_r.lower()
        key = (b_low, sr_low)
        pinned_keys.add(key)
        if not sr_low:
            pinned_parents.add(b_low)
        brand_display_names.setdefault(b_low, canon_brand)

        # Owned items matching this card
        if sr_low:
            ratings = list(owned_by_key.get(key, []))
            for wi in wardrobe_items:
                wi_parent, wi_sub = _split_studio_brand(wi.brand, wi.name)
                if wi_parent.lower() == b_low and wi_sub.lower() != sr_low:
                    if _term_matches(f"{wi.brand or ''} {wi.name}", sub_r):
                        ratings.append(int(wi.rating or 4))
        else:
            ratings = list(owned_by_parent.get(b_low, []))

        # Live deals matching this card
        parent_prods = live_products_by_parent.get(b_low, [])
        if sr_low:
            matched_prods = [
                p
                for p in parent_prods
                if _term_matches(
                    f"{p.title or ''} {p.brand or ''} {p.source_name or ''} {p.url or ''}",
                    sub_r,
                )
            ]
        else:
            matched_prods = list(parent_prods)
            # Also scan all in-stock products by brand alias matching in case Product.brand differs
            for prod in all_products:
                if not prod.in_stock or prod in matched_prods:
                    continue
                hay = f"{prod.brand or ''} {prod.title or ''} {prod.source_name or ''}".lower()
                if _brand_matches(hay, canon_brand):
                    matched_prods.append(prod)

        owned_count = len(ratings)
        avg_rating = round(sum(ratings) / owned_count, 1) if owned_count else None
        live_deals = len(matched_prods)
        g_vals = [float(p.goodness_score) for p in matched_prods if p.goodness_score is not None]
        avg_goodness = round(sum(g_vals) / len(g_vals), 1) if g_vals else None

        boost = (
            float(rule.boost)
            if getattr(rule, "boost", None) is not None
            else _AFFINITY_DELTA.get(rule.sentiment, 0.0)
        )

        why_pills: list[dict[str, str]] = []
        sent_label = rule.sentiment.title()
        sent_tone = (
            "indigo"
            if rule.sentiment == "love"
            else ("emerald" if rule.sentiment == "like" else "rose")
        )
        why_pills.append(
            {"text": f"Pinned {sent_label} ({boost:+g})", "tone": sent_tone}
        )
        if owned_count:
            why_pills.append(
                {
                    "text": f"{owned_count} owned item{'s' if owned_count != 1 else ''} ({avg_rating:.1f}★)",
                    "tone": "amber",
                }
            )
        if live_deals:
            why_pills.append(
                {
                    "text": f"{live_deals} live deal{'s' if live_deals != 1 else ''}",
                    "tone": "slate",
                }
            )

        brand_cards.append(
            {
                "brand": canon_brand,
                "sub_range": sub_r,
                "display_name": f"{canon_brand} · {sub_r}" if sub_r else canon_brand,
                "is_pinned": True,
                "sentiment": rule.sentiment,
                "boost": boost,
                "notes": rule.notes or "",
                "owned_count": owned_count,
                "avg_rating": avg_rating,
                "live_deals": live_deals,
                "avg_goodness": avg_goodness,
                "student_discount": discount_by_brand.get(b_low),
                "why_pills": why_pills,
                "why_summary": " • ".join(p["text"] for p in why_pills),
            }
        )

    # Surface non-pinned owned & active catalog brands
    extra_brand_keys = (set(owned_by_parent) | set(live_products_by_parent)) - pinned_parents
    for b_low in sorted(extra_brand_keys):
        disp_brand = brand_display_names.get(b_low, canonical_brand_display(b_low))
        ratings = owned_by_parent.get(b_low, [])
        matched_prods = live_products_by_parent.get(b_low, [])
        owned_count = len(ratings)
        live_deals = len(matched_prods)
        if owned_count == 0 and live_deals == 0:
            continue
        avg_rating = round(sum(ratings) / owned_count, 1) if owned_count else None
        g_vals = [float(p.goodness_score) for p in matched_prods if p.goodness_score is not None]
        avg_goodness = round(sum(g_vals) / len(g_vals), 1) if g_vals else None

        why_pills = []
        if owned_count:
            why_pills.append(
                {
                    "text": f"{owned_count} owned item{'s' if owned_count != 1 else ''} ({avg_rating:.1f}★)",
                    "tone": "amber",
                }
            )
        if live_deals:
            why_pills.append(
                {
                    "text": f"{live_deals} live deal{'s' if live_deals != 1 else ''}",
                    "tone": "slate",
                }
            )
        brand_cards.append(
            {
                "brand": disp_brand,
                "sub_range": "",
                "display_name": disp_brand,
                "is_pinned": False,
                "sentiment": None,
                "boost": None,
                "notes": "",
                "owned_count": owned_count,
                "avg_rating": avg_rating,
                "live_deals": live_deals,
                "avg_goodness": avg_goodness,
                "student_discount": discount_by_brand.get(b_low),
                "why_pills": why_pills,
                "why_summary": " • ".join(p["text"] for p in why_pills),
            }
        )

    def _brand_sort_key(card: dict[str, Any]) -> tuple:
        if card["is_pinned"]:
            sent_rank = 0 if card["sentiment"] == "love" else (1 if card["sentiment"] == "like" else 4)
            boost_key = -(card["boost"] or 0.0)
        elif card["owned_count"] > 0:
            sent_rank = 2
            boost_key = 0.0
        else:
            sent_rank = 3
            boost_key = 0.0
        return (
            sent_rank,
            boost_key,
            -card["owned_count"],
            -(card["avg_rating"] or 0.0),
            -card["live_deals"],
            card["display_name"].lower(),
        )

    brand_cards.sort(key=_brand_sort_key)

    # Build Source Health Cards
    source_cards: list[dict[str, Any]] = []
    for src in cfg.sources.whitelisted_sources:
        st = source_stats.get(src.name, {})
        total_cnt = int(st.get("total_count", 0))
        live_cnt = int(st.get("live_in_stock_count", 0))
        scores = st.get("in_stock_scores") or st.get("all_scores") or []
        avg_g = round(sum(scores) / len(scores), 1) if scores else None
        last_seen = st.get("last_seen")
        blocked = is_blocked_domain(str(src.url), cfg.sources.blocked_domains)
        if blocked:
            status = "blocked"
            status_label = "Blocked"
        elif not src.enabled:
            status = "disabled"
            status_label = "Disabled"
        elif total_cnt > 0:
            status = "active"
            status_label = "Active"
        else:
            status = "ready"
            status_label = "Awaiting Scrape"

        scrape_method = (
            "Shopify JSON" if src.type in ("shopify", "shopify_or_crawl") else "SPA Browser"
        )
        tier_label = _TIER_LABELS.get(src.tier, src.tier.replace("_", " ").title())
        source_cards.append(
            {
                "name": src.name,
                "url": str(src.url),
                "domain": src.domain,
                "type": src.type,
                "scrape_method": scrape_method,
                "tier": src.tier,
                "tier_label": tier_label,
                "gender": src.gender or "mixed",
                "enabled": bool(src.enabled),
                "is_blocked": blocked,
                "status": status,
                "status_label": status_label,
                "live_in_stock_count": live_cnt,
                "total_count": total_cnt,
                "avg_goodness": avg_g,
                "last_scraped": last_seen.strftime("%b %d, %H:%M") if last_seen else "Never scraped",
            }
        )

    # Active Pass & Teach Rules
    raw_rules = session.scalars(
        select(LearnedPreferenceRule).order_by(
            LearnedPreferenceRule.created_at.desc(),
            LearnedPreferenceRule.id.desc(),
        )
    ).all()
    learned_rules = [
        {
            "id": r.id,
            "rule_type": r.rule_type,
            "type_label": _RULE_TYPE_LABELS.get(r.rule_type, r.rule_type.replace("_", " ").title()),
            "target_value": r.target_value,
            "weight": float(r.weight),
            "source_text": r.source_text or "",
            "created_label": r.created_at.strftime("%b %d, %H:%M") if r.created_at else "",
        }
        for r in raw_rules
    ]

    summary = {
        "pinned_count": len(cfg.profile.brand_affinities),
        "surfaced_count": len(brand_cards),
        "active_sources": len(cfg.sources.active_sources),
        "total_sources": len(cfg.sources.whitelisted_sources),
        "live_deals_total": sum(c["live_in_stock_count"] for c in source_cards),
        "learned_rules_count": len(learned_rules),
    }

    return {
        **_nav_context("sources", weights, cfg),
        "cfg": cfg,
        "preferred_brands": brand_cards,
        "source_cards": source_cards,
        "learned_rules": learned_rules,
        "summary": summary,
    }


@app.get("/sources", response_class=HTMLResponse)
def sources_studio_page(request: Request, session: Session = Depends(get_db)):
    config_dir, _, _ = _get_paths(request)
    ctx = _studio_context(session, config_dir)
    return templates.TemplateResponse(request=request, name="sources.html", context=ctx)


@app.post("/api/brands/add")
async def api_add_brand(
    request: Request,
    session: Session = Depends(get_db),
):
    payload = await _read_flex_payload(request)
    user_input = str(
        payload.get("user_input") or payload.get("query") or payload.get("brand") or ""
    ).strip()
    if not user_input:
        return JSONResponse({"ok": False, "detail": "user_input is required"}, status_code=422)

    affinity_raw = str(payload.get("affinity") or payload.get("sentiment") or "love").strip().lower()
    if affinity_raw not in {"love", "like", "dislike"}:
        return JSONResponse(
            {"ok": False, "detail": "affinity must be 'love', 'like', or 'dislike'"},
            status_code=422,
        )

    explicit_boost: Optional[float] = None
    if payload.get("boost") not in (None, ""):
        try:
            explicit_boost = float(payload["boost"])
        except (TypeError, ValueError):
            return JSONResponse({"ok": False, "detail": "boost must be numeric"}, status_code=422)

    add_source = _parse_bool_flag(payload.get("add_source"), False)
    scrape_now = _parse_bool_flag(payload.get("scrape_now"), add_source)
    notes_override = str(payload.get("notes") or "").strip()

    config_dir, anchor_dir, cache_path = _get_paths(request)
    engine = _get_engine(request)

    resolved = await asyncio.to_thread(
        resolve_brand_and_subrange,
        user_input,
        affinity=affinity_raw,
        probe_urls=bool(add_source),
    )

    canonical_brand = str(resolved.get("canonical_brand") or user_input).strip()
    sub_range = str(resolved.get("sub_range") or "").strip()
    boost_val = (
        explicit_boost
        if explicit_boost is not None
        else float(resolved.get("suggested_boost", _AFFINITY_DELTA.get(affinity_raw, 12.0)))
    )
    notes_val = notes_override or str(resolved.get("rationale") or "").strip() or None

    cfg = load_all_configs(config_dir)
    profile_path = config_dir / "profile.yaml"
    prof_data = cfg.profile.model_dump(mode="json", exclude_none=True)
    affinities = list(prof_data.get("brand_affinities", []))

    try:
        new_rule = BrandAffinity(
            brand=canonical_brand,
            sub_range=sub_range or None,
            sentiment=affinity_raw,  # type: ignore[arg-type]
            boost=boost_val,
            notes=notes_val,
        )
    except ValidationError as exc:
        return JSONResponse({"ok": False, "detail": str(exc)}, status_code=422)

    rule_dict = new_rule.model_dump(mode="json", exclude_none=True)
    target_key = (canonical_brand.lower(), sub_range.lower())
    match_idx = next(
        (
            i
            for i, item in enumerate(affinities)
            if (
                (_split_studio_brand(item.get("brand"))[0] or str(item.get("brand") or "")).strip().lower(),
                str(item.get("sub_range") or "").strip().lower(),
            )
            == target_key
        ),
        None,
    )
    if match_idx is not None:
        affinities[match_idx] = rule_dict
        action_verb = "Updated"
    else:
        affinities.append(rule_dict)
        action_verb = "Added"

    prof_data["brand_affinities"] = affinities
    validated_profile = ProfileConfig.model_validate(prof_data)
    _write_yaml_text(
        profile_path,
        validated_profile.model_dump(mode="json", exclude_none=True),
    )

    source_added: Optional[dict[str, Any]] = None
    scraped_info: Optional[dict[str, Any]] = None
    if add_source:
        sources_cfg = load_all_configs(config_dir).sources
        verified_cands = [
            c for c in (resolved.get("candidate_sale_urls") or []) if c.get("verified")
        ]
        if verified_cands:
            best_cand = verified_cands[0]
            cand_url = str(best_cand["url"]).strip()
            if not is_blocked_domain(cand_url, sources_cfg.blocked_domains):
                norm_cand = cand_url.rstrip("/").lower()
                existing_src = next(
                    (
                        s
                        for s in sources_cfg.whitelisted_sources
                        if str(s.url).rstrip("/").lower() == norm_cand
                    ),
                    None,
                )
                target_source_name: Optional[str] = None
                if existing_src is None:
                    base_name = (
                        f"{canonical_brand} {sub_range} Sale".strip()
                        if sub_range
                        else f"{canonical_brand} Mens Sale"
                    )
                    existing_names = {s.name.lower() for s in sources_cfg.whitelisted_sources}
                    candidate_name = base_name
                    suffix = 2
                    while candidate_name.lower() in existing_names:
                        candidate_name = f"{base_name} ({suffix})"
                        suffix += 1

                    src_payload = sources_cfg.model_dump(mode="json", exclude_none=True)
                    src_payload["whitelisted_sources"].append(
                        {
                            "name": candidate_name,
                            "url": cand_url,
                            "type": best_cand["scrape_type"],
                            "tier": resolved.get("tier") or "high_street",
                            "enabled": True,
                            "gender": "mens",
                        }
                    )
                    validated_sources = SourcesConfig.model_validate(src_payload)
                    _write_yaml_text(
                        config_dir / "sources.yaml",
                        validated_sources.model_dump(mode="json", exclude_none=True),
                    )
                    target_source_name = candidate_name
                    source_added = {
                        "name": candidate_name,
                        "url": cand_url,
                        "type": best_cand["scrape_type"],
                        "tier": resolved.get("tier") or "high_street",
                    }
                    sources_cfg = validated_sources
                else:
                    target_source_name = existing_src.name

                if scrape_now and target_source_name:
                    target_src_obj = next(
                        (s for s in sources_cfg.whitelisted_sources if s.name == target_source_name),
                        None,
                    )
                    if target_src_obj is not None:
                        async with Ingestor(
                            sources_cfg=sources_cfg,
                            engine=engine,
                            max_shopify_pages=1,
                            max_products_per_source=40,
                            detail_fabric_limit=10,
                        ) as ing:
                            res = await ing.ingest_source(target_src_obj, hydrate_fabric=True)
                        scraped_info = {
                            "name": res.source_name,
                            "status": res.status,
                            "scraped": res.scraped,
                            "saved": res.saved,
                            "note": res.note,
                        }
                        if res.saved > 0:
                            unembedded = session.scalars(
                                select(Product).where(
                                    Product.source_name == res.source_name,
                                    Product.embedding.is_(None),
                                )
                            ).all()
                            if unembedded:
                                embed_products_batch(
                                    unembedded, session=session, cache_path=cache_path
                                )

    cfg = load_all_configs(config_dir)
    _rescore_products_for_wardrobe(session, cfg)
    rescored_count = session.scalar(select(func.count()).select_from(Product)) or 0
    session.commit()

    display_label = f"{canonical_brand} {sub_range}".strip()
    return JSONResponse(
        {
            "ok": True,
            "action": action_verb.lower(),
            "resolved": resolved,
            "affinity": {
                "brand": canonical_brand,
                "sub_range": sub_range,
                "affinity": affinity_raw,
                "sentiment": affinity_raw,
                "boost": boost_val,
                "notes": notes_val or "",
            },
            "source_added": source_added,
            "scraped": scraped_info,
            "rescored_count": int(rescored_count),
            "message": f"{action_verb} {display_label} ({affinity_raw.title()} {boost_val:+g} G) and re-scored {rescored_count} items.",
        }
    )


@app.delete("/api/brands/affinity")
async def api_delete_brand_affinity(
    request: Request,
    session: Session = Depends(get_db),
):
    payload = await _read_flex_payload(request)
    brand = str(payload.get("brand") or "").strip()
    sub_range = str(payload.get("sub_range") or "").strip()
    if not brand:
        return JSONResponse({"ok": False, "detail": "brand is required"}, status_code=422)

    config_dir, _, _ = _get_paths(request)
    profile_path = config_dir / "profile.yaml"
    cfg = load_all_configs(config_dir)
    prof_data = cfg.profile.model_dump(mode="json", exclude_none=True)
    affinities = list(prof_data.get("brand_affinities", []))

    canon_target, inferred_sub = _split_studio_brand(brand)
    norm_sub = (sub_range or inferred_sub or "").strip().lower()
    target_brands = {brand.lower(), (canon_target or brand).lower()}

    idx = next(
        (
            i
            for i, item in enumerate(affinities)
            if (
                str(item.get("brand") or "").strip().lower() in target_brands
                or (_split_studio_brand(item.get("brand"))[0] or "").strip().lower() in target_brands
            )
            and str(item.get("sub_range") or "").strip().lower() == norm_sub
        ),
        None,
    )
    if idx is None:
        raise HTTPException(
            status_code=404,
            detail=f"Brand affinity '{brand}' ({sub_range or 'brand-wide'}) not found",
        )

    removed = affinities.pop(idx)
    prof_data["brand_affinities"] = affinities
    validated = ProfileConfig.model_validate(prof_data)
    _write_yaml_text(profile_path, validated.model_dump(mode="json", exclude_none=True))

    cfg = load_all_configs(config_dir)
    _rescore_products_for_wardrobe(session, cfg)
    session.commit()

    return JSONResponse(
        {
            "ok": True,
            "removed": {
                "brand": removed.get("brand"),
                "sub_range": removed.get("sub_range") or "",
            },
            "remaining": len(validated.brand_affinities),
        }
    )


@app.delete("/api/learned-rules/{rule_id}")
def api_delete_learned_rule(
    request: Request,
    rule_id: int,
    session: Session = Depends(get_db),
):
    rule = session.get(LearnedPreferenceRule, rule_id)
    if rule is None:
        raise HTTPException(status_code=404, detail=f"Learned rule {rule_id} not found")

    deleted_info = {
        "id": rule.id,
        "rule_type": rule.rule_type,
        "target_value": rule.target_value,
    }
    session.delete(rule)
    session.flush()

    config_dir, _, _ = _get_paths(request)
    cfg = load_all_configs(config_dir)
    _rescore_products_for_wardrobe(session, cfg)
    session.commit()

    remaining = session.scalar(select(func.count()).select_from(LearnedPreferenceRule)) or 0
    return JSONResponse(
        {
            "ok": True,
            "deleted_id": rule_id,
            "deleted": deleted_info,
            "remaining": int(remaining),
        }
    )


@app.post("/api/sources/toggle")
async def api_toggle_source(request: Request):
    payload = await _read_flex_payload(request)
    name = str(payload.get("name") or "").strip()
    if not name:
        return JSONResponse({"ok": False, "detail": "source name is required"}, status_code=422)

    config_dir, _, _ = _get_paths(request)
    path = config_dir / "sources.yaml"
    cfg = load_all_configs(config_dir)
    current = cfg.sources.model_dump(mode="json", exclude_none=True)

    target_low = name.lower()
    matched = None
    for src in current["whitelisted_sources"]:
        if src["name"].strip().lower() == target_low:
            src["enabled"] = not bool(src.get("enabled", True))
            matched = src
            break
    if matched is None:
        raise HTTPException(status_code=404, detail=f"Source '{name}' not found")

    validated = SourcesConfig.model_validate(current)
    _write_yaml_text(path, validated.model_dump(mode="json", exclude_none=True))
    return JSONResponse(
        {
            "ok": True,
            "name": matched["name"],
            "enabled": bool(matched["enabled"]),
            "active_sources": len(validated.active_sources),
            "total_sources": len(validated.whitelisted_sources),
        }
    )


@app.post("/api/sources/scrape")
async def api_scrape_source_now(
    request: Request,
    session: Session = Depends(get_db),
):
    payload = await _read_flex_payload(request)
    name = str(payload.get("name") or "").strip()
    if not name:
        return JSONResponse({"ok": False, "detail": "source name is required"}, status_code=422)

    config_dir, _, cache_path = _get_paths(request)
    engine = _get_engine(request)
    cfg = load_all_configs(config_dir)

    target_src = next(
        (s for s in cfg.sources.whitelisted_sources if s.name.strip().lower() == name.lower()),
        None,
    )
    if target_src is None:
        raise HTTPException(status_code=404, detail=f"Source '{name}' not found")
    if is_blocked_domain(str(target_src.url), cfg.sources.blocked_domains):
        return JSONResponse(
            {"ok": False, "detail": f"Source domain {target_src.domain} is blocked"},
            status_code=400,
        )

    async with Ingestor(
        sources_cfg=cfg.sources,
        engine=engine,
        max_shopify_pages=1,
        max_products_per_source=60,
        detail_fabric_limit=15,
    ) as ing:
        res = await ing.ingest_source(target_src, hydrate_fabric=True)

    if res.saved > 0:
        unembedded = session.scalars(
            select(Product).where(
                Product.source_name == target_src.name,
                Product.embedding.is_(None),
            )
        ).all()
        if unembedded:
            embed_products_batch(unembedded, session=session, cache_path=cache_path)

    _rescore_products_for_wardrobe(session, cfg)
    session.commit()

    return JSONResponse(
        {
            "ok": res.status == "ok",
            "name": target_src.name,
            "status": res.status,
            "scraped": res.scraped,
            "saved": res.saved,
            "note": res.note,
        }
    )


if __name__ == "__main__":  # pragma: no cover
    import uvicorn

    port = int(os.environ.get("WARDROBE_PORT", "8420"))
    uvicorn.run("app.main:app", host="127.0.0.1", port=port, reload=False)
