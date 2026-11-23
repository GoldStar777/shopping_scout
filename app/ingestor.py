"""Ingestion & price-history tracker (Milestone 2).

Two fetch paths, chosen per ``Source.type`` in ``config/sources.yaml``:

* ``shopify`` / ``shopify_or_crawl``
    1. Native Shopify feed via ``httpx``: ``<collection>/products.json`` (or
       ``/products.json`` for a store root), paginated.
    2. If ``httpx`` is refused (403/429/non-JSON), load the *same* JSON feed in
       headless Chromium via Crawl4AI.
    3. If the store has no JSON feed (404, headless storefronts like Gymshark),
       crawl the HTML listing with Crawl4AI and use the generic extractor.
* ``crawl4ai``
    Async Crawl4AI page load followed by the generic extractor, which reads (in
    order) embedded JSON product lists (``__NEXT_DATA__`` and other JSON
    script tags), schema.org JSON-LD, and finally plain HTML product cards.

Each scraped item then passes through:

* ``blocked_domains`` – a source or product URL on a blocked domain is never
  fetched or saved.
* ``cross_gender_rules`` – menswear and unisex items are kept. Women's items
  are kept only if their category is in ``allowed_womens_categories`` AND at
  least one available size matches ``allowed_womens_sizes``. Kids' items are
  dropped as out of scope.

Kept items are upserted into ``Product`` (keyed by canonical URL), and every
observation adds a ``PriceHistory`` row. ``get_90_day_low`` reads those rows.

This module never sends any personal profile data anywhere. The only outbound
requests are plain GETs to the whitelisted retail URLs. No anti-bot evasion is
attempted: if a site serves a block or challenge page, the source is reported
as ``blocked`` and skipped.
"""

from __future__ import annotations

import asyncio
import html as html_lib
import json
import logging
import os
import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Iterable, Optional
from urllib.parse import parse_qsl, urlencode, urljoin, urlparse, urlunparse

os.environ.setdefault("CRAWL4AI_NO_CLOUD_NOTICE", "1")

import httpx  # noqa: E402
from bs4 import BeautifulSoup  # noqa: E402
from sqlalchemy import func, select  # noqa: E402
from sqlalchemy.engine import Engine  # noqa: E402
from sqlalchemy.orm import Session  # noqa: E402

from app.config_loader import CrossGenderRules, Source, SourcesConfig, load_sources  # noqa: E402
from app.database import FeedbackAction, PriceHistory, Product, UserFeedback, init_db, utcnow  # noqa: E402

log = logging.getLogger(__name__)

USER_AGENT = "WardrobeScout/0.2 (personal price tracker; +https://github.com/)"
HTTP_TIMEOUT = 25.0
SHOPIFY_PAGE_LIMIT = 250


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------
@dataclass
class ScrapedProduct:
    title: str
    url: str
    source_name: str
    brand: Optional[str] = None
    image_url: Optional[str] = None
    current_price: Optional[float] = None
    rrp: Optional[float] = None
    currency: str = "GBP"
    sizes_available: list[str] = field(default_factory=list)
    fabric: Optional[str] = None
    category: str = "other"
    gender: str = "unknown"  # mens / womens / unisex / kids / unknown
    description: Optional[str] = None
    in_stock: bool = True
    tags: list[str] = field(default_factory=list)


@dataclass
class IngestResult:
    source_name: str
    status: str = "ok"  # ok / blocked / error / skipped
    method: str = ""  # shopify_json / shopify_json_via_browser / crawl4ai_html
    scraped: int = 0
    saved: int = 0
    created: int = 0
    updated: int = 0
    price_rows: int = 0
    truncated: bool = False
    reconciled_oos: int = 0
    rejected: dict[str, int] = field(default_factory=dict)
    message: str = ""

    def reject(self, reason: str) -> None:
        self.rejected[reason] = self.rejected.get(reason, 0) + 1


def _as_utc(dt: datetime) -> datetime:
    """Normalize naive SQLite datetimes to UTC so arithmetic with utcnow() never fails."""
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


def _same_price(a: Optional[float], b: Optional[float]) -> bool:
    if a is None or b is None:
        return a is b
    return abs(float(a) - float(b)) < 1e-6


class SourceBlocked(Exception):
    """The site served an anti-bot / access-denied page. We do not evade it."""


class FeedUnavailable(Exception):
    """The store has no usable JSON feed at this URL."""


# ---------------------------------------------------------------------------
# Text helpers: prices, fabric, categories, gender, sizes
# ---------------------------------------------------------------------------
_PRICE_RE = re.compile(r"(?:£|GBP\s?)\s*(\d{1,5}(?:[.,]\d{3})*(?:\.\d{1,2})?)")
_FIBRES = (
    "recycled polyester|organic cotton|supima cotton|pima cotton|merino wool|lambswool|"
    "cashmere|polyester|elastane|spandex|lycra|cotton|nylon|polyamide|wool|merino|viscose|"
    "lyocell|tencel|modal|linen|silk|acrylic|leather|suede|polyurethane|rubber|"
    "mesh|bamboo|hemp|ramie|cupro|acetate|down|feather|textile|synthetic"
)
_COMPOSITION_RE = re.compile(
    rf"\b(\d{{1,3}})\s?%\s?((?:{_FIBRES})(?:\s(?:fibres?|fiber))?)\b", re.IGNORECASE
)
_FABRIC_KEYWORD_RE = re.compile(
    r"\b(merino|cashmere|linen|organic cotton|pure cotton|airism|dry-ex|heattech|interlock|"
    r"ponte|fleece|french terry|terry|jersey|pique|piqué|twill|denim|corduroy|seersucker|oxford|"
    r"mesh|nylon|polyester|cotton|wool|leather|suede|gore-tex|softshell|ripstop|woven|knit|"
    r"scuba|elastane|spandex|lycra|modal|viscose|canvas|down|borg|sherpa)\b",
    re.IGNORECASE,
)

# Order matters: the first matching rule wins ("T-Shirt" before "Shirt", etc.).
_CATEGORY_RULES: list[tuple[str, re.Pattern[str]]] = [
    ("footwear", re.compile(r"\b(trainers?|sneakers?|shoes?|boots?|loafers?|sandals?|sliders?|slides|footwear|plimsolls?|derbys?|brogues?|mules?)\b", re.I)),
    ("underwear", re.compile(r"\b(socks?|boxers?|briefs?|trunks|underwear|thongs?)\b", re.I)),
    ("accessories", re.compile(r"\b(bags?|backpacks?|holdalls?|caps?|hats?|beanies?|belts?|scarf|scarves|gloves?|bottles?|wallets?|headbands?|wristbands?|sunglasses|towels?|gift card|keyrings?|accessor(?:y|ies))\b", re.I)),
    ("equipment", re.compile(r"\b(rackets?|racquets?|strings?|shuttlecocks?|shuttles|grips?|balls?|nets?|bats?|dumbbells?|kettlebells?|resistance bands?|equipment)\b", re.I)),
    ("outerwear", re.compile(r"\b(jackets?|coats?|gilets?|parkas?|puffers?|windbreakers?|windcheaters?|anoraks?|harringtons?|overcoats?|trench|macs?|shackets?|bombers?|blazers?|outerwear|rain ?shells?|waterproofs?)\b", re.I)),
    ("sweatshirt_hoodie", re.compile(r"\b(hoodies?|hoody|sweatshirts?|sweats?|crew ?necks? sweat|pullovers?|fleeces?)\b", re.I)),
    ("knitwear_top", re.compile(r"\b(jumpers?|sweaters?|knit(?:ted|wear)?|cardigans?|half[- ]zips?|quarter[- ]zips?|1/4 zips?|funnel neck)\b", re.I)),
    ("polo", re.compile(r"\bpolos?\b", re.I)),
    ("tshirt", re.compile(r"\b(t-?shirts?|tees?|tanks?|vests?|stringers?|ss tops?|ls tops?|long sleeve tops?|tops?)\b|t_shirt", re.I)),
    ("shirt", re.compile(r"\b(shirts?|overshirts?|oxfords?)\b", re.I)),
    ("jeans", re.compile(r"\b(jeans?|denims?)\b", re.I)),
    ("chinos", re.compile(r"\bchinos?\b", re.I)),
    ("track_pants", re.compile(r"\b(joggers?|track ?pants?|sweat ?pants?|tracksuit bottoms?|track bottoms?|leggings?|tights|trackpants?|bottoms)\b", re.I)),
    ("shorts", re.compile(r"\bshorts\b", re.I)),
    ("smart_trousers", re.compile(r"\b(trousers?|pants|slacks)\b", re.I)),
    ("base_layer", re.compile(r"\b(base ?layers?|compression|thermals?)\b", re.I)),
    ("tracksuit", re.compile(r"\b(tracksuits?|co-?ords?)\b", re.I)),
]

_WOMENS_RE = re.compile(r"\b(women'?s?|womens|ladies|ladys?|female|wmns)\b", re.I)
_MENS_RE = re.compile(r"\b(men'?s?|mens|male|gents?)\b", re.I)
_KIDS_RE = re.compile(r"\b(kids?|junior'?s?|juniors|boys?|girls?|youth|infants?|toddlers?|baby|babies|children'?s?)\b", re.I)
_UNISEX_RE = re.compile(r"\bunisex\b", re.I)

_LETTER_SIZES = {
    "xxxs": "3XS", "xxs": "XXS", "2xs": "XXS", "xs": "XS", "extra small": "XS",
    "s": "S", "small": "S", "m": "M", "medium": "M", "l": "L", "large": "L",
    "xl": "XL", "extra large": "XL", "x-large": "XL", "xxl": "XXL", "2xl": "XXL",
    "xx-large": "XXL", "xxxl": "3XL", "3xl": "3XL", "4xl": "4XL",
}


def classify_category(*texts: Optional[str]) -> str:
    blob = " ".join(t for t in texts if t)
    for name, rx in _CATEGORY_RULES:
        if rx.search(blob):
            return name
    return "other"


def detect_gender(explicit: Any = None, *texts: Optional[str], default: str = "unknown") -> str:
    """Resolve gender from an explicit field (``["m"]``, ``"female"``) then free text."""
    vals: list[str] = []
    if isinstance(explicit, (list, tuple, set)):
        vals = [str(v).strip().lower() for v in explicit]
    elif explicit:
        vals = [str(explicit).strip().lower()]
    if vals:
        g = set()
        for v in vals:
            if v in {"m", "men", "mens", "male", "man", "men's"}:
                g.add("mens")
            elif v in {"f", "w", "women", "womens", "female", "woman", "women's", "ladies"}:
                g.add("womens")
            elif v in {"u", "unisex"}:
                g.add("unisex")
            elif v in {"k", "kids", "boys", "girls", "junior", "youth"}:
                g.add("kids")
        if "unisex" in g or {"mens", "womens"} <= g:
            return "unisex"
        if len(g) == 1:
            return g.pop()
    blob = " ".join(t for t in texts if t)
    if _UNISEX_RE.search(blob):
        return "unisex"
    if _KIDS_RE.search(blob):
        return "kids"
    w, m = bool(_WOMENS_RE.search(blob)), bool(_MENS_RE.search(blob))
    if w and m:
        return "unisex"
    if w:
        return "womens"
    if m:
        return "mens"
    return default


def source_default_gender(source: Source) -> str:
    explicit = getattr(source, "gender", None)
    if explicit in {"mens", "womens", "unisex", "unknown"}:
        return explicit
    u = str(source.url).lower()
    if re.search(r"(women|womens|ladies)", u):
        return "womens"
    if re.search(r"(?<!wo)(\bmen\b|/men|mens|gender-men|=men)", u):
        return "mens"
    return "unknown"


def normalize_size_tokens(size: str, category: str = "") -> set[str]:
    """Map a raw size label to comparable tokens, e.g. ``'UK 8 / EU 42'`` → ``{'UK8','EU42'}``."""
    s = html_lib.unescape(str(size)).strip().lower().replace("½", ".5").replace(",", ".")
    s = re.sub(r"\s+", " ", s)
    toks: set[str] = set()
    for m in re.finditer(r"\buk\s?(\d{1,2}(?:\.5)?)\b", s):
        toks.add(f"UK{float(m.group(1)):g}")
    for m in re.finditer(r"\beu\s?(\d{2}(?:\.5)?)(?:\s?\d/3)?\b", s):
        toks.add(f"EU{float(m.group(1)):g}")
    head = re.split(r"[ /(\-]", s, maxsplit=1)[0] if s else ""
    for key in (s, head):
        if key in _LETTER_SIZES:
            toks.add(_LETTER_SIZES[key])
            break
    if not toks:
        m = re.fullmatch(r"(\d{1,2}(?:\.5)?)", s)
        if m:
            n = float(m.group(1))
            if category == "footwear" and 2 <= n <= 14:
                toks.add(f"UK{n:g}")
            elif 34 <= n <= 50 and category == "footwear":
                toks.add(f"EU{n:g}")
    return toks


def extract_fabric(*texts: Optional[str]) -> Optional[str]:
    """Return a composition string like ``'88% Polyester, 12% Elastane'`` if found."""
    for raw in texts:
        if not raw:
            continue
        text = _html_to_text(raw)
        comp: list[str] = []
        seen: set[str] = set()
        for m in _COMPOSITION_RE.finditer(text):
            part = f"{int(m.group(1))}% {m.group(2).strip().title()}"
            if part.lower() not in seen:
                seen.add(part.lower())
                comp.append(part)
        if comp:
            return ", ".join(comp)[:500]
    for raw in texts:
        if not raw:
            continue
        kws: list[str] = []
        for m in _FABRIC_KEYWORD_RE.finditer(_html_to_text(raw)):
            k = m.group(1).lower()
            if k not in kws:
                kws.append(k)
        if kws:
            return ", ".join(kws[:5])
    return None


def _html_to_text(raw: str) -> str:
    if "<" in raw and ">" in raw:
        raw = BeautifulSoup(raw, "html.parser").get_text(" ")
    return re.sub(r"\s+", " ", html_lib.unescape(raw)).strip()


def _to_price(v: Any) -> Optional[float]:
    if v is None or isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v) if v > 0 else None
    if isinstance(v, str):
        m = _PRICE_RE.search(v) or re.search(r"(\d{1,5}(?:\.\d{1,2})?)", v.replace(",", ""))
        if m:
            try:
                f = float(m.group(1).replace(",", ""))
                return f if f > 0 else None
            except ValueError:
                return None
    if isinstance(v, dict):
        for k in ("amount", "value", "price", "current", "now", "min", "minPrice", "gross"):
            if k in v:
                p = _to_price(v[k])
                if p is not None:
                    return p
    return None


def _abs_url(u: Optional[str], base: str) -> Optional[str]:
    if not u or not isinstance(u, str):
        return None
    u = u.strip()
    if u.startswith("//"):
        return "https:" + u
    return urljoin(base, u)


_KEEP_QUERY_KEYS = {"color", "colour", "variant", "pid", "id", "style"}


def canonical_url(u: str) -> str:
    p = urlparse(u)
    q = [(k, v) for k, v in parse_qsl(p.query) if k.lower() in _KEEP_QUERY_KEYS]
    return urlunparse((p.scheme or "https", p.netloc.lower(), p.path.rstrip("/") or "/", "", urlencode(q), ""))


def domain_of(u: str) -> str:
    return (urlparse(u).hostname or "").lower()


def is_blocked_domain(u: str, blocked: Iterable[str]) -> bool:
    d = domain_of(u)
    for b in blocked:
        b = b.lower().strip().lstrip(".")
        if b and (d == b or d.endswith("." + b)):
            return True
    return False


_BRAND_OVERRIDES = {
    "marksandspencer": "M&S", "uniqlo": "Uniqlo", "gymshark": "Gymshark", "castore": "Castore",
    "reiss": "Reiss", "abercrombie": "Abercrombie & Fitch", "underarmour": "Under Armour",
    "boohooman": "boohooMAN", "sportsdirect": "Sports Direct", "centralsports": "Central Sports",
    "crewclothing": "Crew Clothing", "lyleandscott": "Lyle & Scott", "tmlewin": "T.M.Lewin",
    "percivalclo": "Percival", "folkclothing": "Folk",
}


def default_brand(source: Source) -> str:
    parts = source.domain.split(".")
    label = next((p for p in parts if p not in {"www", "uk", "shop", "store", "eu", "gb"}), parts[0])
    return _BRAND_OVERRIDES.get(label, label.title())


def _clean_brand(b: Any) -> Optional[str]:
    if isinstance(b, dict):
        b = b.get("name") or b.get("title")
    if isinstance(b, list):
        b = b[0] if b else None
    if not b or not isinstance(b, str):
        return None
    return b.split("|")[0].strip()[:120] or None


# ---------------------------------------------------------------------------
# Rule enforcement
# ---------------------------------------------------------------------------
class RuleEngine:
    """Applies ``cross_gender_rules`` + ``blocked_domains`` to scraped items."""

    def __init__(self, cfg: SourcesConfig):
        self.rules: CrossGenderRules = cfg.cross_gender_rules
        self.blocked = list(cfg.blocked_domains)
        self.allowed_cats: set[str] = set()
        for term in self.rules.allowed_womens_categories:
            self.allowed_cats.add(term.lower())
            c = classify_category(term)
            if c != "other":
                self.allowed_cats.add(c)
        self.allowed_size_tokens: set[str] = set()
        for s in self.rules.allowed_womens_sizes:
            self.allowed_size_tokens |= normalize_size_tokens(s, "footwear")

    def matching_womens_sizes(self, p: ScrapedProduct) -> list[str]:
        return [
            s for s in p.sizes_available
            if normalize_size_tokens(s, p.category) & self.allowed_size_tokens
        ]

    def evaluate(self, p: ScrapedProduct) -> Optional[str]:
        """Return a rejection reason, or ``None`` if the item may be saved."""
        if is_blocked_domain(p.url, self.blocked):
            return "blocked_domain"
        if p.gender == "kids":
            return "kids_item"
        if p.gender != "womens":
            return None
        if not self.rules.enabled:
            return "womens_rules_disabled"
        if p.category.lower() not in self.allowed_cats:
            return "womens_category_not_allowed"
        fits = self.matching_womens_sizes(p)
        if not fits:
            return "womens_size_not_allowed"
        p.tags = sorted(set(p.tags) | {"cross_gender:womens", "cross_gender_fits:" + "|".join(fits)})
        return None


# ---------------------------------------------------------------------------
# Shopify JSON parsing
# ---------------------------------------------------------------------------
def shopify_feed_url(source_url: str, page: int = 1) -> str:
    p = urlparse(source_url)
    path = p.path.rstrip("/")
    m = re.search(r"(/collections/[^/]+(?:/[^/]+)?)", path)
    base_path = (m.group(1) if m else "") + "/products.json"
    q = urlencode({"limit": SHOPIFY_PAGE_LIMIT, "page": page})
    return urlunparse((p.scheme or "https", p.netloc, base_path, "", q, ""))


def parse_shopify_products(data: dict, source: Source) -> list[ScrapedProduct]:
    base = f"https://{urlparse(str(source.url)).netloc}"
    default_g = source_default_gender(source)
    out: list[ScrapedProduct] = []
    for prod in data.get("products") or []:
        try:
            handle = prod.get("handle")
            title = (prod.get("title") or "").strip()
            if not handle or not title:
                continue
            variants = prod.get("variants") or []
            options = prod.get("options") or []
            size_idx = next(
                (i for i, o in enumerate(options)
                 if isinstance(o, dict) and re.search(r"size", str(o.get("name", "")), re.I)),
                None,
            )
            avail = [v for v in variants if v.get("available", True)]
            pool = avail or variants
            prices = [p for p in (_to_price(v.get("price")) for v in pool) if p]
            compares = [p for p in (_to_price(v.get("compare_at_price")) for v in pool) if p]
            price = min(prices) if prices else None
            rrp = max(compares) if compares else None
            if price is not None and (rrp is None or rrp < price):
                rrp = price
            sizes: list[str] = []
            if size_idx is not None:
                key = f"option{size_idx + 1}"
                for v in avail:
                    val = v.get(key)
                    if val and val not in sizes:
                        sizes.append(str(val))
            tags = prod.get("tags") or []
            if isinstance(tags, str):
                tags = [t.strip() for t in tags.split(",") if t.strip()]
            ptype = prod.get("product_type") or ""
            images = prod.get("images") or []
            img = images[0].get("src") if images and isinstance(images[0], dict) else None
            body = prod.get("body_html") or ""
            gender_tags = [t for t in tags if re.search(r"gender|^(mens?|womens?|unisex|ladies|kids)$", t, re.I)]
            out.append(ScrapedProduct(
                title=title,
                url=canonical_url(f"{base}/products/{handle}"),
                source_name=source.name,
                brand=_clean_brand(prod.get("vendor")) or default_brand(source),
                image_url=_abs_url(img, base),
                current_price=price,
                rrp=rrp,
                sizes_available=sizes,
                fabric=extract_fabric(body, " ".join(tags), title),
                category=classify_category(title, ptype, " ".join(tags)),
                gender=detect_gender(None, title, ptype, " ".join(gender_tags), default=default_g),
                description=_html_to_text(body)[:4000] or None,
                in_stock=bool(avail),
            ))
        except Exception as exc:  # one bad product must not sink the feed
            log.debug("skipping malformed Shopify product: %s", exc)
    return out


# ---------------------------------------------------------------------------
# Generic HTML / embedded-JSON extraction (standard retail pages)
# ---------------------------------------------------------------------------
_TITLE_KEYS = ("title", "name", "productName", "displayName", "product_name", "l1Name", "shortName")
_PRICE_HINT_KEYS = {"price", "prices", "currentPrice", "salePrice", "priceRange", "listPrice",
                    "lowestPrice", "offers", "pricing", "priceInfo", "nowPrice",
                    "dualPrice", "promo", "base", "discountedPrice", "minPrice"}
_CURRENT_KEYS = ("salePrice", "currentPrice", "nowPrice", "sellingPrice", "finalPrice",
                 "promoPrice", "promo", "discountedPrice", "minPrice", "priceMin",
                 "price", "current", "now", "sale", "lowestPrice")
_RRP_KEYS = ("compareAtPrice", "compare_at_price", "previousPrice", "wasPrice", "originalPrice",
             "rrp", "RRP", "regularPrice", "fullPrice", "strikethroughPrice", "was", "original",
             "highPrice", "basePrice", "base", "maxPrice", "priceMax")
_URL_KEYS = ("url", "productUrl", "product_url", "pdpUrl", "pdpLink", "seoUrl", "link", "href",
             "seoPath", "canonicalUrl", "path", "slug")


def _first(d: dict, keys: Iterable[str]) -> Any:
    for k in keys:
        if k in d and d[k] not in (None, "", [], {}):
            return d[k]
    return None


def _extract_prices(item: dict) -> tuple[Optional[float], Optional[float]]:
    containers = [item]
    for k in ("price", "prices", "pricing", "priceInfo", "offers", "priceRange", "dualPrice"):
        v = item.get(k)
        if isinstance(v, dict):
            containers.append(v)
        elif isinstance(v, list) and v and isinstance(v[0], dict):
            containers.append(v[0])
    current = rrp = None
    used_list_as_current = False
    for c in containers:
        if current is None:
            for k in _CURRENT_KEYS:
                if k in c and not isinstance(c[k], (dict, list)) or (k in c and k != "price"):
                    p = _to_price(c.get(k))
                    if p is not None:
                        current = p
                        break
        if rrp is None:
            p = _to_price(_first(c, _RRP_KEYS))
            if p is not None:
                rrp = p
    list_price = None
    for c in containers:
        if "listPrice" in c:
            list_price = _to_price(c["listPrice"])
            break
    if current is None and list_price is not None:
        current, used_list_as_current = list_price, True
    if current is None:
        for c in containers:
            if "base" in c:
                base_p = _to_price(c["base"])
                if base_p is not None:
                    current = base_p
                    break
    if (rrp is None and list_price is not None and not used_list_as_current
            and current is not None and list_price > current):
        rrp = list_price
    if current is not None and (rrp is None or rrp < current):
        rrp = current
    return current, rrp


def _pick_image_url(v: Any, base: str, depth: int = 0) -> Optional[str]:
    if depth > 4 or not v:
        return None
    if isinstance(v, str):
        s = v.strip()
        if s.startswith(("http", "//", "/")) and not s.startswith("data:"):
            return _abs_url(s, base)
        return None
    if isinstance(v, list):
        for elem in v:
            found = _pick_image_url(elem, base, depth + 1)
            if found:
                return found
        return None
    if isinstance(v, dict):
        for key in ("src", "url", "href", "contentUrl", "image", "imageUrl", "main", "sub"):
            if key in v:
                found = _pick_image_url(v[key], base, depth + 1)
                if found:
                    return found
        for sub_v in v.values():
            found = _pick_image_url(sub_v, base, depth + 1)
            if found:
                return found
    return None


def _extract_image(item: dict, base: str) -> Optional[str]:
    for k in ("featuredMedia", "featuredImage", "image", "imageUrl", "image_url", "img",
              "thumbnail", "primaryImage", "mainImage", "images", "media"):
        found = _pick_image_url(item.get(k), base)
        if found:
            return found
    return None


def _extract_sizes(item: dict) -> list[str]:
    sizes: list[str] = []

    def add(s: Any) -> None:
        if s is None:
            return
        s = str(s).strip()
        if s and s not in sizes:
            sizes.append(s)

    for k in ("availableSizes", "sizes", "sizeOptions", "variants", "skus"):
        v = item.get(k)
        if not isinstance(v, list):
            continue
        for e in v:
            if isinstance(e, dict):
                stock = _first(e, ("inStock", "available", "isAvailable", "in_stock", "displayFlag"))
                if stock is False:
                    continue
                add(_first(e, ("size", "sizeName", "label", "name", "displayName", "value", "option1", "code")))
            else:
                add(e)
        if sizes:
            return sizes
    v = item.get("sizeInStock")
    if isinstance(v, list):
        for e in v:
            add(e)
    return sizes


def _looks_like_product(d: dict) -> bool:
    if not isinstance(d, dict):
        return False
    has_title = any(isinstance(d.get(k), str) and d.get(k) for k in _TITLE_KEYS)
    has_price = any(k in d for k in _PRICE_HINT_KEYS)
    return has_title and has_price


def _find_product_lists(obj: Any, depth: int = 0) -> list[list[dict]]:
    found: list[list[dict]] = []
    if depth > 16:
        return found
    if isinstance(obj, list):
        dicts = [x for x in obj if isinstance(x, dict)]
        if len(dicts) >= 2 and sum(_looks_like_product(x) for x in dicts) >= max(2, len(dicts) // 2):
            found.append([x for x in dicts if _looks_like_product(x)])
        else:
            nodes = [x["node"] for x in dicts if isinstance(x.get("node"), dict)]
            if len(nodes) >= 2 and sum(_looks_like_product(n) for n in nodes) >= max(2, len(nodes) // 2):
                found.append([n for n in nodes if _looks_like_product(n)])
        for x in obj[:400]:
            found.extend(_find_product_lists(x, depth + 1))
    elif isinstance(obj, dict):
        if not _looks_like_product(obj):
            prods = [v for v in obj.values() if isinstance(v, dict) and _looks_like_product(v)]
            if len(prods) >= 2:
                found.append(prods)
        for v in obj.values():
            found.extend(_find_product_lists(v, depth + 1))
    return found


_INLINE_STATE_RE = re.compile(
    r"window\.(?:__INITIAL_STATE__|__APOLLO_STATE__|__PRELOADED_STATE__|__PRELOADED_DATA__|__NEXT_DATA__)\s*=\s*"
)
_JSON_SCRIPT_IDS = {
    "__NEXT_DATA__",
    "__APOLLO_STATE__",
    "__INITIAL_STATE__",
    "__PRELOADED_STATE__",
    "__NUXT_DATA__",
}


def _iter_json_blobs(soup: BeautifulSoup) -> Iterable[tuple[str, Any]]:
    decoder = json.JSONDecoder()
    for sc in soup.find_all("script"):
        typ = (sc.get("type") or "").lower()
        sc_id = sc.get("id") or ""
        raw = sc.string or sc.get_text() or ""
        if not raw.strip():
            continue
        if typ in ("application/json", "application/ld+json") or sc_id in _JSON_SCRIPT_IDS:
            try:
                yield typ or "application/json", json.loads(raw)
            except (ValueError, TypeError):
                pass
            continue
        if sc.get("src"):
            continue
        for m in _INLINE_STATE_RE.finditer(raw):
            try:
                obj, _ = decoder.raw_decode(raw, m.end())
                yield "application/json", obj
            except (ValueError, TypeError):
                continue


def _jsonld_products(data: Any) -> list[dict]:
    out: list[dict] = []
    stack = [data]
    while stack:
        cur = stack.pop()
        if isinstance(cur, list):
            stack.extend(cur)
        elif isinstance(cur, dict):
            t = cur.get("@type")
            types = t if isinstance(t, list) else [t]
            if any(x in ("Product", "ProductGroup") for x in types):
                out.append(cur)
            for k in ("@graph", "itemListElement", "item", "hasVariant", "mainEntity"):
                if k in cur:
                    stack.append(cur[k])
    return out


def _img_src(img: Any, base: str) -> Optional[str]:
    if not img:
        return None
    for attr in ("src", "data-src", "data-lazy-src", "data-original"):
        val = img.get(attr)
        if isinstance(val, str) and val.strip() and not val.strip().startswith("data:"):
            return _abs_url(val.strip(), base)
    srcset = img.get("srcset") or img.get("data-srcset") or ""
    if isinstance(srcset, str) and srcset.strip():
        first = srcset.strip().split(",")[0].strip().split(" ")[0]
        if first and not first.startswith("data:"):
            return _abs_url(first, base)
    return None


def _dom_card_images(soup: BeautifulSoup, base: str) -> dict[str, str]:
    """Map canonical product-path → first image inside its card (for JSON items lacking images)."""
    out: dict[str, str] = {}
    for a in soup.find_all("a", href=True):
        path = urlparse(_abs_url(a["href"], base) or "").path.rstrip("/")
        if not path or path in out or path == "/":
            continue
        node = a
        for _ in range(6):
            img = node.find("img") if hasattr(node, "find") else None
            if img:
                src = _img_src(img, base)
                if src:
                    out[path] = src
                break
            node = node.parent
            if node is None:
                break
    return out


def _map_generic_item(item: dict, source: Source, base: str) -> Optional[ScrapedProduct]:
    title = _first(item, _TITLE_KEYS)
    if not isinstance(title, str) or not title.strip():
        return None
    url_v = _first(item, _URL_KEYS)
    if isinstance(url_v, dict):
        url_v = url_v.get("url") or url_v.get("href")
    if not url_v and item.get("handle"):
        url_v = f"/products/{item['handle']}"
    if not url_v and item.get("productId"):
        pid = str(item["productId"]).strip()
        if pid:
            if "uniqlo" in domain_of(base):
                pg = str(item.get("priceGroup") or "00").strip() or "00"
                url_v = f"/uk/en/products/{pid}/{pg}"
            else:
                url_v = f"/products/{pid}"
    if not isinstance(url_v, str) or not url_v:
        return None
    if not url_v.startswith(("http", "/")) and "/" not in url_v:
        url_v = f"/products/{url_v}"
    url = canonical_url(_abs_url(url_v, base) or "")
    current, rrp = _extract_prices(item)
    type_txt = " ".join(
        str(item.get(k)) for k in ("type", "productType", "product_type", "productDefinition",
                                   "category", "categoryName", "department") if item.get(k)
    )
    category = classify_category(title, type_txt)
    desc = _first(item, ("description", "shortDescription", "body_html"))
    desc = desc if isinstance(desc, str) else None
    features = item.get("features") if isinstance(item.get("features"), list) else []
    sizes = _extract_sizes(item)
    in_stock = item.get("inStock")
    return ScrapedProduct(
        title=html_lib.unescape(title.strip())[:500],
        url=url,
        source_name=source.name,
        brand=_clean_brand(_first(item, ("brand", "vendor", "brandName"))) or default_brand(source),
        image_url=_extract_image(item, base),
        current_price=current,
        rrp=rrp,
        sizes_available=sizes,
        fabric=extract_fabric(_first(item, ("material", "materials", "composition", "fabric")) if isinstance(_first(item, ("material", "materials", "composition", "fabric")), str) else None, desc, title),
        category=category,
        gender=detect_gender(item.get("gender"), title, type_txt, default=source_default_gender(source)),
        description=(_html_to_text(desc)[:4000] if desc else None) or (", ".join(map(str, features)) or None),
        in_stock=bool(in_stock) if isinstance(in_stock, bool) else True,
    )


def _map_jsonld(
    prod: dict,
    source: Source,
    base: str,
    fallback_url: Optional[str] = None,
) -> Optional[ScrapedProduct]:
    offers = prod.get("offers")
    if isinstance(offers, list):
        offers = offers[0] if offers else {}
    offers = offers or {}
    price = _to_price(offers.get("price") or offers.get("lowPrice"))
    rrp = _to_price(offers.get("highPrice"))
    if price is not None and (rrp is None or rrp < price):
        rrp = price
    title = prod.get("name")
    url = prod.get("url") or offers.get("url") or fallback_url
    if not title or not url:
        return None
    desc = prod.get("description") or ""
    sizes: list[str] = []
    for v in prod.get("hasVariant") or []:
        s = v.get("size") if isinstance(v, dict) else None
        if s and s not in sizes:
            sizes.append(str(s))
    img = prod.get("image")
    if isinstance(img, list):
        img = img[0] if img else None
    if isinstance(img, dict):
        img = img.get("url") or img.get("contentUrl")
    avail = str(offers.get("availability", "InStock"))
    return ScrapedProduct(
        title=html_lib.unescape(str(title))[:500],
        url=canonical_url(_abs_url(url, base) or ""),
        source_name=source.name,
        brand=_clean_brand(prod.get("brand")) or default_brand(source),
        image_url=_abs_url(img, base) if isinstance(img, str) else None,
        current_price=price,
        rrp=rrp,
        sizes_available=sizes,
        fabric=extract_fabric(prod.get("material") if isinstance(prod.get("material"), str) else None, desc),
        category=classify_category(str(title), str(prod.get("category") or "")),
        gender=detect_gender(prod.get("audience", {}).get("suggestedGender") if isinstance(prod.get("audience"), dict) else None,
                             str(title), default=source_default_gender(source)),
        description=_html_to_text(desc)[:4000] or None,
        in_stock="OutOfStock" not in avail,
    )


_PRODUCT_HREF_RE = re.compile(r"(/products?/|/p/|/pd/|/item/|-p\d{4,}|/dp/|\.html?$)", re.I)


def _is_product_card_container(el: Any) -> bool:
    if el.name == "article":
        return True
    for attr in ("data-product", "data-product-id", "data-pid", "data-item-id"):
        if el.has_attr(attr):
            return True
    testid = el.get("data-testid")
    return isinstance(testid, str) and "product" in testid.lower()


def _html_cards(soup: BeautifulSoup, source: Source, base: str) -> list[ScrapedProduct]:
    """Structured <article>/data-product cards and product-link cards with £ prices."""
    out: dict[str, ScrapedProduct] = {}
    base_dom = domain_of(base)

    for el in soup.find_all(_is_product_card_container):
        raw_dp = el.get("data-product")
        if isinstance(raw_dp, str) and raw_dp.strip().startswith("{"):
            try:
                dp_obj = json.loads(raw_dp)
            except (ValueError, TypeError):
                dp_obj = None
            if isinstance(dp_obj, dict):
                mapped = _map_generic_item(dp_obj, source, base)
                if mapped and mapped.current_price is not None:
                    if not mapped.image_url:
                        mapped.image_url = _img_src(el.find("img"), base)
                    out.setdefault(mapped.url, mapped)
                    continue

        prices = [float(p.replace(",", "")) for p in _PRICE_RE.findall(el.get_text(" "))]
        if not prices:
            continue
        anchors = ([el] if el.name == "a" and el.get("href") else []) + el.find_all("a", href=True)
        chosen_a = None
        chosen_href = None
        for cand_a in anchors:
            href = _abs_url(cand_a["href"], base)
            if not href or domain_of(href) != base_dom:
                continue
            cand_path = urlparse(href).path
            if not cand_path or cand_path == "/":
                continue
            if _PRODUCT_HREF_RE.search(cand_path):
                chosen_a, chosen_href = cand_a, href
                break
            if chosen_a is None:
                chosen_a, chosen_href = cand_a, href
        if not chosen_a or not chosen_href:
            continue
        url = canonical_url(chosen_href)
        if url in out:
            continue
        img = el.find("img")
        heading = el.find(["h1", "h2", "h3", "h4"])
        title = (
            (heading.get_text(" ", strip=True) if heading else "")
            or chosen_a.get("aria-label")
            or chosen_a.get("title")
            or chosen_a.get_text(" ", strip=True)
            or (img.get("alt") if img else "")
            or ""
        ).strip()
        title = re.sub(r"^navigate to:\s*", "", title, flags=re.I)
        if len(title) < 3:
            continue
        sizes: list[str] = []
        for sz_el in el.find_all(attrs={"data-size": True}):
            sz = str(sz_el.get("data-size") or "").strip()
            if sz and sz not in sizes:
                sizes.append(sz)
        out[url] = ScrapedProduct(
            title=title[:500],
            url=url,
            source_name=source.name,
            brand=default_brand(source),
            image_url=_img_src(img, base),
            current_price=min(prices),
            rrp=max(prices),
            sizes_available=sizes,
            category=classify_category(title),
            gender=detect_gender(None, title, default=source_default_gender(source)),
        )

    for a in soup.find_all("a", href=True):
        href = _abs_url(a["href"], base)
        if not href or not _PRODUCT_HREF_RE.search(urlparse(href).path):
            continue
        if domain_of(href) != base_dom:
            continue
        url = canonical_url(href)
        if url in out:
            continue
        card = a
        prices = []
        for _ in range(6):
            card = card.parent
            if card is None:
                break
            prices = [float(p.replace(",", "")) for p in _PRICE_RE.findall(card.get_text(" "))]
            if prices:
                break
        if not prices or card is None:
            continue
        img = card.find("img")
        title = (a.get("aria-label") or a.get("title") or a.get_text(" ", strip=True)
                 or (img.get("alt") if img else "") or "").strip()
        title = re.sub(r"^navigate to:\s*", "", title, flags=re.I)
        if len(title) < 3:
            continue
        out[url] = ScrapedProduct(
            title=title[:500], url=url, source_name=source.name, brand=default_brand(source),
            image_url=_img_src(img, base),
            current_price=min(prices), rrp=max(prices),
            category=classify_category(title), gender=detect_gender(None, title, default=source_default_gender(source)),
        )
    return list(out.values())


def extract_products_from_html(html: str, source: Source, page_url: str) -> list[ScrapedProduct]:
    soup = BeautifulSoup(html, "html.parser")
    base = page_url
    items: list[ScrapedProduct] = []

    # 1) Embedded JSON product lists (Next.js / Nuxt / Algolia / GraphQL payloads).
    best: list[dict] = []
    jsonld: list[dict] = []
    for typ, data in _iter_json_blobs(soup):
        if typ == "application/ld+json":
            jsonld.extend(_jsonld_products(data))
            continue
        for lst in _find_product_lists(data):
            if len(lst) > len(best):
                best = lst
    for it in best:
        p = _map_generic_item(it, source, base)
        if p:
            items.append(p)

    # 2) JSON-LD Product / ItemList.
    if not items:
        for prod in jsonld:
            p = _map_jsonld(prod, source, base)
            if p:
                items.append(p)

    # 3) Plain HTML product cards.
    if not items:
        items = _html_cards(soup, source, base)

    if items and any(p.image_url is None for p in items):
        imgs = _dom_card_images(soup, base)
        for p in items:
            if p.image_url is None:
                p.image_url = imgs.get(urlparse(p.url).path.rstrip("/"))

    # De-duplicate by URL, keep first occurrence.
    seen: set[str] = set()
    uniq = []
    for p in items:
        if p.url not in seen and p.title:
            seen.add(p.url)
            uniq.append(p)
    return uniq


def extract_detail_fabric(html: str) -> Optional[str]:
    """Pull fabric/composition from a product detail page (JSON-LD first, embedded JSON, then page text)."""
    soup = BeautifulSoup(html, "html.parser")
    for typ, data in _iter_json_blobs(soup):
        if typ == "application/ld+json":
            for prod in _jsonld_products(data):
                mat = prod.get("material")
                f = extract_fabric(mat if isinstance(mat, str) else None, prod.get("description"))
                if f and "%" in f:
                    return f
            continue
        stack = [data]
        steps = 0
        while stack and steps < 500:
            cur = stack.pop()
            steps += 1
            if isinstance(cur, dict):
                for k in ("composition", "material", "materials", "fabric", "fabricComposition"):
                    val = cur.get(k)
                    if isinstance(val, str):
                        f = extract_fabric(val)
                        if f and "%" in f:
                            return f
                stack.extend(cur.values())
            elif isinstance(cur, list):
                stack.extend(cur[:100])
    text = soup.get_text(" ")
    m = re.search(r"(composition|materials?(?: & care)?|fabric(?: & care)?)\b(.{0,400})", text, re.I | re.S)
    if m:
        f = extract_fabric(m.group(2))
        if f:
            return f
    comp_matches: list[str] = []
    seen: set[str] = set()
    for cm in _COMPOSITION_RE.finditer(text[:20000]):
        part = f"{int(cm.group(1))}% {cm.group(2).strip().title()}"
        if part.lower() not in seen:
            seen.add(part.lower())
            comp_matches.append(part)
    if comp_matches:
        return ", ".join(comp_matches)[:500]
    return None


_BLOCK_TITLE_RE = re.compile(
    r"(access denied|attention required|just a moment|are you a robot|captcha|"
    r"verify you are human|request blocked|pardon our interruption|request could not be satisfied)",
    re.I,
)


def _check_block(status: Optional[int], html: str, error: Optional[str]) -> None:
    title_m = re.search(r"<title[^>]*>([^<]*)", html or "", re.I)
    title = title_m.group(1) if title_m else ""
    if (error and re.search(r"anti-bot|blocked|captcha|challenge", error, re.I)) \
            or (status in (401, 403, 429)) or (_BLOCK_TITLE_RE.search(title) and len(html or "") < 20000):
        raise SourceBlocked(
            (error or "").strip()[:200] or f"HTTP {status} / page title {title.strip()[:80]!r}"
        )


# ---------------------------------------------------------------------------
# The ingestor
# ---------------------------------------------------------------------------
def _source_matches(source_name: str, wanted: Iterable[str]) -> bool:
    """Match exact name (case-insensitive) or when all requested tokens appear in the source name."""
    src_lower = source_name.lower()
    src_tokens = set(re.split(r"[\s/]+", src_lower))
    return any(
        w == src_lower or (w and all(tok in src_tokens for tok in w.split()))
        for w in wanted
    )


_SPA_DOMAINS = (
    "uniqlo.com",
    "reiss.com",
    "marksandspencer.com",
    "abercrombie.com",
    "underarmour.co.uk",
    "sportsdirect.com",
    "boohooman.com",
    "gymshark.com",
)
_SPA_CARD_WAIT_FOR = (
    "css:article, [data-product], [data-product-id], [data-pid], "
    "[class*='product-card'], [class*='ProductCard'], [class*='product-tile'], [data-testid*='product']"
)


def _discount_ratio(price: Optional[float], rrp: Optional[float]) -> float:
    if price is None or rrp is None or rrp <= 0 or rrp <= price:
        return 0.0
    return (rrp - price) / rrp


class Ingestor:
    """Async ingestor. Use as ``async with Ingestor() as ing: await ing.ingest_all()``."""

    def __init__(
        self,
        sources_cfg: Optional[SourcesConfig] = None,
        engine: Optional[Engine] = None,
        *,
        max_shopify_pages: int = 2,
        max_products_per_source: int = 300,
        detail_fabric_limit: int = 20,
        detail_fabric_concurrency: int = 3,
        detail_fabric_timeout_s: float = 10.0,
        polite_delay_s: float = 1.0,
    ):
        self.cfg = sources_cfg or load_sources()
        self.engine = engine or init_db()
        self.rules = RuleEngine(self.cfg)
        self.max_shopify_pages = max_shopify_pages
        self.max_products = max_products_per_source
        self.detail_fabric_limit = detail_fabric_limit
        self.detail_fabric_concurrency = max(1, int(detail_fabric_concurrency))
        self.detail_fabric_timeout_s = float(detail_fabric_timeout_s)
        self.delay = polite_delay_s
        self._http: Optional[httpx.AsyncClient] = None
        self._crawler = None

    # -- lifecycle ----------------------------------------------------------
    async def __aenter__(self) -> "Ingestor":
        self._http = httpx.AsyncClient(
            headers={"User-Agent": USER_AGENT, "Accept": "application/json,text/html;q=0.8"},
            timeout=HTTP_TIMEOUT,
            follow_redirects=True,
        )
        return self

    async def __aexit__(self, *exc) -> None:
        if self._http:
            await self._http.aclose()
        if self._crawler is not None:
            await self._crawler.__aexit__(None, None, None)
            self._crawler = None

    async def _get_crawler(self):
        if self._crawler is None:
            from crawl4ai import AsyncWebCrawler, BrowserConfig

            self._crawler = AsyncWebCrawler(
                config=BrowserConfig(
                    headless=True,
                    verbose=False,
                    viewport_width=1366,
                    viewport_height=900,
                )
            )
            await self._crawler.__aenter__()
        return self._crawler

    async def _browser_fetch(
        self,
        url: str,
        *,
        wait_s: float = 2.0,
        wait_for: Optional[str] = None,
        wait_until: str = "domcontentloaded",
        scroll_steps: int = 0,
        page_timeout_ms: int = 60000,
    ) -> str:
        from crawl4ai import CacheMode, CrawlerRunConfig

        crawler = await self._get_crawler()

        def _make_cfg(*, use_wait_for: Optional[str], delay_s: float) -> CrawlerRunConfig:
            kwargs: dict[str, Any] = {
                "cache_mode": CacheMode.BYPASS,
                "page_timeout": page_timeout_ms,
                "wait_until": wait_until,
                "delay_before_return_html": delay_s,
                "verbose": False,
            }
            if use_wait_for:
                kwargs["wait_for"] = use_wait_for
                kwargs["wait_for_timeout"] = min(int(delay_s * 1000) + 4000, 10000)
            if scroll_steps > 0:
                kwargs["scan_full_page"] = True
                kwargs["scroll_delay"] = 0.35
                kwargs["max_scroll_steps"] = scroll_steps
            return CrawlerRunConfig(**kwargs)

        res = await crawler.arun(url, config=_make_cfg(use_wait_for=wait_for, delay_s=wait_s))
        html = res.html or ""
        _check_block(res.status_code, html, None if res.success else res.error_message)
        if not res.success and wait_for:
            err_low = (res.error_message or "").lower()
            if "timeout" in err_low or "wait_for" in err_low:
                res = await crawler.arun(
                    url,
                    config=_make_cfg(use_wait_for=None, delay_s=min(wait_s, 4.0)),
                )
                html = res.html or ""
                _check_block(res.status_code, html, None if res.success else res.error_message)
        if not res.success:
            raise RuntimeError(f"Crawl4AI failed for {url}: {(res.error_message or '')[:200]}")
        if res.status_code == 404:
            raise FeedUnavailable(f"404 at {url}")
        return html

    # -- Shopify ------------------------------------------------------------
    async def _shopify_page_httpx(self, url: str) -> dict:
        assert self._http is not None
        r = await self._http.get(url)
        if r.status_code == 404:
            raise FeedUnavailable(f"404 at {url}")
        if r.status_code in (401, 403, 429, 430, 503):
            raise SourceBlocked(f"httpx HTTP {r.status_code}")
        r.raise_for_status()
        try:
            data = r.json()
        except ValueError as exc:
            raise FeedUnavailable("response was not JSON") from exc
        if not isinstance(data, dict) or "products" not in data:
            raise FeedUnavailable("JSON had no 'products' key")
        return data

    async def _shopify_page_browser(self, url: str) -> dict:
        html = await self._browser_fetch(url, wait_s=0.5)
        soup = BeautifulSoup(html, "html.parser")
        raw = soup.pre.get_text() if soup.pre else soup.get_text()
        try:
            data = json.loads(raw)
        except ValueError as exc:
            raise FeedUnavailable("browser-loaded feed was not JSON") from exc
        if not isinstance(data, dict) or "products" not in data:
            raise FeedUnavailable("JSON had no 'products' key")
        return data

    async def fetch_shopify(self, source: Source, result: IngestResult) -> list[ScrapedProduct]:
        products: list[ScrapedProduct] = []
        use_browser = False
        for page in range(1, self.max_shopify_pages + 1):
            url = shopify_feed_url(str(source.url), page)
            if not use_browser:
                try:
                    data = await self._shopify_page_httpx(url)
                    result.method = "shopify_json"
                except SourceBlocked as exc:
                    log.info("%s: httpx refused (%s); retrying feed via Crawl4AI", source.name, exc)
                    use_browser = True
            if use_browser:
                data = await self._shopify_page_browser(url)
                result.method = "shopify_json_via_browser"
            batch = parse_shopify_products(data, source)
            products.extend(batch)
            raw_count = len(data.get("products") or [])
            if len(products) >= self.max_products or (
                page == self.max_shopify_pages and raw_count >= SHOPIFY_PAGE_LIMIT
            ):
                result.truncated = True
                break
            if raw_count < SHOPIFY_PAGE_LIMIT:
                break
            await asyncio.sleep(self.delay)
        return products

    # -- Crawl4AI HTML ------------------------------------------------------
    async def fetch_html(self, source: Source, result: IngestResult) -> list[ScrapedProduct]:
        url = str(source.url)
        dom = domain_of(url)
        is_spa = any(dom == d or dom.endswith("." + d) for d in _SPA_DOMAINS)
        if is_spa:
            html = await self._browser_fetch(
                url,
                wait_s=6.0,
                wait_for=_SPA_CARD_WAIT_FOR,
                wait_until="domcontentloaded",
                scroll_steps=3,
            )
        else:
            html = await self._browser_fetch(url, wait_s=4.0, scroll_steps=2)
        result.method = (result.method + "→" if result.method else "") + "crawl4ai_html"
        return extract_products_from_html(html, source, url)

    async def _fetch_detail_fabric_for_url(self, url: str) -> Optional[str]:
        if is_blocked_domain(url, self.rules.blocked):
            return None
        if self._http is not None:
            try:
                resp = await asyncio.wait_for(
                    self._http.get(url, timeout=self.detail_fabric_timeout_s),
                    timeout=self.detail_fabric_timeout_s,
                )
                if resp.text:
                    _check_block(resp.status_code, resp.text, None)
                    if resp.status_code < 400:
                        fab = extract_detail_fabric(resp.text)
                        if fab:
                            return fab
                if resp.status_code == 404:
                    return None
            except SourceBlocked as exc:
                log.info("fabric enrichment blocked for %s: %s", url, exc)
                return None
            except (asyncio.TimeoutError, httpx.HTTPError) as exc:
                log.debug("httpx detail fabric fetch failed for %s: %s", url, exc)
        try:
            html = await asyncio.wait_for(
                self._browser_fetch(
                    url,
                    wait_s=1.0,
                    page_timeout_ms=int(self.detail_fabric_timeout_s * 1000),
                ),
                timeout=self.detail_fabric_timeout_s,
            )
            return extract_detail_fabric(html)
        except (SourceBlocked, FeedUnavailable, asyncio.TimeoutError, RuntimeError) as exc:
            log.info("fabric enrichment skipped for %s: %s", url, exc)
            return None

    async def _fetch_detail_fabrics_concurrent(self, urls: list[str]) -> dict[str, str]:
        if not urls:
            return {}
        sem = asyncio.Semaphore(self.detail_fabric_concurrency)

        async def _worker(u: str) -> tuple[str, Optional[str]]:
            async with sem:
                try:
                    fab = await asyncio.wait_for(
                        self._fetch_detail_fabric_for_url(u),
                        timeout=self.detail_fabric_timeout_s,
                    )
                    return u, fab
                except Exception as exc:  # noqa: BLE001
                    log.debug("detail fabric worker failed for %s: %s", u, exc)
                    return u, None

        pairs = await asyncio.gather(*(_worker(u) for u in urls))
        return {u: fab for u, fab in pairs if fab}

    async def _enrich_fabric(
        self,
        items: list[ScrapedProduct],
        *,
        limit: Optional[int] = None,
    ) -> int:
        cap = self.detail_fabric_limit if limit is None else limit
        if cap <= 0:
            return 0
        todo = sorted(
            (p for p in items if p.in_stock and not p.fabric and p.url and not is_blocked_domain(p.url, self.rules.blocked)),
            key=lambda p: _discount_ratio(p.current_price, p.rrp),
            reverse=True,
        )[:cap]
        urls = list(dict.fromkeys(p.url for p in todo))
        updates = await self._fetch_detail_fabrics_concurrent(urls)
        updated = 0
        for p in todo:
            fab = updates.get(p.url)
            if fab:
                p.fabric = fab
                updated += 1
        return updated

    async def hydrate_missing_fabrics(
        self,
        newly_scraped: Optional[list[ScrapedProduct]] = None,
        *,
        limit: Optional[int] = None,
    ) -> int:
        cap = self.detail_fabric_limit if limit is None else limit
        if cap <= 0:
            return 0
        candidates: list[str] = []
        seen_urls: set[str] = set()
        scraped_by_url: dict[str, list[ScrapedProduct]] = {}

        if newly_scraped:
            for p in newly_scraped:
                if p.url:
                    scraped_by_url.setdefault(p.url, []).append(p)
            prioritized = sorted(
                (
                    p
                    for p in newly_scraped
                    if p.in_stock and not p.fabric and p.url and not is_blocked_domain(p.url, self.rules.blocked)
                ),
                key=lambda p: _discount_ratio(p.current_price, p.rrp),
                reverse=True,
            )
            for p in prioritized:
                if p.url not in seen_urls:
                    seen_urls.add(p.url)
                    candidates.append(p.url)
                    if len(candidates) >= cap:
                        break

        if len(candidates) < cap:
            with Session(self.engine) as s:
                rows = s.scalars(
                    select(Product)
                    .where(
                        Product.in_stock.is_(True),
                        (Product.fabric.is_(None)) | (Product.fabric == ""),
                    )
                    .order_by(Product.last_seen.desc(), Product.id.asc())
                ).all()
                for row in rows:
                    if row.url and row.url not in seen_urls and not is_blocked_domain(row.url, self.rules.blocked):
                        seen_urls.add(row.url)
                        candidates.append(row.url)
                        if len(candidates) >= cap:
                            break

        if not candidates:
            return 0

        updates = await self._fetch_detail_fabrics_concurrent(candidates)
        if not updates:
            return 0

        for u, fab in updates.items():
            for sp in scraped_by_url.get(u, []):
                sp.fabric = fab

        updated_count = 0
        with Session(self.engine) as s:
            rows = s.scalars(select(Product).where(Product.url.in_(list(updates.keys())))).all()
            for row in rows:
                fab = updates.get(row.url)
                if fab and not row.fabric:
                    row.fabric = fab
                    updated_count += 1
            s.commit()
        return updated_count

    # -- Orchestration ------------------------------------------------------
    async def scrape_source(self, source: Source, result: IngestResult) -> list[ScrapedProduct]:
        if source.type in ("shopify", "shopify_or_crawl"):
            try:
                return await self.fetch_shopify(source, result)
            except (FeedUnavailable, SourceBlocked) as exc:
                if source.type == "shopify":
                    raise
                log.info("%s: Shopify feed unavailable (%s); falling back to Crawl4AI page crawl",
                         source.name, exc)
                result.method = "shopify_json✗"
        return await self.fetch_html(source, result)

    async def ingest_source(
        self,
        source: Source,
        *,
        hydrate_fabric: bool = True,
        _kept_out: Optional[list[ScrapedProduct]] = None,
    ) -> IngestResult:
        result = IngestResult(source_name=source.name)
        if not source.enabled:
            result.status, result.message = "skipped", "source disabled"
            return result
        if is_blocked_domain(str(source.url), self.cfg.blocked_domains):
            result.status, result.message = "skipped", f"{source.domain} is in blocked_domains"
            return result
        try:
            items = await self.scrape_source(source, result)
        except SourceBlocked as exc:
            result.status, result.message = "blocked", f"site refused automated access: {exc}"
            log.info("%s: %s", source.name, result.message)
            return result
        except Exception as exc:
            result.status, result.message = "error", f"{type(exc).__name__}: {exc}"
            log.error("%s: ingestion failed: %s", source.name, result.message)
            return result

        if len(items) > self.max_products:
            result.truncated = True
        items = items[: self.max_products]
        result.scraped = len(items)
        observed_urls = {p.url for p in items if p.url}
        kept: list[ScrapedProduct] = []
        for p in items:
            reason = self.rules.evaluate(p)
            if reason:
                result.reject(reason)
            elif p.current_price is None:
                result.reject("no_price")
            else:
                kept.append(p)
        with Session(self.engine) as s:
            c, u, ph = save_products(s, kept)
            if result.status == "ok" and result.scraped > 0 and not result.truncated:
                result.reconciled_oos = reconcile_missing_products(s, source.name, observed_urls)
            s.commit()
        if _kept_out is not None:
            _kept_out.extend(kept)
        if hydrate_fabric and self.detail_fabric_limit > 0:
            await self.hydrate_missing_fabrics(kept, limit=self.detail_fabric_limit)
        result.saved, result.created, result.updated, result.price_rows = len(kept), c, u, ph
        if result.scraped == 0:
            result.status, result.message = "error", "page loaded but no products were extracted"
            log.error("%s: %s", source.name, result.message)
        return result

    async def ingest_all(self, names: Optional[Iterable[str]] = None) -> list[IngestResult]:
        wanted = [n.strip().lower() for n in names if n and n.strip()] if names else None
        results = []
        newly_kept: list[ScrapedProduct] = []
        for src in self.cfg.active_sources:
            if wanted and not _source_matches(src.name, wanted):
                continue
            results.append(await self.ingest_source(src, hydrate_fabric=False, _kept_out=newly_kept))
            await asyncio.sleep(self.delay)
        if self.detail_fabric_limit > 0:
            await self.hydrate_missing_fabrics(newly_kept, limit=self.detail_fabric_limit)
        return results


# ---------------------------------------------------------------------------
# Persistence + price-history queries
# ---------------------------------------------------------------------------
_UPDATABLE = ("title", "brand", "category", "gender", "description", "fabric", "image_url",
              "sizes_available", "current_price", "rrp", "currency", "in_stock", "source_name")


def reconcile_missing_products(
    session: Session,
    source_name: str,
    observed_urls: set[str],
    *,
    now: Optional[datetime] = None,
) -> int:
    """Mark products absent from a full successful source scrape as out-of-stock.

    User-saved Wishlist products (``FeedbackAction.SAVE``) are protected.
    """
    ts = now or utcnow()
    wishlist_ids = set(
        session.scalars(
            select(UserFeedback.product_id).where(UserFeedback.action == FeedbackAction.SAVE)
        ).all()
    )
    existing = session.scalars(select(Product).where(Product.source_name == source_name)).all()
    reconciled = 0
    for prod in existing:
        if prod.url in observed_urls or prod.id in wishlist_ids:
            continue
        was_in_stock = bool(prod.in_stock)
        had_sizes = bool(prod.sizes_available)
        if not was_in_stock and not had_sizes:
            continue
        prod.in_stock = False
        prod.sizes_available = []
        if was_in_stock and prod.current_price is not None:
            session.add(
                PriceHistory(
                    product_id=prod.id,
                    price=prod.current_price,
                    rrp=prod.rrp,
                    in_stock=False,
                    scraped_at=ts,
                )
            )
        reconciled += 1
    session.flush()
    return reconciled


def save_products(session: Session, items: Iterable[ScrapedProduct]) -> tuple[int, int, int]:
    """Upsert products by URL and append ``PriceHistory`` rows on change or >=12h elapsed.

    Returns ``(created, updated, price_rows)``. Caller commits.
    """
    created = updated = rows = 0
    now = utcnow()
    batch: dict[str, ScrapedProduct] = {}
    for p in items:
        batch.setdefault(p.url, p)
    for p in batch.values():
        prod = session.execute(select(Product).where(Product.url == p.url)).scalar_one_or_none()
        if prod is None:
            prod = Product(url=p.url, title=p.title, source_name=p.source_name, first_seen=now)
            session.add(prod)
            created += 1
        else:
            updated += 1
        for f in _UPDATABLE:
            val = getattr(p, f)
            if val is None or val == [] and f != "sizes_available":
                continue  # never clobber known data with blanks
            setattr(prod, f, val)
        if p.tags:
            prod.tags = sorted(set(prod.tags or []) | set(p.tags))
        prod.last_seen = now
        session.flush()
        if p.current_price is not None:
            latest = session.execute(
                select(PriceHistory)
                .where(PriceHistory.product_id == prod.id)
                .order_by(PriceHistory.scraped_at.desc(), PriceHistory.id.desc())
                .limit(1)
            ).scalar_one_or_none()
            should_append = (
                latest is None
                or not _same_price(latest.price, p.current_price)
                or not _same_price(latest.rrp, p.rrp)
                or bool(latest.in_stock) != bool(p.in_stock)
                or (_as_utc(now) - _as_utc(latest.scraped_at)) >= timedelta(hours=12)
            )
            if should_append:
                session.add(
                    PriceHistory(
                        product_id=prod.id,
                        price=p.current_price,
                        rrp=p.rrp,
                        in_stock=p.in_stock,
                        scraped_at=now,
                    )
                )
                rows += 1
    session.flush()
    return created, updated, rows


def get_90_day_low(session: Session, product_id: int, days: int = 90) -> Optional[float]:
    """Lowest observed price for one product within the trailing ``days`` window."""
    since = utcnow() - timedelta(days=days)
    return session.execute(
        select(func.min(PriceHistory.price)).where(
            PriceHistory.product_id == product_id, PriceHistory.scraped_at >= since
        )
    ).scalar_one_or_none()


def get_90_day_lows(session: Session, days: int = 90) -> dict[int, float]:
    """``{product_id: lowest price in window}`` for every product with recent history."""
    since = utcnow() - timedelta(days=days)
    rows = session.execute(
        select(PriceHistory.product_id, func.min(PriceHistory.price))
        .where(PriceHistory.scraped_at >= since)
        .group_by(PriceHistory.product_id)
    ).all()
    return {pid: low for pid, low in rows}


def get_90_day_price_stats(
    session: Session, product_id: int, days: int = 90
) -> tuple[Optional[float], Optional[float], int]:
    """Return ``(low_90d, high_90d, obs_count)`` for one product in the trailing window."""
    since = utcnow() - timedelta(days=days)
    low_90d, high_90d, obs_count = session.execute(
        select(
            func.min(PriceHistory.price),
            func.max(PriceHistory.price),
            func.count(PriceHistory.id),
        ).where(
            PriceHistory.product_id == product_id,
            PriceHistory.scraped_at >= since,
            PriceHistory.price.is_not(None),
        )
    ).one()
    return low_90d, high_90d, int(obs_count or 0)


def get_90_day_price_stats_map(
    session: Session, days: int = 90
) -> dict[int, tuple[float, float, int]]:
    """Return ``{product_id: (low_90d, high_90d, obs_count)}`` for all products in window."""
    since = utcnow() - timedelta(days=days)
    rows = session.execute(
        select(
            PriceHistory.product_id,
            func.min(PriceHistory.price),
            func.max(PriceHistory.price),
            func.count(PriceHistory.id),
        )
        .where(
            PriceHistory.scraped_at >= since,
            PriceHistory.price.is_not(None),
        )
        .group_by(PriceHistory.product_id)
    ).all()
    return {
        pid: (float(low), float(high), int(cnt or 0))
        for pid, low, high, cnt in rows
        if low is not None and high is not None
    }


def _extract_single_product_from_html(
    html: str,
    source: Source,
    page_url: str,
) -> Optional[ScrapedProduct]:
    """Extract metadata for a single product detail page (JSON-LD -> listing -> OpenGraph)."""
    soup = BeautifulSoup(html, "html.parser")
    canon = canonical_url(page_url)
    detail_fabric = extract_detail_fabric(html)

    # 1) Single-product JSON-LD (often omits top-level 'url')
    for typ, data in _iter_json_blobs(soup):
        if typ != "application/ld+json":
            continue
        for prod in _jsonld_products(data):
            mapped = _map_jsonld(prod, source, page_url, fallback_url=page_url)
            if mapped:
                if not mapped.fabric and detail_fabric:
                    mapped.fabric = detail_fabric
                return mapped

    # 2) Generic extractor (Shopify/Next/JSON-LD/HTML cards)
    extracted = extract_products_from_html(html, source, page_url)
    if extracted:
        exact = next((p for p in extracted if p.url == canon), None)
        chosen = exact or extracted[0]
        if not chosen.fabric and detail_fabric:
            chosen.fabric = detail_fabric
        return chosen

    # 3) OpenGraph / meta tag fallback
    def _meta(prop: str, attr: str = "property") -> Optional[str]:
        el = soup.find("meta", attrs={attr: prop})
        val = el.get("content") if el else None
        return str(val).strip() if val and str(val).strip() else None

    raw_title = (
        _meta("og:title")
        or _meta("twitter:title", "name")
        or (soup.title.get_text(" ", strip=True) if soup.title else None)
    )
    if not raw_title:
        return None

    img_raw = (
        _meta("og:image")
        or _meta("og:image:secure_url")
        or _meta("twitter:image", "name")
    )
    img_url = _abs_url(img_raw, page_url) if img_raw else None
    desc = _meta("og:description") or _meta("description", "name")
    brand = _meta("product:brand") or _meta("og:brand") or default_brand(source)

    meta_price = _to_price(_meta("product:price:amount") or _meta("og:price:amount"))
    text = soup.get_text(" ")
    text_prices = [float(m.group(1).replace(",", "")) for m in _PRICE_RE.finditer(text)]
    current_price = meta_price if meta_price is not None else (min(text_prices) if text_prices else None)
    rrp = max(text_prices) if text_prices else current_price
    if current_price is not None and (rrp is None or rrp < current_price):
        rrp = current_price

    return ScrapedProduct(
        title=html_lib.unescape(raw_title)[:500],
        url=canon,
        source_name=source.name,
        brand=brand[:120] if brand else default_brand(source),
        image_url=img_url,
        current_price=current_price,
        rrp=rrp,
        fabric=detail_fabric or extract_fabric(desc, text[:5000]),
        category=classify_category(raw_title),
        gender=detect_gender(None, raw_title, page_url),
        description=_html_to_text(desc)[:4000] if desc else None,
    )


async def ingest_single_product_url(
    url: str,
    sources_cfg: Optional[SourcesConfig] = None,
    *,
    allow_crawl4ai: bool = True,
) -> Optional[ScrapedProduct]:
    """Fetch & parse metadata/image for a single product URL via Shopify JSON, httpx, or Crawl4AI."""
    cfg = sources_cfg or load_sources()
    if is_blocked_domain(url, cfg.blocked_domains):
        raise SourceBlocked(f"{domain_of(url)} is in blocked_domains")

    dom = domain_of(url)
    source = next(
        (
            s
            for s in cfg.whitelisted_sources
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
    connect_or_block_error = False
    partial_product: Optional[ScrapedProduct] = None

    # 1) Shopify single-product JSON endpoint (/products/<handle>.json)
    m_shopify = re.search(r"(/products/[^/?#]+)", parsed.path)
    if m_shopify:
        json_url = urlunparse(
            (parsed.scheme or "https", parsed.netloc, m_shopify.group(1) + ".json", "", "", "")
        )
        try:
            async with httpx.AsyncClient(
                headers={"User-Agent": USER_AGENT, "Accept": "application/json"},
                timeout=6.0,
                follow_redirects=True,
            ) as client:
                r = await client.get(json_url)
            if r.status_code == 200:
                payload = r.json()
                if isinstance(payload, dict) and isinstance(payload.get("product"), dict):
                    items = parse_shopify_products({"products": [payload["product"]]}, source)
                    if items:
                        return items[0]
        except (httpx.HTTPError, ValueError):
            pass

    # 2) Direct HTML fetch via httpx
    try:
        async with httpx.AsyncClient(
            headers={"User-Agent": USER_AGENT, "Accept": "text/html,application/xhtml+xml"},
            timeout=6.0,
            follow_redirects=True,
        ) as client:
            resp = await client.get(url)
        if resp.text:
            _check_block(resp.status_code, resp.text, None)
            if resp.status_code < 400:
                partial_product = _extract_single_product_from_html(resp.text, source, url)
                if partial_product and partial_product.title and (
                    partial_product.image_url or partial_product.current_price is not None
                ):
                    return partial_product
        elif resp.status_code in (401, 403, 429):
            connect_or_block_error = True
    except SourceBlocked:
        connect_or_block_error = True
    except (httpx.ConnectError, httpx.ConnectTimeout):
        connect_or_block_error = True
    except httpx.HTTPError:
        pass

    # 3) Crawl4AI headless browser fallback for JS-rendered storefronts
    if allow_crawl4ai and not connect_or_block_error:
        try:
            from crawl4ai import AsyncWebCrawler, BrowserConfig, CacheMode, CrawlerRunConfig

            async with AsyncWebCrawler(config=BrowserConfig(headless=True, verbose=False)) as crawler:
                res = await crawler.arun(
                    url,
                    config=CrawlerRunConfig(
                        cache_mode=CacheMode.BYPASS,
                        page_timeout=15000,
                        delay_before_return_html=1.5,
                        verbose=False,
                    ),
                )
            html = res.html or ""
            _check_block(res.status_code, html, None if res.success else res.error_message)
            if res.success and html:
                crawled = _extract_single_product_from_html(html, source, url)
                if crawled is not None:
                    return crawled
        except (SourceBlocked, Exception) as exc:
            log.debug("Single-URL Crawl4AI fallback failed for %s: %s", url, exc)

    return partial_product


async def run_ingestion(names: Optional[Iterable[str]] = None, **kwargs) -> list[IngestResult]:
    async with Ingestor(**kwargs) as ing:
        return await ing.ingest_all(names)


if __name__ == "__main__":  # pragma: no cover
    import sys

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    for r in asyncio.run(run_ingestion(sys.argv[1:] or None)):
        print(r)
