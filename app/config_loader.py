"""Pydantic schemas + loaders for the YAML configs in ``config/``.

Usage::

    from app.config_loader import load_all_configs
    cfg = load_all_configs()          # -> AppConfig(profile, sources, discounts)

All loading is local; nothing here touches the network.
"""

from __future__ import annotations

import logging
import math
import shutil
from pathlib import Path
from typing import Any, Literal, Optional, TypeVar
from urllib.parse import urlparse

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    HttpUrl,
    ValidationError,
    field_validator,
    model_validator,
)

log = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = PROJECT_ROOT / "config"
_CONFIG_EXAMPLE_MAP: dict[str, str] = {
    "profile.yaml": "profile.example.yaml",
    "sources.yaml": "sources.example.yaml",
    "discounts.yaml": "discounts.example.yaml",
}

# Shared vocabularies (also used by fit_engine.py)
GarmentCategory = Literal[
    "knitwear_top",
    "tshirt",
    "shirt",
    "shirts",
    "outerwear",
    "smart_trousers",
    "chinos",
    "jeans",
    "track_pants",
    "shorts",
    "hoodie_sweatshirt",
    "footwear",
    "accessories",
]
FitFeedback = Literal[
    "ideal",
    "good",
    "layering_relaxed",
    "poor",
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
AffinitySentiment = Literal["love", "like", "dislike"]


class ConfigError(Exception):
    """Raised when a config file is missing, unparseable, or fails validation."""


class _Strict(BaseModel):
    # Reject unknown keys so typos in YAML surface immediately.
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


def _validate_range_list(v: list[float], field_name: str) -> list[float]:
    if not v:
        raise ValueError(f"{field_name} must contain at least one value")
    if any(x <= 0 for x in v):
        raise ValueError(f"{field_name} values must be positive")
    if v != sorted(v):
        raise ValueError(f"{field_name} must be listed in ascending order")
    return v


# ---------------------------------------------------------------------------
# profile.yaml
# ---------------------------------------------------------------------------
class UserStats(_Strict):
    name: str = "Owner"
    height_cm: float = Field(gt=100, lt=250)
    weight_kg: float = Field(gt=30, lt=300)
    waist_inches: list[float]
    inseam_inches: list[float]
    shoe_size_uk: list[float]
    shoe_size_eu: list[float]
    build_notes: str = ""

    @field_validator("waist_inches", "inseam_inches", "shoe_size_uk", "shoe_size_eu")
    @classmethod
    def _ranges(cls, v: list[float], info) -> list[float]:
        return _validate_range_list(v, info.field_name)

    @property
    def waist_range(self) -> tuple[float, float]:
        return (min(self.waist_inches), max(self.waist_inches))

    @property
    def inseam_range(self) -> tuple[float, float]:
        return (min(self.inseam_inches), max(self.inseam_inches))


class BenchmarkGarment(_Strict):
    name: str = Field(min_length=1)
    brand: Optional[str] = None
    category: GarmentCategory
    size_label: str = Field(min_length=1)
    fit_feedback: FitFeedback = "ideal"
    visual_anchor: bool = True

    @field_validator("brand", mode="before")
    @classmethod
    def _blank_brand_to_none(cls, v: Any) -> Any:
        if isinstance(v, str) and not v.strip():
            return None
        return v

    @field_validator("fit_feedback", mode="before")
    @classmethod
    def _coerce_fit_rating_to_feedback(cls, v: Any) -> Any:
        rating_map = {
            5: "ideal",
            4: "good",
            3: "layering_relaxed",
            2: "slightly_tight",
            1: "poor",
        }
        if isinstance(v, int) and not isinstance(v, bool) and v in rating_map:
            return rating_map[v]
        if isinstance(v, str) and v.strip() in {"1", "2", "3", "4", "5"}:
            return rating_map[int(v.strip())]
        return v


class Palette(_Strict):
    core: list[str] = Field(default_factory=list)
    accent: list[str] = Field(default_factory=list)


class StylePreferences(_Strict):
    archetypes: list[str] = Field(default_factory=list)
    palette: Palette = Field(default_factory=Palette)
    preferred_details: list[str] = Field(default_factory=list)
    soft_boost_keywords: list[str] = Field(default_factory=list)
    soft_flag_keywords: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _boost_flag_disjoint(self) -> "StylePreferences":
        overlap = {k.lower() for k in self.soft_boost_keywords} & {
            k.lower() for k in self.soft_flag_keywords
        }
        if overlap:
            raise ValueError(
                f"keywords cannot be both boosted and flagged: {sorted(overlap)}"
            )
        return self


class BrandAffinity(_Strict):
    brand: str = Field(min_length=1)
    sub_range: Optional[str] = None
    sentiment: AffinitySentiment
    boost: Optional[float] = None
    notes: Optional[str] = None

    @field_validator("sub_range", "notes", mode="before")
    @classmethod
    def _blank_to_none(cls, v: Any) -> Any:
        if isinstance(v, str) and not v.strip():
            return None
        return v

    @field_validator("boost", mode="before")
    @classmethod
    def _coerce_boost(cls, v: Any) -> Any:
        if v is None:
            return None
        if isinstance(v, str) and not v.strip():
            return None
        if isinstance(v, bool):
            raise ValueError("boost must be a numeric value")
        val = float(v)
        if not math.isfinite(val) or val < -30.0 or val > 30.0:
            raise ValueError("boost must be between -30.0 and 30.0")
        return round(val, 2)


class ProfileConfig(_Strict):
    user: UserStats
    benchmark_garments: list[BenchmarkGarment] = Field(min_length=1)
    style_preferences: StylePreferences = Field(default_factory=StylePreferences)
    brand_affinities: list[BrandAffinity] = Field(default_factory=list)

    @field_validator("benchmark_garments")
    @classmethod
    def _unique_names(cls, v: list[BenchmarkGarment]) -> list[BenchmarkGarment]:
        names = [g.name.lower() for g in v]
        dupes = {n for n in names if names.count(n) > 1}
        if dupes:
            raise ValueError(f"duplicate benchmark garment names: {sorted(dupes)}")
        return v

    @field_validator("brand_affinities")
    @classmethod
    def _unique_brand_affinities(cls, v: list[BrandAffinity]) -> list[BrandAffinity]:
        keys = [(a.brand.lower(), (a.sub_range or "").lower()) for a in v]
        dupes = {k for k in keys if keys.count(k) > 1}
        if dupes:
            labels = [f"{b} ({sr})" if sr else b for b, sr in sorted(dupes)]
            raise ValueError(f"duplicate brand affinity rules: {labels}")
        return v


# ---------------------------------------------------------------------------
# sources.yaml
# ---------------------------------------------------------------------------
class Source(_Strict):
    name: str = Field(min_length=1)
    url: HttpUrl
    type: Literal["crawl4ai", "shopify", "shopify_or_crawl"]
    tier: str = Field(min_length=1)
    enabled: bool = True
    gender: Optional[Literal["mens", "womens", "unisex", "unknown"]] = None

    @field_validator("gender", mode="before")
    @classmethod
    def _normalize_gender(cls, v: Any) -> Any:
        if isinstance(v, str):
            s = v.strip().lower()
            return s or None
        return v

    @property
    def domain(self) -> str:
        return (urlparse(str(self.url)).hostname or "").lower()


class CrossGenderRules(_Strict):
    enabled: bool = False
    allowed_womens_categories: list[str] = Field(default_factory=list)
    allowed_womens_sizes: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _non_empty_when_enabled(self) -> "CrossGenderRules":
        if self.enabled and not (
            self.allowed_womens_categories and self.allowed_womens_sizes
        ):
            raise ValueError(
                "cross_gender_rules enabled but categories/sizes allow-lists are empty"
            )
        return self

    def allows(self, category: str, size: str) -> bool:
        if not self.enabled:
            return False
        cats = {c.lower() for c in self.allowed_womens_categories}
        sizes = {s.lower().replace(" ", "") for s in self.allowed_womens_sizes}
        return category.lower() in cats and size.lower().replace(" ", "") in sizes


class SourcesConfig(_Strict):
    whitelisted_sources: list[Source] = Field(min_length=1)
    cross_gender_rules: CrossGenderRules = Field(default_factory=CrossGenderRules)
    blocked_domains: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _checks(self) -> "SourcesConfig":
        names = [s.name.lower() for s in self.whitelisted_sources]
        dupes = {n for n in names if names.count(n) > 1}
        if dupes:
            raise ValueError(f"duplicate source names: {sorted(dupes)}")
        blocked = {d.lower().lstrip(".") for d in self.blocked_domains}
        for s in self.whitelisted_sources:
            if any(s.domain == b or s.domain.endswith("." + b) for b in blocked):
                raise ValueError(f"source '{s.name}' uses a blocked domain ({s.domain})")
        return self

    @property
    def active_sources(self) -> list[Source]:
        return [s for s in self.whitelisted_sources if s.enabled]


# ---------------------------------------------------------------------------
# discounts.yaml
# ---------------------------------------------------------------------------
class StudentPortal(_Strict):
    provider: str = Field(min_length=1)
    active: bool = True


class BrandDiscount(_Strict):
    brand: str = Field(min_length=1)
    discount_pct: float = Field(gt=0, le=100)
    portal: str = Field(min_length=1)
    applies_to_sale: bool = False


class DiscountsConfig(_Strict):
    student_portals: list[StudentPortal] = Field(default_factory=list)
    brand_discounts: list[BrandDiscount] = Field(default_factory=list)

    @field_validator("brand_discounts")
    @classmethod
    def _unique_brands(cls, v: list[BrandDiscount]) -> list[BrandDiscount]:
        brands = [b.brand.lower() for b in v]
        dupes = {b for b in brands if brands.count(b) > 1}
        if dupes:
            raise ValueError(f"duplicate brand discounts: {sorted(dupes)}")
        return v

    def for_brand(self, brand: str) -> Optional[BrandDiscount]:
        key = brand.strip().lower()
        return next((b for b in self.brand_discounts if b.brand.lower() == key), None)


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------
class AppConfig(BaseModel):
    profile: ProfileConfig
    sources: SourcesConfig
    discounts: DiscountsConfig


M = TypeVar("M", bound=BaseModel)


def ensure_config_file(path: Path) -> Path:
    """Copy a ``*.example.yaml`` template into ``path`` on first boot if missing.

    Existing files are never overwritten. If no matching example template exists
    beside ``path``, ``path`` is returned unchanged so callers raise ``ConfigError``.
    """
    if path.is_file():
        return path
    example_name = _CONFIG_EXAMPLE_MAP.get(path.name)
    if not example_name:
        return path
    example_path = path.parent / example_name
    if not example_path.is_file():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(example_path, path)
    log.info("Bootstrapped missing config %s from %s", path.name, example_path.name)
    return path


def bootstrap_configs(config_dir: Path | None = None) -> list[Path]:
    """Ensure ``profile.yaml``, ``sources.yaml``, and ``discounts.yaml`` exist.

    Returns a list of newly created config paths.
    """
    d = Path(config_dir) if config_dir else CONFIG_DIR
    created: list[Path] = []
    for filename in _CONFIG_EXAMPLE_MAP:
        target = d / filename
        if not target.is_file():
            ensure_config_file(target)
            if target.is_file():
                created.append(target)
    return created


def _read_yaml(path: Path) -> Any:
    if not path.is_file():
        raise ConfigError(f"Config file not found: {path}")
    try:
        with path.open("r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh)
    except yaml.YAMLError as exc:
        raise ConfigError(f"Invalid YAML in {path.name}: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"{path.name} must contain a top-level mapping")
    return data


def _load(path: Path, model: type[M]) -> M:
    ensure_config_file(path)
    data = _read_yaml(path)
    try:
        return model.model_validate(data)
    except ValidationError as exc:
        lines = [
            f"  - {'.'.join(str(p) for p in e['loc']) or '<root>'}: {e['msg']}"
            for e in exc.errors()
        ]
        raise ConfigError(f"{path.name} failed validation:\n" + "\n".join(lines)) from exc


def load_profile(path: Path | None = None) -> ProfileConfig:
    return _load(path or CONFIG_DIR / "profile.yaml", ProfileConfig)


def load_sources(path: Path | None = None) -> SourcesConfig:
    return _load(path or CONFIG_DIR / "sources.yaml", SourcesConfig)


def load_discounts(path: Path | None = None) -> DiscountsConfig:
    return _load(path or CONFIG_DIR / "discounts.yaml", DiscountsConfig)


def load_all_configs(config_dir: Path | None = None) -> AppConfig:
    d = Path(config_dir) if config_dir else CONFIG_DIR
    return AppConfig(
        profile=load_profile(d / "profile.yaml"),
        sources=load_sources(d / "sources.yaml"),
        discounts=load_discounts(d / "discounts.yaml"),
    )
