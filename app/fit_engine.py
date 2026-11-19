"""Reference-garment fit deduction.

Turns the user's ``benchmark_garments`` (owned items with known size labels and
fit feedback) into target *garment* measurement ranges per category, without
needing a tape measure. It uses typical UK high-street size-chart values plus
cut keywords in the garment name (e.g. "Wide-Tapered") as priors, then:

* adjusts ranges according to fit feedback (``slightly_tight`` -> go bigger, ...),
* intersects multiple benchmarks in the same category,
* extrapolates categories with no benchmark from the closest anchored one,
* cross-checks everything against the body stats in ``profile.yaml``,
* emits ``FitFlag``s for anomalies that need user clarification.

``FitProfile.evaluate_garment`` returns *soft* flags only (AGENT_RULES.md §4):
nothing is ever rejected here.

All maths is local; body stats never leave the machine.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any, Literal, Optional, Sequence

from app.config_loader import BenchmarkGarment, ProfileConfig

Severity = Literal["info", "warning", "conflict"]
Range = tuple[float, float]

ALPHA_SIZES = ["XS", "S", "M", "L", "XL", "XXL"]

# --- Size-chart priors (garment measurements, inches) ----------------------
# Chest = full garment circumference; back length = high-point-shoulder to hem.
TOP_CHEST: dict[str, Range] = {
    "XS": (36.0, 38.0), "S": (38.0, 40.5), "M": (40.5, 43.0),
    "L": (43.0, 46.0), "XL": (46.0, 49.0), "XXL": (49.0, 52.0),
}
TOP_BACK_LENGTH: dict[str, Range] = {
    "XS": (26.0, 27.0), "S": (26.5, 27.5), "M": (27.5, 28.5),
    "L": (28.5, 29.5), "XL": (29.0, 30.0), "XXL": (29.5, 30.5),
}
# Per-category ease relative to the knitwear baseline (chest, back length).
TOP_EASE: dict[str, tuple[float, float]] = {
    "knitwear_top": (0.0, 0.0),
    "tshirt": (-1.0, 0.0),
    "shirt": (0.5, 1.0),
    "outerwear": (3.0, 1.5),
}

# Elasticated bottoms (track pants): body-waist accommodated, inseam, thigh circ.
ELASTIC_WAIST: dict[str, Range] = {
    "XS": (26.0, 28.5), "S": (28.0, 31.0), "M": (31.0, 34.0),
    "L": (34.0, 37.0), "XL": (37.0, 40.0), "XXL": (40.0, 43.0),
}
ELASTIC_INSEAM: dict[str, Range] = {
    "XS": (29.0, 30.0), "S": (29.5, 30.5), "M": (30.0, 31.0),
    "L": (30.5, 31.5), "XL": (31.0, 32.0), "XXL": (31.0, 32.0),
}
ELASTIC_THIGH: dict[str, Range] = {
    "XS": (21.0, 23.0), "S": (23.0, 25.0), "M": (25.0, 27.0),
    "L": (27.0, 29.0), "XL": (29.0, 31.0), "XXL": (31.0, 33.0),
}

# Tailored trousers: thigh circumference at a W32 by cut; scale per waist inch.
THIGH_AT_W32: dict[str, Range] = {
    "skinny": (21.0, 22.5),
    "slim": (22.5, 24.0),
    "regular": (24.0, 25.5),
    "athletic": (25.0, 26.5),
    "relaxed": (26.0, 28.0),
}
THIGH_PER_WAIST_INCH = 0.6
CUT_KEYWORDS: list[tuple[str, tuple[str, ...]]] = [
    ("relaxed", ("wide", "relaxed", "loose", "baggy", "balloon")),
    ("skinny", ("skinny", "super slim", "spray")),
    ("slim", ("slim",)),
    ("athletic", ("athletic", "tapered fit", "taper")),
    ("regular", ("straight", "regular", "classic", "tapered")),
]

TROUSER_CATEGORIES = {"smart_trousers", "chinos", "jeans", "shorts"}
TOP_CATEGORIES = set(TOP_EASE)
CIRCUMFERENCES = {"chest", "waist", "thigh"}
LENGTHS = {"back_length", "inseam"}

# Where to borrow a target from when a category has no benchmark.
EXTRAPOLATE_FROM: dict[str, list[str]] = {
    "tshirt": ["knitwear_top", "shirt", "outerwear"],
    "shirt": ["knitwear_top", "tshirt", "outerwear"],
    "outerwear": ["knitwear_top", "shirt", "tshirt"],
    "knitwear_top": ["tshirt", "shirt", "outerwear"],
    "chinos": ["smart_trousers", "jeans"],
    "jeans": ["smart_trousers", "chinos"],
    "smart_trousers": ["chinos", "jeans"],
    "shorts": ["smart_trousers", "chinos", "jeans"],
    "track_pants": [],
    "footwear": [],
}


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------
@dataclass
class MeasurementRange:
    name: str
    min: float
    max: float
    unit: str = "in"
    hard_min: Optional[float] = None  # below this the garment very likely binds

    def contains(self, v: float) -> bool:
        return self.min <= v <= self.max

    def __str__(self) -> str:
        s = f"{self.name}: {self.min:g}–{self.max:g} {self.unit}"
        return s + (f" (min {self.hard_min:g})" if self.hard_min is not None else "")


@dataclass
class FitFlag:
    severity: Severity
    category: str
    message: str
    needs_clarification: bool = False
    garment: Optional[str] = None

    def __str__(self) -> str:
        q = " [needs clarification]" if self.needs_clarification else ""
        return f"[{self.severity.upper()}] {self.category}: {self.message}{q}"


@dataclass
class CategoryTarget:
    category: str
    measurements: dict[str, MeasurementRange] = field(default_factory=dict)
    recommended_sizes: list[str] = field(default_factory=list)
    benchmarks: list[str] = field(default_factory=list)
    confidence: float = 0.0  # 0..1
    extrapolated_from: Optional[str] = None


@dataclass
class FitProfile:
    targets: dict[str, CategoryTarget] = field(default_factory=dict)
    flags: list[FitFlag] = field(default_factory=list)

    @property
    def conflicts(self) -> list[FitFlag]:
        return [f for f in self.flags if f.severity == "conflict"]

    @property
    def clarifications(self) -> list[FitFlag]:
        return [f for f in self.flags if f.needs_clarification]

    def evaluate_garment(
        self,
        category: str,
        measurements: Optional[dict[str, float]] = None,
        size_label: Optional[str] = None,
    ) -> list[FitFlag]:
        """Soft-flag a candidate garment against the deduced targets. Never rejects."""
        target = self.targets.get(category)
        if target is None:
            return [FitFlag("info", category, "No fit target for this category yet.")]
        out: list[FitFlag] = []
        for name, value in (measurements or {}).items():
            rng = target.measurements.get(name)
            if rng is None:
                continue
            if rng.hard_min is not None and value < rng.hard_min:
                out.append(FitFlag("warning", category,
                                   f"{name} {value:g}{rng.unit} below your minimum "
                                   f"{rng.hard_min:g}{rng.unit} — likely to bind."))
            elif value < rng.min:
                out.append(FitFlag("info", category,
                                   f"{name} {value:g}{rng.unit} under target {rng} — may feel tight."))
            elif value > rng.max:
                out.append(FitFlag("info", category,
                                   f"{name} {value:g}{rng.unit} over target {rng} — may feel loose."))
        if size_label and target.recommended_sizes:
            norm = _norm_label(size_label)
            if norm not in {_norm_label(s) for s in target.recommended_sizes}:
                out.append(FitFlag("info", category,
                                   f"Size '{size_label}' is outside your usual "
                                   f"{', '.join(target.recommended_sizes)}."))
        return out


# ---------------------------------------------------------------------------
# 1-5 Fit Rating Scale & Legacy Feedback Compatibility
# ---------------------------------------------------------------------------
FIT_RATING_SCALE: tuple[tuple[int, str, str], ...] = (
    (5, "ideal", "5 — Ideal Fit (Spot on everywhere)"),
    (4, "good", "4 — Good Fit (Comfortable, minor leeway)"),
    (3, "layering_relaxed", "3 — Wearable / Slightly Off (Good for layering or casual)"),
    (2, "slightly_tight", "2 — Tight / Restrictive in Key Areas"),
    (1, "poor", "1 — Poor Fit (Too tight, short, or long)"),
)
FIT_RATING_TO_FEEDBACK: dict[int, str] = {
    score: code for score, code, _ in FIT_RATING_SCALE
}
FIT_FEEDBACK_TO_RATING: dict[str, int] = {
    "ideal": 5,
    "ideal_thigh_room": 5,
    "good": 4,
    "layering_relaxed": 3,
    "slightly_loose": 3,
    "slightly_tight": 2,
    "tight_thigh": 2,
    "loose_waist": 2,
    "poor": 1,
    "too_tight": 1,
    "too_loose": 1,
    "too_short": 1,
    "too_long": 1,
}
FIT_RATING_SHORT_LABELS: dict[int, str] = {
    5: "5/5 Ideal Fit",
    4: "4/5 Good Fit",
    3: "3/5 Wearable / Layering",
    2: "2/5 Tight / Restrictive",
    1: "1/5 Poor Fit",
}
_VALID_FIT_FEEDBACKS = frozenset(FIT_FEEDBACK_TO_RATING)


def normalize_fit_feedback(raw: Optional[str | int]) -> str:
    """Map numeric 1–5 fit rating or string feedback to a canonical fit_feedback code."""
    if raw is None:
        return "ideal"
    if isinstance(raw, int) and not isinstance(raw, bool):
        return FIT_RATING_TO_FEEDBACK.get(raw, "ideal")
    cleaned = str(raw).strip().lower()
    if not cleaned:
        return "ideal"
    if cleaned in {"1", "2", "3", "4", "5"}:
        return FIT_RATING_TO_FEEDBACK[int(cleaned)]
    return cleaned if cleaned in _VALID_FIT_FEEDBACKS else "ideal"


def fit_feedback_to_rating(
    fit_feedback: Optional[str],
    fit_rating: Optional[int] = None,
) -> int:
    """Return 1–5 fit rating from explicit ``fit_rating`` or legacy ``fit_feedback``."""
    if fit_rating is not None:
        return max(1, min(5, int(fit_rating)))
    cleaned = (fit_feedback or "ideal").strip().lower()
    if cleaned in {"1", "2", "3", "4", "5"}:
        return int(cleaned)
    return FIT_FEEDBACK_TO_RATING.get(cleaned, 5)


def fit_rating_short_label(
    fit_rating: Optional[int],
    fit_feedback: Optional[str] = None,
) -> str:
    """Return a concise pill label for a 1–5 fit rating."""
    score = fit_feedback_to_rating(fit_feedback, fit_rating)
    return FIT_RATING_SHORT_LABELS.get(score, "5/5 Ideal Fit")


# ---------------------------------------------------------------------------
# Parsing helpers
# ---------------------------------------------------------------------------
def _norm_label(s: str) -> str:
    return re.sub(r"\s+", "", s).upper()


def parse_alpha_size(label: str) -> Optional[str]:
    lab = _norm_label(label)
    aliases = {"SMALL": "S", "MEDIUM": "M", "LARGE": "L", "XLARGE": "XL",
               "XSMALL": "XS", "2XL": "XXL", "XXLARGE": "XXL"}
    lab = aliases.get(lab.replace("-", ""), lab)
    return lab if lab in ALPHA_SIZES else None


def parse_waist_inseam(label: str) -> tuple[Optional[float], Optional[float]]:
    """Parse trouser dimensions like ``'32x30'``, ``'W32 L30'``, ``'32W 30L'``, ``'32R'``."""
    lab = label.upper().replace("″", '"').replace("½", ".5")
    if re.search(r"\b(?:UK|EU)\s*\d", lab):
        return None, None
    m = re.search(
        r"\bW?\s*(\d{2}(?:\.5)?)\s*(?:W|IN|\"|INCHES?)?\s*(?:[X/,\s]+)\s*L?\s*(\d{2}(?:\.5)?)\s*(?:L|IN|\"|INCHES?)?\b",
        lab,
    )
    if m:
        w, ins = float(m.group(1)), float(m.group(2))
        if 24 <= w <= 50 and 24 <= ins <= 38:
            return w, ins

    m_words = re.search(
        r"(\d{2}(?:\.5)?)\s*(?:\"|IN(?:CH(?:ES)?)?)?\s*WAIST\b.*?(\d{2}(?:\.5)?)\s*(?:\"|IN(?:CH(?:ES)?)?)?\s*(?:INSEAM|LEG)\b",
        lab,
    )
    if m_words:
        w, ins = float(m_words.group(1)), float(m_words.group(2))
        if 24 <= w <= 50 and 24 <= ins <= 38:
            return w, ins

    m_single = re.search(r"\b(?:W\s*)?(\d{2}(?:\.5)?)\s*(?:W|R|S|L|IN|\"|\s*WAIST)?\b", lab)
    if m_single:
        w = float(m_single.group(1))
        if 24 <= w <= 50:
            return w, None
    return None, None


def parse_collar_size(label: str, *, allow_bare: bool = False) -> Optional[float]:
    """Parse shirt collar inches such as ``15.5\"``, ``16\"``, ``16.5\"``, or ``16 inch collar``."""
    raw = (label or "").strip().replace("½", ".5").replace("″", '"')
    if not raw:
        return None
    raw = re.sub(r"(\d{2})\s+1/2", r"\1.5", raw)
    # Never misread trouser dimensions or shoe sizes as collar size
    if re.search(r"\b(?:UK|EU|US)\s*\d", raw, re.I) or re.search(r"\bW?\d{2}\s*[xX/]\s*L?\d{2}\b", raw):
        return None
    m = re.search(
        r'(?<![a-z0-9.])(1[3-9](?:\.5)?)\s*(?:"|\s*(?:inch(?:es)?(?:\s+collar)?|in(?:\s+collar)?|collar)\b)',
        raw,
        re.I,
    )
    if m:
        val = float(m.group(1))
        if 13.5 <= val <= 19.5:
            prefix = raw[max(0, m.start() - 4) : m.start()].upper()
            if not re.search(r"(?:UK|EU|US|W|L)\s*$", prefix):
                return val
    if allow_bare:
        m_bare = re.fullmatch(r"\s*(1[3-9](?:\.5)?)\s*", raw)
        if m_bare:
            val = float(m_bare.group(1))
            if 13.5 <= val <= 19.5:
                return val
    return None


def parse_shoe_size(label: str) -> tuple[Optional[float], Optional[float]]:
    """'UK 8.5 / EU 42.5' -> (8.5, 42.5). Bare numbers < 20 are treated as UK."""
    lab = label.upper().replace("½", ".5")
    uk = re.search(r"UK\s*(\d{1,2}(?:\.5)?)", lab)
    eu = re.search(r"EU\s*(\d{2}(?:\.\d)?)", lab)
    uk_v = float(uk.group(1)) if uk else None
    eu_v = float(eu.group(1)) if eu else None
    if uk_v is None and eu_v is None:
        m = re.search(r"(\d{1,2}(?:\.\d)?)", lab)
        if m:
            v = float(m.group(1))
            uk_v, eu_v = (v, None) if v < 20 else (None, v)
    return uk_v, eu_v


def parse_plain_english_size(label: str, category: Optional[str] = None) -> dict[str, Any]:
    """Return a structured plain-English size interpretation for UI preview & deduction."""
    raw = (label or "").strip()
    if not raw:
        return {"kind": "empty", "display": "", "parsed": {}}

    cat = (category or "").strip().lower()

    # 1) Shoe sizes (explicit UK/EU prefix or footwear category)
    if re.search(r"\b(?:UK|EU)\s*\d", raw, re.I) or cat == "footwear":
        uk, eu = parse_shoe_size(raw)
        if uk is not None or eu is not None:
            parts: list[str] = []
            if uk is not None and eu is not None:
                parts.append(f"UK {uk:g} / EU {eu:g}")
            elif uk is not None:
                approx_eu = round(uk_to_eu(uk) * 2.0) / 2.0
                parts.append(f"UK {uk:g} / EU {approx_eu:g}")
            else:
                assert eu is not None
                approx_uk = round((eu - 33.5) * 2.0) / 2.0
                parts.append(f"UK {approx_uk:g} / EU {eu:g}")
            return {
                "kind": "shoe",
                "display": parts[0],
                "parsed": {"uk": uk, "eu": eu},
            }

    # 2) Shirt collar inches (e.g. 15.5", 16", 16 inch collar)
    collar = parse_collar_size(raw, allow_bare=(cat in {"shirt", "shirts"}))
    if collar is not None:
        return {
            "kind": "collar",
            "display": f'{collar:g}" collar',
            "parsed": {"collar_inches": collar},
        }

    # 3) Trouser waist / inseam dimensions
    is_bottom_cat = cat in (TROUSER_CATEGORIES | {"track_pants", "tracksuit"})
    has_trouser_syntax = bool(
        re.search(
            r"(?:\bW\s*\d{2}|\b\d{2}(?:\.5)?\s*(?:W|R|S|L|[xX/]|WAIST)\b|\b\d{2}(?:\.5)?\s+L\s*\d{2}\b)",
            raw,
            re.I,
        )
    )
    if has_trouser_syntax or is_bottom_cat:
        waist, inseam = parse_waist_inseam(raw)
        if waist is not None:
            disp = (
                f'{waist:g}" waist × {inseam:g}" inseam'
                if inseam is not None
                else f'{waist:g}" waist'
            )
            return {
                "kind": "trouser",
                "display": disp,
                "parsed": {"waist": waist, "inseam": inseam},
            }

    # 4) Letter sizes (XS–XXL)
    alpha = parse_alpha_size(raw)
    if alpha is not None:
        if cat == "track_pants":
            scope = "Track Pants"
        elif cat == "shorts":
            scope = "Shorts"
        elif cat == "knitwear_top":
            scope = "Knitwear/Top"
        elif cat in {"hoodie_sweatshirt", "sweatshirt_hoodie"}:
            scope = "Hoodie/Sweatshirt"
        elif cat == "outerwear":
            scope = "Outerwear"
        elif cat in {"shirt", "shirts", "tshirt", "polo", "base_layer"}:
            scope = "Top/Shirt"
        else:
            scope = "Top/Outerwear"
        return {
            "kind": "alpha",
            "display": f"{alpha} ({scope})",
            "parsed": {"alpha": alpha, "scope": scope},
        }

    return {
        "kind": "custom",
        "display": f"Custom size: {raw}",
        "parsed": {"raw": raw},
    }


def uk_to_eu(uk: float) -> float:
    # Generic men's conversion; brands vary by up to ~1 EU size.
    return uk + 33.5


def detect_cut(name: str) -> str:
    low = name.lower()
    for cut, kws in CUT_KEYWORDS:
        if any(k in low for k in kws):
            return cut
    return "regular"


def _shift(r: Range, d: float) -> Range:
    return (round(r[0] + d, 2), round(r[1] + d, 2))


def _intersect(a: Range, b: Range) -> Optional[Range]:
    lo, hi = max(a[0], b[0]), min(a[1], b[1])
    return (lo, hi) if lo <= hi else None


# ---------------------------------------------------------------------------
# Per-benchmark deduction
# ---------------------------------------------------------------------------
@dataclass
class _Deduced:
    category: str
    garment: str
    measurements: dict[str, Range]
    size_labels: list[str]
    hard_mins: dict[str, float] = field(default_factory=dict)
    weight: float = 1.0


def _apply_feedback(d: _Deduced, fb: str) -> None:
    fb = normalize_fit_feedback(fb)
    m = d.measurements
    if fb == "ideal_thigh_room" and "thigh" in m:
        d.hard_mins["thigh"] = m["thigh"][0]
        m["thigh"] = (m["thigh"][0], m["thigh"][1] + 1.5)
    elif fb == "good":
        d.weight = 0.9
    elif fb == "layering_relaxed":
        for k in CIRCUMFERENCES & m.keys():
            m[k] = (m[k][0], round(m[k][1] + 0.5, 2))
        d.weight = 0.75
    elif fb == "poor":
        d.weight = 0.25
    elif fb in ("slightly_tight", "too_tight"):
        step = 1.0 if fb == "slightly_tight" else 2.0
        for k in CIRCUMFERENCES & m.keys():
            m[k] = _shift(m[k], step)
        d.weight = 0.7 if fb == "slightly_tight" else 0.4
    elif fb in ("slightly_loose", "too_loose"):
        step = -1.0 if fb == "slightly_loose" else -2.0
        for k in CIRCUMFERENCES & m.keys():
            m[k] = _shift(m[k], step)
        d.weight = 0.7 if fb == "slightly_loose" else 0.4
    elif fb == "tight_thigh" and "thigh" in m:
        m["thigh"] = _shift(m["thigh"], 1.5)
        d.hard_mins["thigh"] = m["thigh"][0]
        d.weight = 0.7
    elif fb == "loose_waist" and "waist" in m:
        m["waist"] = _shift(m["waist"], -1.0)
        d.weight = 0.7
    elif fb in ("too_short", "too_long"):
        step = 1.0 if fb == "too_short" else -1.0
        for k in LENGTHS & m.keys():
            m[k] = _shift(m[k], step)
        d.weight = 0.6


def _deduce_one(g: BenchmarkGarment, profile: ProfileConfig, flags: list[FitFlag]) -> Optional[_Deduced]:
    cat = _SINGLE_CATEGORY_FALLBACK.get(g.category, g.category)
    user = profile.user
    if cat == "accessories":
        return None

    if cat in TOP_CATEGORIES:
        size = parse_alpha_size(g.size_label)
        if size is not None:
            ce, le = TOP_EASE[cat]
            d = _Deduced(cat, g.name, {
                "chest": _shift(TOP_CHEST[size], ce),
                "back_length": _shift(TOP_BACK_LENGTH[size], le),
            }, [size])
        elif cat == "shirt":
            collar = parse_collar_size(g.size_label, allow_bare=True)
            if collar is None:
                flags.append(FitFlag("conflict", cat, f"Can't parse shirt size '{g.size_label}' "
                                     "(expected XS–XXL or collar inches e.g. 16\").", True, g.name))
                return None
            chest_mid = round(2.0 * collar + 9.0, 1)
            d = _Deduced(cat, g.name, {
                "collar": (collar, collar),
                "chest": (chest_mid - 1.25, chest_mid + 1.25),
                "back_length": (28.5, 30.0),
            }, [f'{collar:g}"'])
        else:
            flags.append(FitFlag("conflict", cat, f"Can't parse top size '{g.size_label}' "
                                 "(expected XS–XXL).", True, g.name))
            return None

    elif cat == "track_pants":
        size = parse_alpha_size(g.size_label)
        if size is None:
            flags.append(FitFlag("conflict", cat, f"Can't parse size '{g.size_label}'.", True, g.name))
            return None
        d = _Deduced(cat, g.name, {
            "waist": ELASTIC_WAIST[size],
            "inseam": ELASTIC_INSEAM[size],
            "thigh": ELASTIC_THIGH[size],
        }, [size])

    elif cat in TROUSER_CATEGORIES:
        waist, inseam = parse_waist_inseam(g.size_label)
        if waist is None:
            flags.append(FitFlag("conflict", cat, f"Can't parse waist from '{g.size_label}' "
                                 "(expected e.g. 32x30).", True, g.name))
            return None
        cut = detect_cut(g.name)
        thigh = _shift(THIGH_AT_W32[cut], (waist - 32) * THIGH_PER_WAIST_INCH)
        m: dict[str, Range] = {"waist": (waist, waist), "thigh": thigh}
        if inseam is not None:
            m["inseam"] = (inseam, inseam)
        elif cat != "shorts":
            m["inseam"] = user.inseam_range
            flags.append(FitFlag("info", cat, f"No inseam in '{g.size_label}'; using profile "
                                 f"inseam {user.inseam_range[0]:g}–{user.inseam_range[1]:g}in.",
                                 False, g.name))
        d = _Deduced(cat, g.name, m, [g.size_label])
        if cut in ("slim", "skinny") and g.fit_feedback == "ideal" and "thigh" in user.build_notes.lower():
            flags.append(FitFlag("conflict", cat,
                                 f"'{g.name}' looks like a {cut} cut rated ideal, but build notes "
                                 "say slim trousers bind on the thighs. Which is right?",
                                 True, g.name))

    elif cat == "footwear":
        uk, eu = parse_shoe_size(g.size_label)
        if uk is None and eu is None:
            flags.append(FitFlag("conflict", cat, f"Can't parse shoe size '{g.size_label}'.", True, g.name))
            return None
        if uk is None:
            uk = eu - 33.5  # type: ignore[operator]
        if eu is None:
            eu = uk_to_eu(uk)
        elif abs(uk_to_eu(uk) - eu) > 1.0:
            flags.append(FitFlag("warning", cat, f"'{g.size_label}': UK {uk:g} and EU {eu:g} "
                                 "don't match a standard conversion — check the label.", True, g.name))
        puk = (min(user.shoe_size_uk), max(user.shoe_size_uk))
        peu = (min(user.shoe_size_eu), max(user.shoe_size_eu))
        if not puk[0] - 0.5 <= uk <= puk[1] + 0.5:
            flags.append(FitFlag("conflict", cat, f"'{g.name}' is UK {uk:g}, outside profile UK sizes "
                                 f"{user.shoe_size_uk}. Update profile or check the label?", True, g.name))
        if not peu[0] - 1.0 <= eu <= peu[1] + 1.0:
            flags.append(FitFlag("conflict", cat, f"'{g.name}' is EU {eu:g}, outside profile EU sizes "
                                 f"{user.shoe_size_eu}.", True, g.name))
        d = _Deduced(cat, g.name, {"uk_size": (uk, uk), "eu_size": (eu, eu)},
                     [f"UK {uk:g}", f"EU {eu:g}"])
    else:  # pragma: no cover - guarded by Literal in config_loader
        return None

    _apply_feedback(d, g.fit_feedback)
    return d


# ---------------------------------------------------------------------------
# Merge, extrapolate, cross-check
# ---------------------------------------------------------------------------
def _merge(cat: str, items: list[_Deduced], flags: list[FitFlag]) -> CategoryTarget:
    t = CategoryTarget(category=cat, benchmarks=[i.garment for i in items])
    names = sorted({k for i in items for k in i.measurements})
    for name in names:
        rngs = [(i, i.measurements[name]) for i in items if name in i.measurements]
        merged: Optional[Range] = rngs[0][1]
        for _, r in rngs[1:]:
            merged = _intersect(merged, r) if merged else None
        if merged is None:
            lo = min(r[0] for _, r in rngs)
            hi = max(r[1] for _, r in rngs)
            merged = (lo, hi)
            flags.append(FitFlag("conflict", cat,
                                 f"Benchmarks disagree on {name}: "
                                 + "; ".join(f"{i.garment} {r[0]:g}–{r[1]:g}" for i, r in rngs)
                                 + ". Which one fits best?", True))
        hard = [i.hard_mins[name] for i in items if name in i.hard_mins]
        unit = "UK" if name == "uk_size" else "EU" if name == "eu_size" else "in"
        t.measurements[name] = MeasurementRange(name, merged[0], merged[1], unit,
                                                max(hard) if hard else None)
    labels = []
    for i in items:
        for s in i.size_labels:
            if s not in labels:
                labels.append(s)
    t.recommended_sizes = labels
    avg_w = sum(i.weight for i in items) / len(items)
    t.confidence = round(min(1.0, 0.6 + 0.15 * (len(items) - 1)) * avg_w, 2)
    return t


def _widen_with_profile(profile: ProfileConfig, targets: dict[str, CategoryTarget],
                        flags: list[FitFlag]) -> None:
    u = profile.user
    pw, pi = u.waist_range, u.inseam_range

    for cat in TROUSER_CATEGORIES & targets.keys():
        t = targets[cat]
        w = t.measurements.get("waist")
        if w:
            if _intersect((w.min, w.max), pw):
                w.min, w.max = min(w.min, pw[0]), max(w.max, pw[1])
            else:
                flags.append(FitFlag("conflict", cat,
                                     f"Benchmark waist {w.min:g}–{w.max:g}in is outside your profile "
                                     f"waist {pw[0]:g}–{pw[1]:g}in. Brand vanity sizing, or update profile?",
                                     True))
        ins = t.measurements.get("inseam")
        if ins:
            if _intersect((ins.min, ins.max), pi):
                ins.min, ins.max = min(ins.min, pi[0]), max(ins.max, pi[1])
            else:
                flags.append(FitFlag("conflict", cat,
                                     f"Benchmark inseam {ins.min:g}–{ins.max:g}in is outside your "
                                     f"profile inseam {pi[0]:g}–{pi[1]:g}in.", True))
        if w and ins:
            t.recommended_sizes = [f"{int(a) if a == int(a) else a}x{int(b) if b == int(b) else b}"
                                   for a in _steps(w.min, w.max, 1.0)
                                   for b in _steps(ins.min, ins.max, 1.0)]

    if "track_pants" in targets:
        t = targets["track_pants"]
        w = t.measurements.get("waist")
        if w and not (w.min <= pw[0] and pw[1] <= w.max):
            flags.append(FitFlag("warning", "track_pants",
                                 f"Elastic waist range {w.min:g}–{w.max:g}in only partly covers your "
                                 f"waist {pw[0]:g}–{pw[1]:g}in.", True))
        ins = t.measurements.get("inseam")
        if ins and not _intersect((ins.min, ins.max), pi):
            flags.append(FitFlag("info", "track_pants",
                                 f"Typical inseam for this size ({ins.min:g}–{ins.max:g}in) differs from "
                                 f"your {pi[0]:g}–{pi[1]:g}in; look for short/regular leg options."))

    if "footwear" in targets:
        t = targets["footwear"]
        uk = t.measurements["uk_size"]
        eu = t.measurements["eu_size"]
        puk = (min(u.shoe_size_uk), max(u.shoe_size_uk))
        peu = (min(u.shoe_size_eu), max(u.shoe_size_eu))
        # Out-of-profile benchmarks are flagged per garment in _deduce_one.
        if _intersect((uk.min, uk.max), puk):
            uk.min, uk.max = min(uk.min, puk[0]), max(uk.max, puk[1])
        if _intersect((eu.min, eu.max), peu):
            eu.min, eu.max = min(eu.min, peu[0]), max(eu.max, peu[1])
        t.recommended_sizes = [f"UK {s:g}" for s in u.shoe_size_uk] + [f"EU {s:g}" for s in u.shoe_size_eu]


def _steps(lo: float, hi: float, step: float) -> list[float]:
    out, v = [], lo
    while v <= hi + 1e-9:
        out.append(round(v, 1))
        v += step
    return out


def _extrapolate_trousers_from_profile(
    profile: ProfileConfig,
    targets: dict[str, CategoryTarget],
    flags: list[FitFlag],
) -> None:
    if TROUSER_CATEGORIES & targets.keys():
        return
    u = profile.user
    pw, pi = u.waist_range, u.inseam_range
    if "track_pants" in targets and "thigh" in targets["track_pants"].measurements:
        tp = targets["track_pants"]
        tp_thigh = tp.measurements["thigh"]
        thigh_lo, thigh_hi = tp_thigh.min, tp_thigh.max
        donor_name = "track_pants"
        conf = round(tp.confidence * 0.6, 2)
    else:
        avg_w = (pw[0] + pw[1]) / 2.0
        thigh_lo, thigh_hi = _shift(THIGH_AT_W32["athletic"], (avg_w - 32.0) * THIGH_PER_WAIST_INCH)
        donor_name = "user_profile"
        conf = 0.45

    hard_min = 25.0 if "thigh" in u.build_notes.lower() else None
    rec_sizes = [
        f"{int(a) if a == int(a) else a}x{int(b) if b == int(b) else b}"
        for a in _steps(pw[0], pw[1], 1.0)
        for b in _steps(pi[0], pi[1], 1.0)
    ]
    targets["smart_trousers"] = CategoryTarget(
        category="smart_trousers",
        measurements={
            "waist": MeasurementRange("waist", pw[0], pw[1], "in"),
            "inseam": MeasurementRange("inseam", pi[0], pi[1], "in"),
            "thigh": MeasurementRange("thigh", thigh_lo, thigh_hi, "in", hard_min),
        },
        recommended_sizes=rec_sizes,
        confidence=conf,
        extrapolated_from=donor_name,
    )
    flags.append(
        FitFlag(
            "info",
            "smart_trousers",
            f"No trouser benchmark — extrapolated from {donor_name} + profile stats "
            f"(confidence {conf:.0%}). Add an owned trouser to refine.",
        )
    )


def _extrapolate(targets: dict[str, CategoryTarget], flags: list[FitFlag]) -> None:
    for cat, donors in EXTRAPOLATE_FROM.items():
        if cat in targets:
            continue
        donor = next(
            (
                d
                for d in donors
                if d in targets
                and (
                    not targets[d].extrapolated_from
                    or (cat in TROUSER_CATEGORIES and d == "smart_trousers")
                )
            ),
            None,
        )
        if donor is None:
            continue
        src = targets[donor]
        t = CategoryTarget(category=cat, extrapolated_from=donor,
                           recommended_sizes=list(src.recommended_sizes),
                           confidence=round(src.confidence * 0.6, 2))
        for name, r in src.measurements.items():
            lo, hi = r.min, r.max
            if cat in TOP_CATEGORIES and donor in TOP_CATEGORIES:
                dc = TOP_EASE[cat][0] - TOP_EASE[donor][0]
                dl = TOP_EASE[cat][1] - TOP_EASE[donor][1]
                d = dc if name == "chest" else dl if name == "back_length" else 0.0
                lo, hi = lo + d, hi + d
            if cat == "shorts" and name == "inseam":
                continue
            t.measurements[name] = MeasurementRange(name, lo, hi, r.unit, r.hard_min)
        if cat == "shorts" and "waist" in t.measurements:
            w = t.measurements["waist"]
            t.recommended_sizes = [f"W{v:g}" for v in _steps(w.min, w.max, 1.0)]
        targets[cat] = t
        flags.append(FitFlag("info", cat, f"No benchmark garment — extrapolated from {donor} "
                             f"(confidence {t.confidence:.0%}). Add one to profile.yaml to improve."))


def _body_checks(profile: ProfileConfig, targets: dict[str, CategoryTarget],
                 benchmarks: list[BenchmarkGarment], flags: list[FitFlag]) -> None:
    u = profile.user
    # Rough frame-based expectation for alpha top size (used only as a sanity check).
    bmi = u.weight_kg / (u.height_cm / 100) ** 2
    idx = 1 if u.weight_kg < 64 else 2 if u.weight_kg < 78 else 3 if u.weight_kg < 90 else 4
    if bmi >= 27 and idx < 5:
        idx += 1
    expected = ALPHA_SIZES[idx]
    for g in benchmarks:
        if g.category in TOP_CATEGORIES | {"track_pants"}:
            s = parse_alpha_size(g.size_label)
            if s and abs(ALPHA_SIZES.index(s) - idx) >= 2:
                flags.append(FitFlag("warning", g.category,
                                     f"'{g.name}' is size {s}, but {u.height_cm:g}cm/{u.weight_kg:g}kg "
                                     f"usually suggests {expected}. Is the label right?", True, g.name))

    # Ideal back length ≈ 41% of height.
    ideal_back = round(u.height_cm * 0.41 / 2.54, 1)
    kt = targets.get("knitwear_top")
    if kt and "back_length" in kt.measurements and not kt.extrapolated_from:
        r = kt.measurements["back_length"]
        if not (r.min - 1.0 <= ideal_back <= r.max + 1.0):
            flags.append(FitFlag("warning", "knitwear_top",
                                 f"Deduced back length {r.min:g}–{r.max:g}in vs ~{ideal_back:g}in "
                                 "expected for your height.", True))

    # Thigh handling vs build notes.
    notes = u.build_notes.lower()
    if "thigh" in notes:
        anchored = [t for c, t in targets.items()
                    if c in TROUSER_CATEGORIES and not t.extrapolated_from
                    and t.measurements.get("thigh") and t.measurements["thigh"].hard_min is not None]
        if anchored:
            t = anchored[0]
            flags.append(FitFlag("info", t.category,
                                 f"Thigh minimum anchored at {t.measurements['thigh'].hard_min:g}in from "
                                 f"'{t.benchmarks[0]}'; slimmer cuts will be soft-flagged, not hidden."))
        else:
            flags.append(FitFlag("warning", "smart_trousers",
                                 "Build notes mention thick thighs but no trouser benchmark records thigh "
                                 "room (use fit_feedback: ideal_thigh_room or tight_thigh).", True))
        if "gape" in notes and "waist" in notes:
            flags.append(FitFlag("info", "smart_trousers",
                                 "Waist-gape + thigh-bind pattern: prefer athletic/tapered or relaxed "
                                 "cuts sized by thigh, then belt/tailor the waist."))


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def deduce_fit_profile(profile: ProfileConfig) -> FitProfile:
    flags: list[FitFlag] = []
    by_cat: dict[str, list[_Deduced]] = {}
    for g in profile.benchmark_garments:
        d = _deduce_one(g, profile, flags)
        if d is not None:
            by_cat.setdefault(d.category, []).append(d)

    targets: dict[str, CategoryTarget] = {}
    for cat, items in by_cat.items():
        if len({_norm_label(s) for i in items for s in i.size_labels}) > len(items[0].size_labels):
            flags.append(FitFlag("warning", cat,
                                 "Benchmarks in this category use different size labels: "
                                 + ", ".join(f"{i.garment} ({'/'.join(i.size_labels)})" for i in items),
                                 True))
        targets[cat] = _merge(cat, items, flags)

    _widen_with_profile(profile, targets, flags)
    _extrapolate_trousers_from_profile(profile, targets, flags)
    _extrapolate(targets, flags)
    _body_checks(profile, targets, profile.benchmark_garments, flags)
    return FitProfile(targets=targets, flags=flags)


_SINGLE_CATEGORY_FALLBACK: dict[str, str] = {
    "polo": "tshirt",
    "shirts": "shirt",
    "sweatshirt_hoodie": "knitwear_top",
    "hoodie_sweatshirt": "knitwear_top",
    "base_layer": "tshirt",
    "tracksuit": "track_pants",
}


def deduce_single_garment_measurements(
    name: str,
    category: str,
    size_label: Optional[str],
    fit_feedback: Optional[str],
    profile: ProfileConfig,
    fit_profile: Optional[FitProfile] = None,
) -> Optional[dict[str, dict[str, Any]]]:
    """Deduce JSON-serializable measurement ranges for a single owned wardrobe item."""
    cat = (category or "").strip().lower()
    mapped_cat = _SINGLE_CATEGORY_FALLBACK.get(cat, cat)
    fb = normalize_fit_feedback(fit_feedback)

    deduced: Optional[_Deduced] = None
    if size_label and size_label.strip() and mapped_cat in (
        TOP_CATEGORIES | TROUSER_CATEGORIES | {"track_pants", "footwear"}
    ):
        try:
            bm = BenchmarkGarment(
                name=name.strip() or "Wardrobe Item",
                category=mapped_cat,  # type: ignore[arg-type]
                size_label=size_label.strip(),
                fit_feedback=fb,  # type: ignore[arg-type]
            )
            deduced = _deduce_one(bm, profile, [])
        except Exception:
            deduced = None

    if deduced is not None:
        return {
            k: {
                "min": rng[0],
                "max": rng[1],
                "unit": "UK" if k == "uk_size" else "EU" if k == "eu_size" else "in",
                "hard_min": deduced.hard_mins.get(k),
            }
            for k, rng in deduced.measurements.items()
        }

    fp = fit_profile or deduce_fit_profile(profile)
    cat_target = fp.targets.get(mapped_cat)
    if cat_target is None:
        return None
    return {
        k: {"min": r.min, "max": r.max, "unit": r.unit, "hard_min": r.hard_min}
        for k, r in cat_target.measurements.items()
    }


def format_fit_report(fp: FitProfile) -> str:
    lines = ["Fit profile", "==========="]
    for cat in sorted(fp.targets):
        t = fp.targets[cat]
        src = f"extrapolated from {t.extrapolated_from}" if t.extrapolated_from else \
            f"from {len(t.benchmarks)} benchmark(s)"
        lines.append(f"\n{cat}  [{src}, confidence {t.confidence:.0%}]")
        lines.append(f"  sizes: {', '.join(t.recommended_sizes) or '-'}")
        for r in t.measurements.values():
            lines.append(f"  {r}")
    lines.append("\nFlags")
    lines.append("-----")
    lines.extend(f"  {f}" for f in fp.flags) if fp.flags else lines.append("  none")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Anatomical & Construction Fit-Notes Parsing & Learning
# ---------------------------------------------------------------------------
_FIT_ZONE_SPECS: dict[str, tuple[str, str, tuple[str, ...]]] = {
    "sleeve_arm": (
        "Sleeve/Arm",
        "upper",
        ("sleeves", "sleeve", "forearms", "forearm", "biceps", "bicep", "arms", "armhole", "armholes", "arm", "cuffs", "cuff"),
    ),
    "shoulder": (
        "Shoulder",
        "upper",
        ("shoulders", "shoulder", "yoke", "raglan"),
    ),
    "chest": (
        "Chest",
        "upper",
        ("chest", "pec", "pecs", "torso", "underarm", "pit to pit"),
    ),
    "thigh": (
        "Thigh",
        "lower",
        ("thighs", "thigh", "quads", "quad", "seat", "hips", "hip"),
    ),
    "waist": (
        "Waist",
        "lower",
        ("waistband", "waist", "midsection", "gape", "gaping"),
    ),
    "length": (
        "Length",
        "any",
        ("inseam", "hem", "length", "cropped", "longline"),
    ),
}

_FIT_POS_TERMS: tuple[str, ...] = (
    "comfortable",
    "comfy",
    "roomy",
    "plenty of room",
    "great room",
    "nice room",
    "ample room",
    "extra room",
    "good room",
    "ideal room",
    "fits well",
    "fits great",
    "good fit",
    "great fit",
    "stretchy",
    "stretch",
    "relaxed",
    "generous",
    "articulated",
    "moves well",
    "spot on",
    "perfect",
    "ideal",
    "room",
)

_FIT_NEG_TERMS: tuple[str, ...] = (
    "constricting",
    "uncomfortable",
    "restrictive",
    "restricts",
    "pinching",
    "pinches",
    "binding",
    "binds",
    "pulling",
    "pulls",
    "gaping",
    "gapes",
    "narrow",
    "tight",
    "snug",
)

_FIT_ALL_TERMS = tuple(sorted(set(_FIT_POS_TERMS) | set(_FIT_NEG_TERMS), key=len, reverse=True))
_FIT_POS_SET = frozenset(_FIT_POS_TERMS)
_FIT_SENTIMENT_RE = re.compile(
    r"(?<![a-z0-9])(" + "|".join(re.escape(t) for t in _FIT_ALL_TERMS) + r")(?![a-z0-9])",
    re.I,
)
_FIT_NEGATION_TOKENS = frozenset(
    {
        "not",
        "no",
        "never",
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

_UPPER_FIT_CATEGORIES = frozenset(
    {
        "knitwear_top",
        "outerwear",
        "shirts",
        "shirt",
        "tshirt",
        "polo",
        "hoodie_sweatshirt",
        "sweatshirt_hoodie",
        "base_layer",
    }
)
_LOWER_FIT_CATEGORIES = frozenset(
    {
        "smart_trousers",
        "chinos",
        "jeans",
        "track_pants",
        "shorts",
        "tracksuit",
    }
)

_ROOMY_CONSTRUCTION_CUES: tuple[str, ...] = (
    "4-way stretch",
    "four-way stretch",
    "comfort fit",
    "relaxed fit",
    "relaxed",
    "regular fit",
    "athletic fit",
    "athletic taper",
    "wide-tapered",
    "wide tapered",
    "wide leg",
    "wide-leg",
    "straight fit",
    "straight-leg",
    "straight leg",
    "pleated",
    "raglan",
    "dropped shoulder",
    "articulated",
    "gusset",
    "elasticated",
    "drawstring",
    "elastane",
    "stretch",
    "roomy",
)

_RESTRICTIVE_CONSTRUCTION_CUES: tuple[str, ...] = (
    "super slim",
    "spray on",
    "skinny fit",
    "skinny",
    "muscle fit",
    "compression",
    "slim-fit",
    "slim fit",
    "tailored slim",
    "tight fit",
)


@dataclass
class FitCue:
    zone: str
    zone_label: str
    region: str
    polarity: float  # >0 comfortable/roomy, <0 tight/restrictive
    cues: list[str] = field(default_factory=list)


@dataclass
class ContextualFitNotesProfile:
    """Learned region+zone comfort importance and sentiment from ``WardrobeItem.fit_notes``."""

    importance: dict[tuple[str, str], float] = field(default_factory=dict)
    sentiment: dict[tuple[str, str], float] = field(default_factory=dict)
    labels: dict[str, str] = field(default_factory=dict)


def combine_wardrobe_notes(wi: Any) -> str:
    """Combine unified ``user_notes``/``notes`` and any legacy ``fit_notes`` without duplication."""
    primary = (
        getattr(wi, "user_notes", None)
        if getattr(wi, "user_notes", None) is not None
        else getattr(wi, "notes", None)
    )
    parts: list[str] = []
    seen_low: list[str] = []
    for raw in (primary, getattr(wi, "fit_notes", None)):
        text = (raw or "").strip() if isinstance(raw, str) else ""
        if not text:
            continue
        low = text.lower()
        if any(low == s or low in s for s in seen_low):
            continue
        seen_low.append(low)
        parts.append(text)
    return ". ".join(parts)


def _category_body_region(category: Optional[str]) -> str:
    cat = (category or "").strip().lower()
    if cat in _UPPER_FIT_CATEGORIES:
        return "upper"
    if cat in _LOWER_FIT_CATEGORIES:
        return "lower"
    return "other"


def parse_fit_notes(fit_notes: Optional[str]) -> list[FitCue]:
    """Extract anatomical/construction fit cues from ``WardrobeItem.fit_notes``."""
    raw = (fit_notes or "").strip()
    if not raw:
        return []

    clauses = [
        c.strip()
        for c in re.split(r"[.;!\n]+|,|\b(?:but|yet|though)\b", raw, flags=re.I)
        if c and c.strip()
    ]
    out: list[FitCue] = []
    for clause in clauses:
        low = clause.lower()
        matched_zones: list[tuple[str, str, str]] = []
        for zone_key, (label, region, kws) in _FIT_ZONE_SPECS.items():
            if any(re.search(rf"(?<![a-z0-9]){re.escape(kw)}(?![a-z0-9])", low) for kw in kws):
                matched_zones.append((zone_key, label, region))
        if not matched_zones:
            continue

        pos_hits: list[str] = []
        neg_hits: list[str] = []
        for m in _FIT_SENTIMENT_RE.finditer(low):
            term = m.group(1)
            is_pos = term in _FIT_POS_SET
            prev_tokens = re.findall(r"[a-z0-9']+", low[: m.start()])[-3:]
            if any(tok in _FIT_NEGATION_TOKENS for tok in prev_tokens):
                is_pos = not is_pos
                tok_label = f"not {term}"
            else:
                tok_label = term
            (pos_hits if is_pos else neg_hits).append(tok_label)

        total = len(pos_hits) + len(neg_hits)
        if total == 0:
            continue
        polarity = round((len(pos_hits) - len(neg_hits)) / float(total), 4)
        cues = pos_hits + neg_hits
        for z_key, z_label, z_region in matched_zones:
            out.append(
                FitCue(
                    zone=z_key,
                    zone_label=z_label,
                    region=z_region,
                    polarity=polarity,
                    cues=cues,
                )
            )
    return out


def learn_fit_note_preferences(wardrobe_items: Sequence[Any]) -> ContextualFitNotesProfile:
    """Aggregate region-scoped zone fit sensitivities & comfort preferences across wardrobe items."""
    imp_acc: dict[tuple[str, str], float] = {}
    sent_acc: dict[tuple[str, str], float] = {}
    labels: dict[str, str] = {}

    for wi in wardrobe_items:
        notes_val = combine_wardrobe_notes(wi)
        if not notes_val:
            continue
        cues = parse_fit_notes(notes_val)
        if not cues:
            continue

        item_region = _category_body_region(getattr(wi, "category", None))
        rating = max(1, min(5, int(getattr(wi, "rating", 4) or 4)))
        pos_scale = {5: 1.3, 4: 1.0, 3: 0.7, 2: 0.3, 1: 0.0}.get(rating, 1.0)
        neg_scale = {1: 1.3, 2: 1.1, 3: 1.0, 4: 0.9, 5: 0.7}.get(rating, 1.0)

        for cue in cues:
            region = cue.region if cue.region != "any" else item_region
            if region == "other" or (item_region != "other" and cue.region != "any" and cue.region != item_region):
                continue
            scale = pos_scale if cue.polarity > 0 else neg_scale
            if scale <= 0.0:
                continue
            key = (region, cue.zone)
            labels[cue.zone] = cue.zone_label
            # Both positive comfort notes and negative tightness complaints elevate zone importance
            imp_acc[key] = imp_acc.get(key, 0.0) + max(0.35, abs(cue.polarity)) * scale
            sent_acc[key] = sent_acc.get(key, 0.0) + cue.polarity * scale

    return ContextualFitNotesProfile(
        importance={k: round(math.tanh(v), 4) for k, v in imp_acc.items() if v > 1e-6},
        sentiment={k: round(math.tanh(v), 4) for k, v in sent_acc.items()},
        labels=labels,
    )


def evaluate_product_fit_notes(
    category: Optional[str],
    product_text: str,
    fit_note_prefs: Optional[ContextualFitNotesProfile],
) -> tuple[float, list[str]]:
    """Apply soft fit-confidence adjustment & badges from learned ``fit_notes`` preferences."""
    if fit_note_prefs is None or not fit_note_prefs.importance:
        return 0.0, []

    region = _category_body_region(category)
    if region == "other":
        return 0.0, []

    region_zones = [
        (zone, imp)
        for (reg, zone), imp in fit_note_prefs.importance.items()
        if reg == region and imp >= 0.30
    ]
    if not region_zones:
        return 0.0, []

    region_zones.sort(key=lambda pair: (-pair[1], pair[0]))
    top_zone, top_imp = region_zones[0]
    zone_label = fit_note_prefs.labels.get(top_zone, top_zone.replace("_", " ").title())

    low = (product_text or "").lower()
    roomy_hits = [kw for kw in _ROOMY_CONSTRUCTION_CUES if kw in low]
    tight_hits = [kw for kw in _RESTRICTIVE_CONSTRUCTION_CUES if kw in low]

    if roomy_hits and not tight_hits:
        delta = round(min(7.5, 6.0 * top_imp + 1.0 * min(2, len(roomy_hits) - 1)), 1)
        return delta, [f"Matches {zone_label} Comfort Note"]

    if tight_hits:
        delta = round(max(-7.5, -6.0 * top_imp), 1)
        return delta, [f"Check {zone_label} Room (Fit Note)"]

    return 0.0, []
