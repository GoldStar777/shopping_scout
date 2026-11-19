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

import re
from dataclasses import dataclass, field
from typing import Any, Literal, Optional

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
    """'32x30', 'W32 L30', '32/30', '32R' -> (32, 30 | None)."""
    lab = label.upper()
    m = re.search(r"W?\s*(\d{2}(?:\.5)?)\s*(?:[X/]|\s+L)\s*L?\s*(\d{2}(?:\.5)?)", lab)
    if m:
        return float(m.group(1)), float(m.group(2))
    m = re.search(r"W?\s*(\d{2}(?:\.5)?)\s*(?:IN|\"|R|S|L)?\b", lab)
    return (float(m.group(1)), None) if m else (None, None)


def parse_shoe_size(label: str) -> tuple[Optional[float], Optional[float]]:
    """'UK 8.5 / EU 42.5' -> (8.5, 42.5). Bare numbers < 20 are treated as UK."""
    lab = label.upper()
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
    m = d.measurements
    if fb == "ideal_thigh_room" and "thigh" in m:
        d.hard_mins["thigh"] = m["thigh"][0]
        m["thigh"] = (m["thigh"][0], m["thigh"][1] + 1.5)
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
    cat, user = g.category, profile.user

    if cat in TOP_CATEGORIES:
        size = parse_alpha_size(g.size_label)
        if size is None:
            flags.append(FitFlag("conflict", cat, f"Can't parse top size '{g.size_label}' "
                                 "(expected XS–XXL).", True, g.name))
            return None
        ce, le = TOP_EASE[cat]
        d = _Deduced(cat, g.name, {
            "chest": _shift(TOP_CHEST[size], ce),
            "back_length": _shift(TOP_BACK_LENGTH[size], le),
        }, [size])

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
    fb = (fit_feedback or "ideal").strip().lower()
    valid_fbs = {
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
    }
    if fb not in valid_fbs:
        fb = "ideal"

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
