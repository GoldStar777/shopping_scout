"""Milestone 1 verification: YAML loading, DB creation, fit deduction.

Run:  .venv/bin/python scripts/verify_milestone1.py
Exits non-zero on any failure.
"""

from __future__ import annotations

import sys
import tempfile
import traceback
from datetime import timedelta
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from sqlalchemy import func, inspect, select  # noqa: E402
from sqlalchemy.orm import Session  # noqa: E402

from app.config_loader import (  # noqa: E402
    ConfigError,
    ProfileConfig,
    SourcesConfig,
    load_all_configs,
    load_discounts,
)
from app.database import (  # noqa: E402
    DEFAULT_DB_PATH,
    FeedbackAction,
    LearnedWeights,
    PriceHistory,
    Product,
    UserFeedback,
    WardrobeItem,
    init_db,
    utcnow,
)
from app.fit_engine import (  # noqa: E402
    deduce_fit_profile,
    format_fit_report,
    parse_collar_size,
    parse_plain_english_size,
    parse_shoe_size,
    parse_waist_inseam,
)

results: list[tuple[str, bool, str]] = []


def check(name: str):
    def deco(fn):
        try:
            detail = fn() or ""
            results.append((name, True, detail))
        except Exception as exc:  # noqa: BLE001
            results.append((name, False, f"{exc!r}\n{traceback.format_exc()}"))
        return fn
    return deco


# --------------------------------------------------------------------- configs
cfg = None


@check("Load + validate all three YAML configs")
def _():
    global cfg
    cfg = load_all_configs()
    p, s, d = cfg.profile, cfg.sources, cfg.discounts
    assert p.user.waist_range == (32, 33)
    assert len(p.benchmark_garments) >= 3
    assert len(p.brand_affinities) >= 3
    assert "half-zip" in p.style_preferences.preferred_details
    assert len(s.whitelisted_sources) == 16
    by_name = {src.name: src for src in s.whitelisted_sources}
    for mens_name in (
        "M&S Autograph",
        "Central Sports Badminton/Court",
        "boohooMAN Mens",
        "Crew Clothing Mens Sale",
        "Lyle & Scott Mens Sale",
        "TM Lewin Mens Sale",
        "Percival Mens Sale",
        "Folk Clothing Mens Sale",
    ):
        assert mens_name in by_name, f"Missing expected source {mens_name}"
        assert by_name[mens_name].gender == "mens", f"{mens_name} should have gender='mens'"
    for non_root_name in ("Central Sports Badminton/Court", "boohooMAN Mens"):
        assert urlparse(str(by_name[non_root_name].url)).path not in ("", "/"), (
            f"{non_root_name} must point to a real collection/listing URL, not domain root"
        )
    assert s.cross_gender_rules.allows("footwear", "EU 42.5")
    assert not s.cross_gender_rules.allows("dresses", "M")
    assert d.for_brand("castore").discount_pct == 15
    return (f"{len(p.benchmark_garments)} benchmarks, {len(s.whitelisted_sources)} sources, "
            f"{len(d.brand_discounts)} brand discounts")


@check("Invalid configs are rejected with clear errors")
def _():
    with tempfile.TemporaryDirectory() as td:
        bad = Path(td) / "discounts.yaml"
        bad.write_text("brand_discounts:\n  - brand: X\n    discount_pct: 150\n    portal: Y\n")
        try:
            load_discounts(bad)
            raise AssertionError("discount_pct=150 should fail")
        except ConfigError as e:
            assert "discount_pct" in str(e)
        bad.write_text("brand_discounts: [\n")
        try:
            load_discounts(bad)
            raise AssertionError("broken YAML should fail")
        except ConfigError as e:
            assert "Invalid YAML" in str(e)
    data = cfg.profile.model_dump()
    data["benchmark_garments"][0]["category"] = "hat"
    try:
        ProfileConfig.model_validate(data)
        raise AssertionError("unknown category should fail")
    except Exception:
        pass
    data = cfg.profile.model_dump()
    data["user"]["typo_field"] = 1
    try:
        ProfileConfig.model_validate(data)
        raise AssertionError("unknown key should fail")
    except Exception:
        pass
    src_data = cfg.sources.model_dump(mode="json")
    src_data["whitelisted_sources"][0]["gender"] = "invalid_gender"
    try:
        SourcesConfig.model_validate(src_data)
        raise AssertionError("invalid source gender should fail")
    except Exception:
        pass
    return "out-of-range %, broken YAML, unknown category, unknown key, invalid source gender all rejected"


# -------------------------------------------------------------------- database
@check("Create data/wardrobe.db with all tables")
def _():
    engine = init_db(DEFAULT_DB_PATH)
    tables = set(inspect(engine).get_table_names())
    expected = {"wardrobe_items", "products", "price_history", "user_feedback", "learned_weights"}
    assert expected <= tables, tables
    init_db(DEFAULT_DB_PATH)  # idempotent
    with Session(engine) as s:
        assert s.scalar(select(func.count()).select_from(LearnedWeights)) == 1
    engine.dispose()
    return f"{DEFAULT_DB_PATH.relative_to(ROOT)} -> {sorted(tables)}"


@check("DB round-trip: product, price history, feedback, cascade delete")
def _():
    with tempfile.TemporaryDirectory() as td:
        engine = init_db(Path(td) / "t.db")
        with Session(engine) as s:
            p = Product(url="https://example.com/p/1", source_name="Test", brand="Castore",
                        title="Test Half-Zip", current_price=40.0, rrp=80.0,
                        sizes_available=["M"], tags=["breathable"])
            now = utcnow()
            p.price_history = [PriceHistory(price=60.0, scraped_at=now - timedelta(days=30)),
                               PriceHistory(price=40.0, scraped_at=now)]
            p.feedback = [UserFeedback(action=FeedbackAction.SAVE, goodness_at_time=80, deal_at_time=70)]
            s.add(p)
            s.add(WardrobeItem(name="Crew Half-Zip", category="knitwear_top", size_label="M",
                               is_benchmark=True, product=p))
            s.commit()
            low = s.scalar(select(func.min(PriceHistory.price)).where(PriceHistory.product_id == p.id))
            assert low == 40.0
            assert s.get(Product, p.id).feedback[0].action is FeedbackAction.SAVE
            s.delete(p)
            s.commit()
            assert s.scalar(select(func.count()).select_from(PriceHistory)) == 0
            assert s.scalar(select(func.count()).select_from(UserFeedback)) == 0
            assert s.scalars(select(WardrobeItem)).one().product_id is None
        engine.dispose()
    return "insert/query/90-day-low/cascade/SET NULL OK"


# ------------------------------------------------------------------ fit engine
fp = None


@check("Size-label parsers")
def _():
    assert parse_waist_inseam("32x30") == (32, 30)
    assert parse_waist_inseam("32W 30L") == (32, 30)
    assert parse_waist_inseam("W33 L29") == (33, 29)
    assert parse_waist_inseam("32R") == (32, None)
    assert parse_collar_size('15.5"') == 15.5
    assert parse_collar_size('16"') == 16.0
    assert parse_collar_size('16.5"') == 16.5
    assert parse_collar_size("16 inch collar") == 16.0
    assert parse_shoe_size("UK 8.5 / EU 42.5") == (8.5, 42.5)
    assert parse_shoe_size("43") == (None, 43)
    assert "Top" in parse_plain_english_size("M", "knitwear_top")["display"]
    assert parse_plain_english_size("32W 30L", "smart_trousers")["display"] == '32" waist × 30" inseam'
    assert parse_plain_english_size("16 inch collar", "shirts")["display"] == '16" collar'
    assert parse_plain_english_size("UK 8.5 / EU 42.5", "footwear")["display"] == "UK 8.5 / EU 42.5"


@check("Deduce fit profile from benchmark_garments")
def _():
    global fp
    fp = deduce_fit_profile(cfg.profile)
    t = fp.targets
    for cat in ("knitwear_top", "track_pants", "footwear"):
        assert cat in t and not t[cat].extrapolated_from, cat
    assert t["knitwear_top"].measurements["chest"].min == 40.5
    assert t["smart_trousers"].extrapolated_from == "track_pants"
    st = t["smart_trousers"].measurements
    assert (st["waist"].min, st["waist"].max) == (32, 33)
    assert (st["inseam"].min, st["inseam"].max) == (29, 30)
    assert st["thigh"].hard_min == 25.0
    assert t["outerwear"].extrapolated_from == "knitwear_top"
    assert t["outerwear"].measurements["chest"].min == 43.5
    assert not fp.conflicts, [str(c) for c in fp.conflicts]

    # Adding a second agreeing track_pants benchmark raises track_pants confidence above knitwear_top
    data_2tp = cfg.profile.model_dump()
    data_2tp["benchmark_garments"].append(
        {
            "name": "Adidas Woven Mesh-Lined Tracksuit Bottoms",
            "category": "track_pants",
            "size_label": "M",
            "fit_feedback": "ideal",
            "visual_anchor": False,
        }
    )
    fp_2tp = deduce_fit_profile(ProfileConfig.model_validate(data_2tp))
    assert fp_2tp.targets["track_pants"].confidence > fp_2tp.targets["knitwear_top"].confidence

    # Explicit trouser benchmark with ideal_thigh_room retains 26.0in thigh hard_min
    data = cfg.profile.model_dump()
    data["benchmark_garments"].append(
        {
            "name": "Wide-Tapered Wool Trousers",
            "category": "smart_trousers",
            "size_label": "32x30",
            "fit_feedback": "ideal_thigh_room",
        }
    )
    fp_trouser = deduce_fit_profile(ProfileConfig.model_validate(data))
    assert not fp_trouser.targets["smart_trousers"].extrapolated_from
    assert fp_trouser.targets["smart_trousers"].measurements["thigh"].hard_min == 26.0
    return f"{len(t)} category targets, {len(fp.flags)} flags, 0 conflicts"


@check("Soft garment evaluation (never rejects)")
def _():
    slim = fp.evaluate_garment("smart_trousers", {"thigh": 23.0, "waist": 32})
    assert any("bind" in f.message for f in slim)
    assert all(f.severity != "conflict" for f in slim)
    assert fp.evaluate_garment("smart_trousers", {"thigh": 27.0}) == []
    assert fp.evaluate_garment("knitwear_top", size_label="XL")


@check("Conflict detection on deliberately inconsistent profile")
def _():
    data = cfg.profile.model_dump()
    data["benchmark_garments"] += [
        {"name": "Zara Slim Chinos", "category": "chinos", "size_label": "36x34", "fit_feedback": "ideal"},
        {"name": "Random Tee", "category": "knitwear_top", "size_label": "XXL", "fit_feedback": "ideal"},
        {"name": "Nike Pegasus", "category": "footwear", "size_label": "UK 11 / EU 39", "fit_feedback": "ideal"},
        {"name": "Mystery Jumper", "category": "knitwear_top", "size_label": "Size 4", "fit_feedback": "ideal"},
    ]
    bad = deduce_fit_profile(ProfileConfig.model_validate(data))
    msgs = " | ".join(str(f) for f in bad.conflicts)
    assert "slim cut rated ideal" in msgs  # slim vs thick-thigh notes
    assert "waist" in msgs and "inseam" in msgs  # 36x34 vs profile
    assert "disagree on chest" in msgs  # M vs XXL
    assert "Can't parse top size" in msgs
    assert "UK 11" in msgs
    assert any("don't match a standard conversion" in f.message for f in bad.flags)
    assert all(f.needs_clarification for f in bad.conflicts)
    return f"{len(bad.conflicts)} conflicts flagged for clarification"


# ---------------------------------------------------------------------- report
if __name__ == "__main__":
    if fp is not None:
        print(format_fit_report(fp))
        print()
    print("Milestone 1 verification")
    print("========================")
    for name, ok, detail in results:
        print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  — {detail}" if ok and detail else ""))
        if not ok:
            print(detail)
    failed = sum(not ok for _, ok, _ in results)
    print(f"\n{len(results) - failed}/{len(results)} checks passed")
    sys.exit(1 if failed else 0)
