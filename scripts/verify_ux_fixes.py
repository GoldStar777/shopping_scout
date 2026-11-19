"""Verification for AI inspection timeout/fallback fixes, form simplification,
1-5 fit rating scale, unified note parsing, and full wardrobe item editing.

Run:  .venv/bin/python scripts/verify_ux_fixes.py
Exits non-zero on any failure.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import sqlite3
import sys
import tempfile
import time
import traceback
import warnings
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient  # noqa: E402
import httpx  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402
from sqlalchemy import create_engine, inspect, select  # noqa: E402
from sqlalchemy.orm import Session  # noqa: E402

import app.ai_inspector as ai_inspector  # noqa: E402
import app.main as main_mod  # noqa: E402
from app.ai_inspector import (  # noqa: E402
    DEFAULT_GEMINI_FALLBACK_MODEL,
    DEFAULT_GEMINI_LITE_MODEL,
    DEFAULT_GEMINI_MODEL,
    GEMINI_HTTP_TIMEOUT_MS,
    GEMINI_MODEL,
    INSPECTOR_CACHE_PATH,
    NO_API_KEY_MESSAGE,
    InspectorCache,
    _prepare_image_for_gemini,
    discover_best_flash_model,
    enrich_garment_from_details,
    inspect_garment_image,
    inspect_garment_url,
    is_screenshot_filename,
    reset_gemini_model_cache,
    reset_inspector_cache,
    resolve_brand_size_guide,
)
from app.config_loader import CONFIG_DIR, ProfileConfig, load_all_configs  # noqa: E402
from app.database import (  # noqa: E402
    DEFAULT_DB_PATH,
    FeedbackAction,
    LearnedWeights,
    Product,
    UserFeedback,
    WardrobeItem,
    init_db,
)
from app.fit_engine import (  # noqa: E402
    BUILTIN_BRAND_SIZE_CHARTS,
    FIT_RATING_SCALE,
    FIT_RATING_TO_FEEDBACK,
    combine_wardrobe_notes,
    deduce_fit_profile,
    deduce_single_garment_measurements,
    fit_feedback_to_rating,
    learn_fit_note_preferences,
    normalize_fit_feedback,
    parse_fit_notes,
)
from app.main import app  # noqa: E402
from app.scoring_engine import (  # noqa: E402
    _compute_anchor_centroid,
    learn_contextual_fabric_affinities,
    learn_styling_usage_preferences,
    parse_styling_usage_cues,
    parse_unified_wardrobe_notes,
    score_product,
)
from app.vision_engine import (  # noqa: E402
    DEFAULT_ANCHOR_DIR,
    DEFAULT_CACHE_PATH,
    WISHLIST_TASTE_WEIGHT,
    bytes_to_embedding,
    cosine_similarity,
    get_positive_taste_centroid,
    get_vision_engine,
    l2_normalize,
)

CHECKS: list[tuple[str, object]] = []
results: list[tuple[str, bool, str]] = []


def check(name: str):
    def deco(fn):
        CHECKS.append((name, fn))
        return fn

    return deco


def _png_bytes(bg: tuple[int, int, int], accent: tuple[int, int, int]) -> bytes:
    img = Image.new("RGB", (256, 256), bg)
    draw = ImageDraw.Draw(img)
    draw.rectangle((40, 32, 216, 224), fill=bg, outline=accent, width=6)
    draw.rectangle((64, 108, 192, 138), fill=accent)
    buf = BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _copy_workspace_to_temp(td_path: Path) -> dict[str, Path]:
    td_path.mkdir(parents=True, exist_ok=True)
    db_path = td_path / "wardrobe.db"
    cache_path = td_path / "embedding_cache.sqlite"
    anchor_dir = td_path / "anchor_images"
    wishlist_dir = td_path / "wishlist_images"
    config_dir = td_path / "config"

    src_db = sqlite3.connect(str(DEFAULT_DB_PATH))
    dst_db = sqlite3.connect(str(db_path))
    try:
        src_db.backup(dst_db)
    finally:
        dst_db.close()
        src_db.close()

    if DEFAULT_CACHE_PATH.is_file():
        src_c = sqlite3.connect(str(DEFAULT_CACHE_PATH))
        dst_c = sqlite3.connect(str(cache_path))
        try:
            src_c.backup(dst_c)
        finally:
            dst_c.close()
            src_c.close()

    anchor_dir.mkdir(parents=True, exist_ok=True)
    for p in DEFAULT_ANCHOR_DIR.iterdir():
        if p.is_file() and p.name != ".gitkeep":
            shutil.copyfile(p, anchor_dir / p.name)
    wishlist_dir.mkdir(parents=True, exist_ok=True)
    shutil.copytree(CONFIG_DIR, config_dir)

    return {
        "db_path": db_path,
        "cache_path": cache_path,
        "anchor_dir": anchor_dir,
        "wishlist_dir": wishlist_dir,
        "config_dir": config_dir,
    }


class _ScopedAppWorkspace:
    def __init__(self, paths: dict[str, Path]):
        self.paths = paths
        self.prev: dict[str, object] = {}

    def __enter__(self):
        for key in ("db_path", "cache_path", "anchor_dir", "wishlist_dir", "config_dir", "engine"):
            self.prev[key] = getattr(app.state, key, None)
        app.state.db_path = self.paths["db_path"]
        app.state.cache_path = self.paths["cache_path"]
        app.state.anchor_dir = self.paths["anchor_dir"]
        app.state.wishlist_dir = self.paths["wishlist_dir"]
        app.state.config_dir = self.paths["config_dir"]
        app.state.engine = None
        return self.paths

    def __exit__(self, *exc):
        if getattr(app.state, "engine", None) is not None:
            app.state.engine.dispose()
        for key, val in self.prev.items():
            setattr(app.state, key, val)


# ------------------------------------------------------------------ Check 1
@check("1-5 Fit Rating scale mapping, legacy profile compatibility & fit_rating DB migration")
def _():
    assert len(FIT_RATING_SCALE) == 5
    assert FIT_RATING_TO_FEEDBACK == {
        5: "ideal",
        4: "good",
        3: "layering_relaxed",
        2: "slightly_tight",
        1: "poor",
    }
    for score, expected_fb in FIT_RATING_TO_FEEDBACK.items():
        assert normalize_fit_feedback(score) == expected_fb
        assert normalize_fit_feedback(str(score)) == expected_fb
        assert fit_feedback_to_rating(expected_fb) == score

    # Legacy string values remain valid and map cleanly
    assert normalize_fit_feedback("ideal_thigh_room") == "ideal_thigh_room"
    assert fit_feedback_to_rating("ideal_thigh_room") == 5
    assert fit_feedback_to_rating("slightly_loose") == 3
    assert fit_feedback_to_rating("too_tight") == 1

    cfg = load_all_configs()
    # BenchmarkGarment accepts both 1-5 and legacy strings
    data = cfg.profile.model_dump()
    data["benchmark_garments"].append(
        {
            "name": "Layering Overshirt",
            "category": "shirts",
            "size_label": "M",
            "fit_feedback": 3,
        }
    )
    data["benchmark_garments"].append(
        {
            "name": "Wide-Tapered Wool Trousers",
            "category": "smart_trousers",
            "size_label": "32x30",
            "fit_feedback": "ideal_thigh_room",
        }
    )
    prof = ProfileConfig.model_validate(data)
    fp = deduce_fit_profile(prof)
    assert "shirt" in fp.targets
    # Layering relaxed widens chest max by +0.5 vs standard M shirt ease (43.5 -> 44.0)
    assert fp.targets["shirt"].measurements["chest"].max == 44.0, fp.targets["shirt"]
    assert fp.targets["smart_trousers"].measurements["thigh"].hard_min == 26.0

    # Single garment deduction across 1..5
    m_3 = deduce_single_garment_measurements("Jumper", "knitwear_top", "M", "3", cfg.profile)
    m_2 = deduce_single_garment_measurements("Jumper", "knitwear_top", "M", "2", cfg.profile)
    m_1 = deduce_single_garment_measurements("Jumper", "knitwear_top", "M", "1", cfg.profile)
    assert m_3 is not None and m_3["chest"]["max"] == 43.5
    assert m_2 is not None and m_2["chest"]["min"] == 41.5  # slightly_tight shifts +1.0
    assert m_1 is not None

    # Safe startup ALTER TABLE migration adds fit_rating column
    with tempfile.TemporaryDirectory() as td:
        legacy_db = Path(td) / "legacy_fit_rating.db"
        eng = create_engine(f"sqlite:///{legacy_db}", future=True)
        with eng.begin() as conn:
            conn.exec_driver_sql(
                """
                CREATE TABLE wardrobe_items (
                    id INTEGER PRIMARY KEY,
                    name VARCHAR(255) NOT NULL,
                    brand VARCHAR(120),
                    category VARCHAR(50) NOT NULL,
                    size_label VARCHAR(50),
                    fit_feedback VARCHAR(50),
                    colour VARCHAR(50),
                    is_benchmark BOOLEAN NOT NULL DEFAULT 0,
                    use_as_visual_anchor BOOLEAN NOT NULL DEFAULT 1,
                    image_path VARCHAR(500),
                    embedding BLOB,
                    measurements JSON,
                    notes TEXT,
                    rating INTEGER NOT NULL DEFAULT 4,
                    user_notes TEXT,
                    fabric_summary TEXT,
                    fit_notes TEXT,
                    product_id INTEGER,
                    created_at DATETIME
                )
                """
            )
            conn.exec_driver_sql(
                "INSERT INTO wardrobe_items (name, category, fit_feedback, is_benchmark) "
                "VALUES ('Old Shirt', 'shirts', 'ideal', 0)"
            )
        eng.dispose()

        migrated = init_db(legacy_db)
        try:
            cols = {c["name"] for c in inspect(migrated).get_columns("wardrobe_items")}
            assert "fit_rating" in cols
        finally:
            migrated.dispose()

    return "1-5 Fit Rating scale, legacy string compatibility, deductions & DB migration OK"


# ------------------------------------------------------------------ Check 2
@check("Unified note parsing extracts fit, fabric/sensory, AND styling/usage cues")
def _():
    note_txt = "Only wear open as an overshirt/shacket, very soft fabric, great room in sleeves"
    parsed = parse_unified_wardrobe_notes(note_txt)
    assert any(c.zone == "sleeve_arm" and c.polarity > 0 for c in parsed["fit_cues"]), parsed
    assert parsed["sensory"][0] > 0.5, parsed["sensory"]
    assert any(c.key == "overshirt_shacket" and c.polarity > 0 for c in parsed["styling_cues"]), parsed

    # Check additional styling cues + negation
    cues_multi = parse_styling_usage_cues(
        "Great for layering and casual loungewear, never wear for formal office"
    )
    by_key = {c.key: c.polarity for c in cues_multi}
    assert by_key.get("layering", 0.0) > 0
    assert by_key.get("loungewear", 0.0) > 0
    assert by_key.get("formal_smart", 0.0) < 0

    # End-to-end learning from a single unified user_notes field (plus legacy fit_notes compatibility)
    shirt_wi = WardrobeItem(
        name="Twill Work Shirt",
        category="shirts",
        fabric_summary="Soft brushed cotton twill",
        rating=5,
        user_notes=note_txt,
    )
    legacy_wi = WardrobeItem(
        name="Legacy Track Top",
        category="outerwear",
        rating=4,
        fit_notes="Shoulders feel roomy",
        user_notes="Great for sport and gym",
    )
    assert "Shoulders feel roomy" in combine_wardrobe_notes(legacy_wi)
    assert "Great for sport and gym" in combine_wardrobe_notes(legacy_wi)

    fit_prefs = learn_fit_note_preferences([shirt_wi, legacy_wi])
    fab_prefs = learn_contextual_fabric_affinities([shirt_wi])
    style_prefs = learn_styling_usage_preferences([shirt_wi, legacy_wi])

    assert fit_prefs.importance.get(("upper", "sleeve_arm"), 0.0) > 0.3
    assert fit_prefs.importance.get(("upper", "shoulder"), 0.0) > 0.3
    assert fab_prefs.affinities.get(("tops_shirts", "crisp_natural_woven"), 0.0) > 0.5
    assert style_prefs.affinities.get("overshirt_shacket", 0.0) > 0.7
    assert style_prefs.affinities.get("sport_active", 0.0) > 0.5

    cfg = load_all_configs()
    overshirt = Product(
        id=971,
        url="https://example.com/overshirt",
        source_name="Test",
        brand="COS",
        title="Structured Heavy Twill Overshirt",
        category="shirts",
        fabric="Brushed cotton twill",
        current_price=55.0,
        rrp=85.0,
        sizes_available=["M"],
    )
    dress_shirt = Product(
        id=972,
        url="https://example.com/dress-shirt",
        source_name="Test",
        brand="COS",
        title="Classic Slim Poplin Dress Shirt",
        category="shirts",
        fabric="100% Cotton Poplin",
        current_price=55.0,
        rrp=85.0,
        sizes_available=["M"],
    )
    trousers = Product(
        id=973,
        url="https://example.com/trousers",
        source_name="Test",
        brand="COS",
        title="Tailored Wool Trousers",
        category="smart_trousers",
        fabric="100% Wool",
        current_price=70.0,
        rrp=100.0,
        sizes_available=["32x30"],
    )

    s_base = score_product(
        overshirt,
        profile=cfg.profile,
        discounts_cfg=cfg.discounts,
        sources_cfg=cfg.sources,
        persist=False,
    )
    s_boosted = score_product(
        overshirt,
        profile=cfg.profile,
        discounts_cfg=cfg.discounts,
        sources_cfg=cfg.sources,
        fit_note_prefs=fit_prefs,
        fabric_affinities=fab_prefs,
        styling_prefs=style_prefs,
        persist=False,
    )
    assert s_boosted.subscores["styling_notes_adj"] > 0
    assert "Matches Styling Note (Overshirt / Shacket)" in s_boosted.badges
    assert s_boosted.goodness_score > s_base.goodness_score

    s_dress = score_product(
        dress_shirt,
        profile=cfg.profile,
        discounts_cfg=cfg.discounts,
        sources_cfg=cfg.sources,
        styling_prefs=style_prefs,
        persist=False,
    )
    assert s_dress.subscores["styling_notes_adj"] == 0.0

    s_trousers = score_product(
        trousers,
        profile=cfg.profile,
        discounts_cfg=cfg.discounts,
        sources_cfg=cfg.sources,
        styling_prefs=style_prefs,
        persist=False,
    )
    assert s_trousers.subscores["styling_notes_adj"] == 0.0

    return f"Unified note parsing OK (overshirt +{s_boosted.subscores['styling_notes_adj']} G)"


# ------------------------------------------------------------------ Check 3
@check("AI Inspector self-healing discovery, HttpOptions timeout, no-key fast fallback & screenshot cleanup")
def _():
    assert DEFAULT_GEMINI_MODEL == "gemini-3.5-flash-lite"
    assert DEFAULT_GEMINI_FALLBACK_MODEL == "gemini-3.8-flash"
    assert DEFAULT_GEMINI_LITE_MODEL == "gemini-3.5-flash-lite"
    assert GEMINI_MODEL == "gemini-3.5-flash-lite"
    assert GEMINI_HTTP_TIMEOUT_MS == 12_000
    assert main_mod.INSPECT_ENDPOINT_TIMEOUT_SECONDS == 25.0

    # Verify HttpOptions(timeout=12_000) is passed to genai.Client and ClientError(404) triggers discovery + retry
    import google.genai as real_genai
    from google.genai.errors import ClientError

    captured_clients: list[dict] = []
    orig_client_cls = real_genai.Client
    orig_cache_path = ai_inspector.GEMINI_MODEL_CACHE_PATH
    orig_inspector_cache = ai_inspector.INSPECTOR_CACHE_PATH
    prev_model_env = os.environ.pop("GEMINI_MODEL", None)

    class _SpyClient:
        def __init__(self, *, api_key=None, http_options=None, **kwargs):
            captured_clients.append({"api_key": api_key, "http_options": http_options})
            self.calls: list[str] = []
            self.models = SimpleNamespace(
                generate_content=self._generate_content,
            )

        def _generate_content(self, *, model, contents, config):
            del contents, config
            self.calls.append(model)
            return SimpleNamespace(
                text='{"title":"Navy Knit","brand":"Reiss","sub_range":null,'
                '"category":"knitwear_top","estimated_size":"M",'
                '"fabric_composition":"Merino wool","description":"Fine merino knit.",'
                '"title_confidence":90,"brand_confidence":85,"category_confidence":95,'
                '"size_confidence":70,"fabric_confidence":80,"reasoning_notes":"OK"}'
            )

        def close(self):
            return None

    class _SelfHealingSpyClient:
        def __init__(self):
            self.calls: list[str] = []
            self.list_calls = 0
            self.models = SimpleNamespace(
                generate_content=self._generate_content,
                list=self._list_models,
            )

        def _list_models(self):
            self.list_calls += 1
            return [
                SimpleNamespace(name="models/gemini-4.0-flash-embedding", supported_actions=["embedContent"]),
                SimpleNamespace(name="models/gemini-3.9-flash-lite", supported_actions=["generateContent"]),
                SimpleNamespace(name="models/gemini-3.9-flash", supported_actions=["generateContent"]),
            ]

        def _generate_content(self, *, model, contents, config):
            del contents, config
            self.calls.append(model)
            if model == "gemini-3.5-flash-lite":
                raise ClientError(
                    404,
                    {"error": {"code": 404, "status": "NOT_FOUND", "message": "Model not found"}},
                )
            return SimpleNamespace(
                text='{"title":"Navy Knit","brand":"Reiss","sub_range":null,'
                '"category":"knitwear_top","estimated_size":"M",'
                '"fabric_composition":"Merino wool","description":"Fine merino knit.",'
                '"title_confidence":90,"brand_confidence":85,"category_confidence":95,'
                '"size_confidence":70,"fabric_confidence":80,"reasoning_notes":"Discovered active Flash"}'
            )

    img_bytes = _png_bytes((24, 38, 72), (220, 220, 220))
    try:
        with tempfile.TemporaryDirectory() as td:
            ai_inspector.GEMINI_MODEL_CACHE_PATH = Path(td) / ".gemini_model_cache.json"
            ai_inspector.INSPECTOR_CACHE_PATH = Path(td) / "inspector_cache.sqlite"
            reset_gemini_model_cache(clear_disk=True)

            real_genai.Client = _SpyClient  # type: ignore[misc]
            res_spy = inspect_garment_image(
                img_bytes, "reiss_merino.png", api_key="spy-key", auto_enrich=False, use_cache=False
            )
            assert res_spy.source == "gemini"
            assert res_spy.model_used == "gemini-3.5-flash-lite"
            assert len(captured_clients) == 1
            opts = captured_clients[0]["http_options"]
            assert opts is not None and opts.timeout == 12_000

            real_genai.Client = orig_client_cls  # type: ignore[misc]
            healing_client = _SelfHealingSpyClient()
            res_heal = inspect_garment_image(
                img_bytes,
                "reiss_merino.png",
                api_key="spy-key",
                client=healing_client,
                auto_enrich=False,
                use_cache=False,
            )
            assert res_heal.source == "gemini"
            assert res_heal.model_used == "gemini-3.9-flash"
            assert healing_client.calls == ["gemini-3.5-flash-lite", "gemini-3.9-flash"]
            assert healing_client.list_calls == 1
    finally:
        reset_gemini_model_cache(clear_disk=False)
        ai_inspector.GEMINI_MODEL_CACHE_PATH = orig_cache_path
        ai_inspector.INSPECTOR_CACHE_PATH = orig_inspector_cache
        if prev_model_env is not None:
            os.environ["GEMINI_MODEL"] = prev_model_env
        else:
            os.environ.pop("GEMINI_MODEL", None)
        real_genai.Client = orig_client_cls  # type: ignore[misc]

    # Warm vision engine once, then confirm missing/empty GEMINI_API_KEY skips network in < 1s
    vis = get_vision_engine()
    vis._ensure_loaded()
    ai_inspector._category_vectors(vis)
    prev_key = os.environ.pop("GEMINI_API_KEY", None)
    try:
        t0 = time.monotonic()
        res_nokey = inspect_garment_image(
            img_bytes,
            "Screenshot 2026-11-18 at 23.45.12.png",
            api_key="",
            vision_engine=vis,
            use_cache=False,
        )
        elapsed = time.monotonic() - t0
        assert elapsed < 1.0, f"No-key fallback took {elapsed:.2f}s"
        assert res_nokey.source == "local_fallback"
        assert NO_API_KEY_MESSAGE in res_nokey.reasoning_notes
        assert res_nokey.title == "Uploaded Garment"
        assert "Screenshot" not in res_nokey.title
        assert res_nokey.estimated_size == ""

        for s_fn in (
            "Screenshot 2026-11-18 at 23.45.12.png",
            "Screen Shot 2026-04-01 at 09.12.00 AM.png",
            "Screenshot_20261118_120000.jpg",
        ):
            assert is_screenshot_filename(s_fn)
            r_s = inspect_garment_image(img_bytes, s_fn, api_key="", use_vision_hints=False, use_cache=False)
            assert r_s.title == "Uploaded Garment", (s_fn, r_s.title)

        res_url_nokey = inspect_garment_url(
            "https://www.crewclothing.co.uk/mens-navy-merino-half-zip",
            api_key="",
            fetch_page=False,
        )
        assert NO_API_KEY_MESSAGE in res_url_nokey.reasoning_notes
    finally:
        if prev_key is not None:
            os.environ["GEMINI_API_KEY"] = prev_key

    # Hard endpoint timeout (asyncio.wait_for) returns fast local fallback instead of hanging
    orig_timeout = main_mod.INSPECT_ENDPOINT_TIMEOUT_SECONDS
    orig_img_fn = main_mod.inspect_garment_image
    orig_url_fn = main_mod.inspect_garment_url

    def _slow_img(*args, **kwargs):
        time.sleep(0.35)
        kwargs.setdefault("api_key", "")
        kwargs.setdefault("use_cache", False)
        return orig_img_fn(*args, **kwargs)

    def _slow_url(*args, **kwargs):
        time.sleep(0.35)
        kwargs.setdefault("api_key", "")
        kwargs.setdefault("fetch_page", False)
        return orig_url_fn(*args, **kwargs)

    try:
        main_mod.INSPECT_ENDPOINT_TIMEOUT_SECONDS = 0.15
        main_mod.inspect_garment_image = _slow_img
        main_mod.inspect_garment_url = _slow_url
        with tempfile.TemporaryDirectory() as td:
            paths = _copy_workspace_to_temp(Path(td))
            with _ScopedAppWorkspace(paths):
                with TestClient(app) as client:
                    t_img = time.monotonic()
                    r_img_to = client.post(
                        "/api/inspect/image",
                        files={"file": ("Screenshot 2026-11-19 at 01.00.00.png", img_bytes, "image/png")},
                    )
                    dt_img = time.monotonic() - t_img
                    assert r_img_to.status_code == 200
                    assert dt_img < 0.9, f"/api/inspect/image timeout took {dt_img:.2f}s"
                    j_img = r_img_to.json()
                    assert j_img["source"] == "local_fallback"
                    assert j_img["title"] == "Uploaded Garment"
                    assert "timed out" in j_img["reasoning_notes"].lower()

                    t_url = time.monotonic()
                    r_url_to = client.post(
                        "/api/inspect/url",
                        data={"url": "https://www.crewclothing.co.uk/mens-merino-half-zip"},
                    )
                    dt_url = time.monotonic() - t_url
                    assert r_url_to.status_code == 200
                    assert dt_url < 0.9, f"/api/inspect/url timeout took {dt_url:.2f}s"
                    j_url = r_url_to.json()
                    assert j_url["source"] == "local_fallback"
                    assert "timed out" in j_url["reasoning_notes"].lower()
    finally:
        main_mod.INSPECT_ENDPOINT_TIMEOUT_SECONDS = orig_timeout
        main_mod.inspect_garment_image = orig_img_fn
        main_mod.inspect_garment_url = orig_url_fn

    return "Gemini models/HttpOptions(12s/25s), no-key fast fallback, endpoint timeout & screenshot cleanup OK"


# ------------------------------------------------------------------ Check 4
@check("UI lockout fieldset/overlay, simplified forms & full Wardrobe editing (/api/wardrobe/{id}/edit)")
def _():
    img_navy = _png_bytes((24, 38, 72), (225, 225, 225))
    img_olive = _png_bytes((72, 92, 58), (235, 220, 140))

    with tempfile.TemporaryDirectory() as td:
        paths = _copy_workspace_to_temp(Path(td))
        with _ScopedAppWorkspace(paths):
            with TestClient(app) as client:
                w_resp = client.get("/wardrobe")
                assert w_resp.status_code == 200
                assert 'data-ai-fieldset' in w_resp.text
                assert 'data-ai-loading-overlay' in w_resp.text
                assert "Inspecting garment with AI… please wait" in w_resp.text
                assert 'name="fit_rating"' in w_resp.text
                assert "5 — Ideal Fit (Spot on everywhere)" in w_resp.text
                assert "Notes (Fit, Fabric, Styling &amp; Tastes)" in w_resp.text
                assert "data-ai-fabric-pill-wrap" in w_resp.text

                wl_resp = client.get("/wishlist")
                assert wl_resp.status_code == 200
                assert wl_resp.text.count("<fieldset data-ai-fieldset") == 2
                assert wl_resp.text.count("Inspecting garment with AI… please wait") >= 2

                # 1) Add owned item via screenshot filename with blank name -> defaults to Uploaded Garment
                add_scr = client.post(
                    "/api/wardrobe/upload",
                    data={
                        "name": "",
                        "brand": "COS",
                        "category": "shirts",
                        "size_label": "M",
                        "fit_rating": "5",
                        "rating": "5",
                        "notes": "Only wear open as an overshirt/shacket, very soft fabric, great room in sleeves",
                        "fabric_summary": "Brushed cotton twill",
                    },
                    files={"file": ("Screenshot 2026-11-18 at 23.45.12.png", img_navy, "image/png")},
                )
                assert add_scr.status_code == 200, add_scr.text
                assert "Uploaded Garment" in add_scr.text
                assert "Screenshot 2026" not in add_scr.text
                assert "Fit: 5/5 Ideal Fit" in add_scr.text

                with Session(app.state.engine) as s:
                    owned_wi = s.execute(
                        select(WardrobeItem).where(WardrobeItem.name == "Uploaded Garment")
                    ).scalar_one()
                    owned_id = owned_wi.id
                    old_img_path = owned_wi.image_path
                    old_emb = bytes_to_embedding(owned_wi.embedding)
                    lw_before = s.execute(
                        select(LearnedWeights).where(LearnedWeights.name == "default")
                    ).scalar_one()
                    centroid_before = bytes_to_embedding(lw_before.taste_embedding)
                    assert owned_wi.fit_rating == 5
                    assert owned_wi.fit_feedback == "ideal"
                    assert old_img_path is not None and old_emb is not None

                # Verify Edit button + pre-filled inline edit form are rendered
                assert f'hx-post="/api/wardrobe/{owned_id}/edit"' in add_scr.text

                # 2) Edit owned item: rename, change category, size, fit_rating=3, rating=4, notes, replace photo
                edit_resp = client.post(
                    f"/api/wardrobe/{owned_id}/edit",
                    data={
                        "name": "COS Brushed Twill Overshirt",
                        "brand": "COS",
                        "category": "outerwear",
                        "size_label": "L",
                        "fit_rating": "3",
                        "rating": "4",
                        "notes": "Only wear open as an overshirt/shacket, great room in sleeves",
                        "fabric_summary": "Brushed cotton twill",
                    },
                    files={"file": ("cos_overshirt_olive.png", img_olive, "image/png")},
                )
                assert edit_resp.status_code == 200, edit_resp.text
                assert "COS Brushed Twill Overshirt" in edit_resp.text
                assert "Fit: 3/5 Wearable / Layering" in edit_resp.text

                with Session(app.state.engine) as s:
                    edited = s.get(WardrobeItem, owned_id)
                    assert edited is not None
                    assert edited.name == "COS Brushed Twill Overshirt"
                    assert edited.category == "outerwear"
                    assert edited.size_label == "L"
                    assert edited.fit_rating == 3
                    assert edited.fit_feedback == "layering_relaxed"
                    assert edited.rating == 4
                    assert edited.image_path != old_img_path
                    assert edited.measurements is not None
                    assert edited.measurements["chest"]["max"] == 49.5  # L(46..49) + outerwear(+3) + layering(+0.5)
                    new_emb = bytes_to_embedding(edited.embedding)
                    assert new_emb is not None and cosine_similarity(old_emb, new_emb) < 0.9999
                    lw_after = s.execute(
                        select(LearnedWeights).where(LearnedWeights.name == "default")
                    ).scalar_one()
                    centroid_after = bytes_to_embedding(lw_after.taste_embedding)
                    assert centroid_after is not None
                    assert cosine_similarity(centroid_before, centroid_after) < 0.9999

                assert not (ROOT / old_img_path).exists() if old_img_path.startswith("data/") else True
                old_temp_file = paths["anchor_dir"] / Path(old_img_path).name
                assert not old_temp_file.exists(), "Old replaced anchor image should be unlinked"

                # Verify unified note affinities & styling cues reflect immediately in /deals scoring
                with Session(app.state.engine) as s:
                    overshirt_prod = Product(
                        url="https://example.com/cos-relaxed-twill-overshirt",
                        source_name="COS",
                        brand="COS",
                        title="Relaxed Cotton Twill Overshirt",
                        category="shirts",
                        fabric="Brushed cotton twill",
                        current_price=59.0,
                        rrp=85.0,
                        sizes_available=["M", "L"],
                        in_stock=True,
                    )
                    s.add(overshirt_prod)
                    s.commit()

                deals_after_edit = client.get("/deals?q=Overshirt")
                assert deals_after_edit.status_code == 200
                assert "Matches Styling Note (Overshirt / Shacket)" in deals_after_edit.text
                assert "Matches Sleeve/Arm Comfort Note" in deals_after_edit.text
                assert "Styling Notes Adj." in deals_after_edit.text

                # 3) Edit a synced benchmark item -> updates SQLite + profile.yaml + OOB fit tolerances
                with Session(app.state.engine) as s:
                    bm = s.execute(
                        select(WardrobeItem).where(
                            WardrobeItem.is_benchmark.is_(True),
                            WardrobeItem.name == "Crew Clothing Striped Half-Zip",
                        )
                    ).scalar_one()
                    bm_id = bm.id

                bm_edit = client.post(
                    f"/api/wardrobe/{bm_id}/edit",
                    data={
                        "name": "Crew Clothing Merino Half-Zip",
                        "brand": "Crew Clothing",
                        "category": "knitwear_top",
                        "size_label": "L",
                        "fit_rating": "4",
                        "rating": "5",
                        "notes": "Very soft merino, great room in shoulders",
                        "fabric_summary": "100% Merino Wool",
                    },
                )
                assert bm_edit.status_code == 200, bm_edit.text
                assert "Crew Clothing Merino Half-Zip" in bm_edit.text
                assert 'id="fit-tolerances-panel"' in bm_edit.text
                assert 'hx-swap-oob="outerHTML"' in bm_edit.text

                updated_prof = load_all_configs(paths["config_dir"]).profile
                bm_names = [g.name for g in updated_prof.benchmark_garments]
                assert "Crew Clothing Merino Half-Zip" in bm_names
                assert "Crew Clothing Striped Half-Zip" not in bm_names
                edited_bm_cfg = next(
                    g for g in updated_prof.benchmark_garments if g.name == "Crew Clothing Merino Half-Zip"
                )
                assert edited_bm_cfg.size_label == "L"
                assert edited_bm_cfg.fit_feedback == "good"

                with Session(app.state.engine) as s:
                    bm_reloaded = s.get(WardrobeItem, bm_id)
                    assert bm_reloaded is not None
                    assert bm_reloaded.name == "Crew Clothing Merino Half-Zip"
                    assert bm_reloaded.brand == "Crew Clothing"
                    assert bm_reloaded.fit_rating == 4
                    assert bm_reloaded.fit_feedback == "good"
                    assert bm_reloaded.rating == 5
                    assert bm_reloaded.measurements is not None
                    assert bm_reloaded.measurements["chest"]["min"] == 43.0

    return "UI lockout, simplified form, owned edit + photo replacement & benchmark profile.yaml edit OK"


# ------------------------------------------------------------------ Check 5
@check("In-memory <=1024px JPEG compression & 503/429/ReadTimeout Flash-Lite retry resilience")
def _():
    from google.genai.errors import ClientError, ServerError

    # (a) Large 2400x3000 RGBA PNG is resized proportionally to <=1024px RGB JPEG before Gemini,
    # while original full-resolution photos are preserved on disk for Wardrobe and Wishlist uploads.
    rng = np.random.default_rng(42)
    arr = rng.integers(24, 220, size=(3000, 2400, 4), dtype=np.uint8)
    arr[..., 3] = 255
    large_img = Image.fromarray(arr, mode="RGBA")
    draw = ImageDraw.Draw(large_img)
    draw.ellipse((420, 520, 1980, 2480), outline=(235, 225, 205, 255), width=24)
    large_buf = BytesIO()
    large_img.save(large_buf, format="PNG", compress_level=1)
    large_png_bytes = large_buf.getvalue()
    large_img.close()

    compressed_bytes = _prepare_image_for_gemini(large_png_bytes)
    assert len(compressed_bytes) < len(large_png_bytes)
    with Image.open(BytesIO(compressed_bytes)) as compressed_im:
        assert compressed_im.format == "JPEG"
        assert compressed_im.mode == "RGB"
        assert compressed_im.size == (819, 1024), compressed_im.size
        assert max(compressed_im.size) <= 1024

    # Smaller image is converted to RGB JPEG without upscaling
    small_png_bytes = _png_bytes((72, 92, 58), (225, 220, 210))
    small_compressed = _prepare_image_for_gemini(small_png_bytes)
    with Image.open(BytesIO(small_compressed)) as small_im:
        assert small_im.format == "JPEG"
        assert small_im.mode == "RGB"
        assert small_im.size == (256, 256)

    valid_json = (
        '{"title":"Navy Merino Half-Zip","brand":"Reiss","sub_range":null,'
        '"category":"knitwear_top","estimated_size":"M",'
        '"fabric_composition":"Merino wool","description":"Fine merino knit.",'
        '"title_confidence":90,"brand_confidence":85,"category_confidence":95,'
        '"size_confidence":70,"fabric_confidence":80,"reasoning_notes":"OK"}'
    )

    class _PayloadSpyClient:
        def __init__(self, *, fail_map=None, available_models=None):
            self.fail_map = dict(fail_map or {})
            self.available_models = list(available_models or [])
            self.calls: list[str] = []
            self.captured_contents: list[list] = []
            self.list_calls = 0
            self.models = SimpleNamespace(
                generate_content=self._generate_content,
                list=self._list_models,
            )

        def _list_models(self):
            self.list_calls += 1
            return list(self.available_models)

        def _generate_content(self, *, model, contents, config):
            del config
            self.calls.append(model)
            self.captured_contents.append(contents)
            if model in self.fail_map:
                raise self.fail_map[model]
            return SimpleNamespace(text=valid_json)

    orig_cache_path = ai_inspector.GEMINI_MODEL_CACHE_PATH
    orig_inspector_cache = ai_inspector.INSPECTOR_CACHE_PATH
    prev_model_env = os.environ.pop("GEMINI_MODEL", None)
    try:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            cache_path = td_path / ".gemini_model_cache.json"
            ai_inspector.GEMINI_MODEL_CACHE_PATH = cache_path
            ai_inspector.INSPECTOR_CACHE_PATH = td_path / "inspector_cache.sqlite"
            reset_gemini_model_cache(clear_disk=True)

            # Inspect 2400x3000 RGBA PNG -> Gemini receives compressed <=1024px JPEG Part
            spy_payload_client = _PayloadSpyClient()
            res_comp = inspect_garment_image(
                large_png_bytes,
                "Screenshot 2026-11-19 at 01.00.00.png",
                api_key="spy-key",
                client=spy_payload_client,
                auto_enrich=False,
                use_cache=False,
            )
            assert res_comp.source == "gemini"
            assert res_comp.model_used == "gemini-3.5-flash-lite"
            part = spy_payload_client.captured_contents[0][0]
            assert part.inline_data is not None
            assert part.inline_data.mime_type == "image/jpeg"
            with Image.open(BytesIO(part.inline_data.data)) as sent_im:
                assert sent_im.format == "JPEG"
                assert sent_im.mode == "RGB"
                assert sent_im.size == (819, 1024)
                assert max(sent_im.size) <= 1024

            # Full-res disk preservation for Wardrobe & Wishlist photo saves
            ws_paths = _copy_workspace_to_temp(td_path / "ws")
            with _ScopedAppWorkspace(ws_paths):
                with TestClient(app) as client:
                    w_up = client.post(
                        "/api/wardrobe/upload",
                        data={
                            "name": "Full Res Anchor Knit",
                            "brand": "Reiss",
                            "category": "knitwear_top",
                            "size_label": "M",
                            "fit_rating": "5",
                            "rating": "5",
                        },
                        files={"file": ("Screenshot 2026-11-19 at 01.05.00.png", large_png_bytes, "image/png")},
                    )
                    assert w_up.status_code == 200, w_up.text
                    with Session(app.state.engine) as s:
                        saved_wi = s.execute(
                            select(WardrobeItem).where(WardrobeItem.name == "Full Res Anchor Knit")
                        ).scalar_one()
                        saved_anchor_file = ws_paths["anchor_dir"] / Path(saved_wi.image_path).name
                    with Image.open(saved_anchor_file) as disk_anchor:
                        assert disk_anchor.size == (2400, 3000)

                    wl_up = client.post(
                        "/api/wishlist/add-photo",
                        data={
                            "title": "Full Res Wishlist Knit",
                            "brand": "Reiss",
                            "category": "knitwear_top",
                            "price": "65",
                        },
                        files={"file": ("Screenshot 2026-11-19 at 01.06.00.png", large_png_bytes, "image/png")},
                    )
                    assert wl_up.status_code == 200, wl_up.text
                    with Session(app.state.engine) as s:
                        saved_prod = s.execute(
                            select(Product).where(Product.title == "Full Res Wishlist Knit")
                        ).scalar_one()
                        saved_wish_file = ws_paths["wishlist_dir"] / Path(saved_prod.image_url).name
                    with Image.open(saved_wish_file) as disk_wish:
                        assert disk_wish.size == (2400, 3000)

            # (b1) 503 UNAVAILABLE on gemini-3.5-flash-lite -> fails over once to gemini-3.8-flash and succeeds
            reset_gemini_model_cache(clear_disk=True)
            err_503 = ServerError(
                503,
                {"error": {"code": 503, "status": "UNAVAILABLE", "message": "Model overloaded"}},
            )
            client_503 = _PayloadSpyClient(fail_map={"gemini-3.5-flash-lite": err_503})
            res_503 = inspect_garment_image(
                small_png_bytes,
                "reiss_merino.png",
                api_key="spy-key",
                client=client_503,
                auto_enrich=False,
                use_cache=False,
            )
            assert res_503.source == "gemini"
            assert res_503.model_used == "gemini-3.8-flash"
            assert client_503.calls == ["gemini-3.5-flash-lite", "gemini-3.8-flash"]
            assert client_503.list_calls == 0
            assert not cache_path.exists(), "Transient 503 fallback must not pollute primary cache"

            # (b2) httpx.ReadTimeout on gemini-3.5-flash-lite -> fails over once to gemini-3.8-flash and succeeds
            reset_gemini_model_cache(clear_disk=True)
            client_timeout = _PayloadSpyClient(
                fail_map={"gemini-3.5-flash-lite": httpx.ReadTimeout("read timed out")}
            )
            res_to = inspect_garment_image(
                small_png_bytes,
                "reiss_merino.png",
                api_key="spy-key",
                client=client_timeout,
                auto_enrich=False,
                use_cache=False,
            )
            assert res_to.source == "gemini"
            assert res_to.model_used == "gemini-3.8-flash"
            assert client_timeout.calls == ["gemini-3.5-flash-lite", "gemini-3.8-flash"]
            assert client_timeout.list_calls == 0
            assert not cache_path.exists()

            # (b3) 429 RESOURCE_EXHAUSTED on gemini-3.5-flash-lite -> fails over once to gemini-3.8-flash and succeeds
            reset_gemini_model_cache(clear_disk=True)
            err_429 = ClientError(
                429,
                {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED", "message": "Quota exceeded"}},
            )
            client_429 = _PayloadSpyClient(fail_map={"gemini-3.5-flash-lite": err_429})
            res_429 = inspect_garment_image(
                small_png_bytes,
                "reiss_merino.png",
                api_key="spy-key",
                client=client_429,
                auto_enrich=False,
                use_cache=False,
            )
            assert res_429.source == "gemini"
            assert res_429.model_used == "gemini-3.8-flash"
            assert client_429.calls == ["gemini-3.5-flash-lite", "gemini-3.8-flash"]
            assert client_429.list_calls == 0

            # (b4) 503 on gemini-3.5-flash-lite + 404 on gemini-3.8-flash -> discover_best_flash_model(prefer_lite=False, write_cache=False)
            reset_gemini_model_cache(clear_disk=True)
            err_404 = ClientError(
                404,
                {"error": {"code": 404, "status": "NOT_FOUND", "message": "Fallback model not found"}},
            )
            lite_catalog = [
                SimpleNamespace(name="models/gemini-3.9-flash", supported_actions=["generateContent"]),
                SimpleNamespace(name="models/gemini-3.6-flash-lite", supported_actions=["generateContent"]),
                SimpleNamespace(name="models/gemini-3.4-flash-lite", supported_actions=["generateContent"]),
            ]
            assert discover_best_flash_model(_PayloadSpyClient(available_models=lite_catalog), force_refresh=True, prefer_lite=True) == "gemini-3.6-flash-lite"
            assert not cache_path.exists(), "prefer_lite=True must not write primary model cache"
            reset_gemini_model_cache(clear_disk=True)

            client_lite_404 = _PayloadSpyClient(
                fail_map={
                    "gemini-3.5-flash-lite": err_503,
                    "gemini-3.8-flash": err_404,
                },
                available_models=lite_catalog,
            )
            res_disc_lite = inspect_garment_image(
                small_png_bytes,
                "reiss_merino.png",
                api_key="spy-key",
                client=client_lite_404,
                auto_enrich=False,
                use_cache=False,
            )
            assert res_disc_lite.source == "gemini"
            assert res_disc_lite.model_used == "gemini-3.9-flash"
            assert client_lite_404.calls == [
                "gemini-3.5-flash-lite",
                "gemini-3.8-flash",
                "gemini-3.9-flash",
            ]
            assert client_lite_404.list_calls == 1
            assert not cache_path.exists()

            # (b5) Both primary and failover failing with 503 -> clean local fallback with chained errors
            reset_gemini_model_cache(clear_disk=True)
            client_both_503 = _PayloadSpyClient(
                fail_map={
                    "gemini-3.5-flash-lite": err_503,
                    "gemini-3.8-flash": err_503,
                }
            )
            res_both_fail = inspect_garment_image(
                small_png_bytes,
                "reiss_merino.png",
                api_key="spy-key",
                use_vision_hints=False,
                client=client_both_503,
                use_cache=False,
            )
            assert res_both_fail.source == "local_fallback"
            assert client_both_503.calls == ["gemini-3.5-flash-lite", "gemini-3.8-flash"]
            assert client_both_503.list_calls == 0
            assert "gemini-3.5-flash-lite" in res_both_fail.reasoning_notes
            assert "gemini-3.8-flash" in res_both_fail.reasoning_notes
    finally:
        reset_gemini_model_cache(clear_disk=True)
        ai_inspector.GEMINI_MODEL_CACHE_PATH = orig_cache_path
        ai_inspector.INSPECTOR_CACHE_PATH = orig_inspector_cache
        if prev_model_env is not None:
            os.environ["GEMINI_MODEL"] = prev_model_env
        else:
            os.environ.pop("GEMINI_MODEL", None)

    return "<=1024px JPEG compression, full-res storage & 503/429/ReadTimeout Flash-Lite retry OK"


# ------------------------------------------------------------------ Check 6
@check("Unified Wardrobe items (no Benchmark/Owned split) & joint Wardrobe + Wishlist taste centroid")
def _():
    assert WISHLIST_TASTE_WEIGHT == 0.85

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        db_path = td_path / "joint_taste.db"
        cache_path = td_path / "cache.sqlite"
        anchor_dir = td_path / "anchor_images"
        anchor_dir.mkdir(parents=True, exist_ok=True)
        config_dir = td_path / "config"
        shutil.copytree(CONFIG_DIR, config_dir)

        eng = init_db(db_path)
        vis = get_vision_engine()
        vis._ensure_loaded()

        p_navy = anchor_dir / "anchor_01_crew_clothing_striped_half_zip.png"
        p_olive = anchor_dir / "user_olive_chino.png"
        p_red = anchor_dir / "user_red_excluded.png"
        p_navy.write_bytes(_png_bytes((24, 38, 72), (240, 240, 240)))
        p_olive.write_bytes(_png_bytes((72, 92, 58), (220, 210, 140)))
        p_red.write_bytes(_png_bytes((175, 42, 46), (255, 225, 180)))

        wish_img_path = td_path / "wish_camel_coat.png"
        wish_img_path.write_bytes(_png_bytes((196, 178, 148), (60, 45, 30)))

        with Session(eng) as s:
            v_navy = l2_normalize(vis.encode_pil_image(Image.open(p_navy).convert("RGB")))
            v_olive = l2_normalize(vis.encode_pil_image(Image.open(p_olive).convert("RGB")))
            v_red = l2_normalize(vis.encode_pil_image(Image.open(p_red).convert("RGB")))
            v_wish = l2_normalize(vis.encode_pil_image(Image.open(wish_img_path).convert("RGB")))

            s.add(
                WardrobeItem(
                    name="Crew Clothing Striped Half-Zip",
                    brand="Crew Clothing",
                    category="knitwear_top",
                    size_label="M",
                    is_benchmark=True,
                    rating=5,
                    image_path=str(p_navy),
                    embedding=v_navy.tobytes(),
                )
            )
            s.add(
                WardrobeItem(
                    name="Olive Pleated Chinos",
                    brand="COS",
                    category="smart_trousers",
                    size_label="32x30",
                    is_benchmark=False,
                    rating=3,
                    image_path=str(p_olive),
                    embedding=v_olive.tobytes(),
                )
            )
            s.add(
                WardrobeItem(
                    name="Bright Red Excluded Jacket",
                    brand="Zara",
                    category="outerwear",
                    size_label="M",
                    is_benchmark=False,
                    rating=1,
                    image_path=str(p_red),
                    embedding=v_red.tobytes(),
                )
            )
            wish_prod = Product(
                url="https://example.com/camel-overcoat",
                source_name="Reiss",
                brand="Reiss",
                title="Camel Wool Overcoat",
                category="outerwear",
                current_price=195.0,
                rrp=325.0,
                embedding=v_wish.tobytes(),
                in_stock=True,
            )
            s.add(wish_prod)
            s.flush()
            wish_id = wish_prod.id
            # Add duplicate SAVE rows to verify product-level deduplication
            s.add(UserFeedback(product_id=wish_id, action=FeedbackAction.SAVE))
            s.add(UserFeedback(product_id=wish_id, action=FeedbackAction.SAVE, reason="target_price:160.00"))
            s.commit()

            joint_centroid = get_positive_taste_centroid(
                s,
                recompute=True,
                anchor_dir=anchor_dir,
                cache_path=cache_path,
                profile=load_all_configs(config_dir).profile,
                engine=vis,
            )
            anchor_joint = _compute_anchor_centroid(
                s,
                anchor_dir=anchor_dir,
                cache_path=cache_path,
                profile=load_all_configs(config_dir).profile,
                vision_engine=vis,
            )
            expected_joint = l2_normalize(1.5 * v_navy + 0.5 * v_olive + 0.85 * v_wish)
            expected_wardrobe_only = l2_normalize(1.5 * v_navy + 0.5 * v_olive)
            assert cosine_similarity(joint_centroid, expected_joint) > 0.9999
            assert anchor_joint is not None and cosine_similarity(anchor_joint, expected_joint) > 0.9999
            assert cosine_similarity(joint_centroid, expected_wardrobe_only) < 0.9999

        eng.dispose()

        # Verify Wardrobe UI uniformity & Wishlist removal recomputing taste centroid
        with _ScopedAppWorkspace(
            {
                "db_path": db_path,
                "cache_path": cache_path,
                "anchor_dir": anchor_dir,
                "wishlist_dir": td_path / "wishlist_images",
                "config_dir": config_dir,
            }
        ):
            with TestClient(app) as client:
                w_resp = client.get("/wardrobe")
                assert w_resp.status_code == 200
                assert "Benchmark Anchor" not in w_resp.text
                assert "Owned Item<" not in w_resp.text
                assert "owned items" in w_resp.text or "owned item" in w_resp.text
                assert "Excluded from Taste (1★)" in w_resp.text

                rm_resp = client.post(f"/api/wishlist/{wish_id}/remove")
                assert rm_resp.status_code == 200
                with Session(app.state.engine) as s:
                    lw = s.execute(
                        select(LearnedWeights).where(LearnedWeights.name == "default")
                    ).scalar_one()
                    after_rm = bytes_to_embedding(lw.taste_embedding)
                    assert after_rm is not None
                    assert cosine_similarity(after_rm, expected_wardrobe_only) > 0.9999

    return "Unified Wardrobe badges & joint Wardrobe (1-5★) + Wishlist (0.85×) centroid OK"


# ------------------------------------------------------------------ Check 7
@check("Grounded online product lookup, fallback cascade, auto-enrich & POST /api/inspect/enrich")
def _():
    import google.genai as real_genai
    from google.genai.errors import ClientError

    cfg = load_all_configs()
    img_bytes = _png_bytes((24, 38, 72), (225, 225, 225))
    orig_cache_path = ai_inspector.GEMINI_MODEL_CACHE_PATH
    orig_inspector_cache = ai_inspector.INSPECTOR_CACHE_PATH
    prev_model_env = os.environ.pop("GEMINI_MODEL", None)
    prev_key = os.environ.pop("GEMINI_API_KEY", None)

    class _GroundedSpyClient:
        init_count = 0
        instances: list["_GroundedSpyClient"] = []

        def __init__(self, *, api_key=None, http_options=None, **kwargs):
            del api_key, http_options, kwargs
            type(self).init_count += 1
            type(self).instances.append(self)
            self.calls: list[dict] = []
            self.models = SimpleNamespace(generate_content=self._generate_content)

        def _generate_content(self, *, model, contents, config):
            self.calls.append({"model": model, "contents": contents, "config": config})
            tools = getattr(config, "tools", None)
            if tools:
                return SimpleNamespace(
                    text=json.dumps(
                        {
                            "title": "Hollister Heavyweight Fleece Hoodie",
                            "brand": "Hollister",
                            "sub_range": None,
                            "category": "hoodie_sweatshirt",
                            "estimated_size": "M",
                            "fabric_composition": "70% Cotton, 30% Recycled Polyester",
                            "fabric_summary": "70% Cotton / 30% Recycled Polyester heavyweight fleece",
                            "description": "Soft brushed fleece pullover hoodie with double-lined hood.",
                            "matched_url": "https://www.hollisterco.com/shop/uk/p/heavyweight-fleece-hoodie",
                            "title_confidence": 93,
                            "brand_confidence": 96,
                            "category_confidence": 95,
                            "size_confidence": 88,
                            "fabric_confidence": 94,
                            "reasoning_notes": "Verified from Hollister product specification.",
                        }
                    ),
                    candidates=[
                        SimpleNamespace(
                            grounding_metadata=SimpleNamespace(
                                grounding_chunks=[
                                    SimpleNamespace(
                                        web=SimpleNamespace(
                                            uri="https://www.hollisterco.com/shop/uk/p/heavyweight-fleece-hoodie"
                                        )
                                    )
                                ]
                            )
                        )
                    ],
                )
            return SimpleNamespace(
                text=json.dumps(
                    {
                        "title": "Hollister Hoodie",
                        "brand": "Hollister",
                        "sub_range": None,
                        "category": "hoodie_sweatshirt",
                        "estimated_size": "M",
                        "fabric_composition": "Cotton blend fleece",
                        "description": "Dark navy pullover hoodie.",
                        "title_confidence": 82,
                        "brand_confidence": 85,
                        "category_confidence": 90,
                        "size_confidence": 88,
                        "fabric_confidence": 65,
                        "reasoning_notes": "Chest emblem visible.",
                    }
                )
            )

        def close(self):
            return None

    class _ToolsConflictSpyClient:
        def __init__(self):
            self.calls: list[dict] = []
            self.models = SimpleNamespace(generate_content=self._generate_content)

        def _generate_content(self, *, model, contents, config):
            del model, contents
            tools = getattr(config, "tools", None)
            mime = getattr(config, "response_mime_type", None)
            self.calls.append({"tools": tools, "mime": mime})
            if tools and mime == "application/json":
                raise ClientError(
                    400,
                    {
                        "error": {
                            "code": 400,
                            "status": "INVALID_ARGUMENT",
                            "message": "Tool use with a response mime type: 'application/json' is unsupported",
                        }
                    },
                )
            return SimpleNamespace(
                text='Here is the verified product:\n```json\n'
                '{"title":"Merino Half-Zip","brand":"Crew Clothing","sub_range":null,'
                '"category":"knitwear_top","fabric_composition":"100% Extra-Fine Merino Wool",'
                '"fabric_summary":"100% Extra-Fine Merino Wool fine knit",'
                '"description":"Soft fine-gauge merino wool jumper.",'
                '"title_confidence":90,"brand_confidence":95,"category_confidence":94,'
                '"fabric_confidence":92,"reasoning_notes":"Matched official listing."}\n```',
                candidates=[
                    SimpleNamespace(
                        grounding_metadata=SimpleNamespace(
                            grounding_chunks=[
                                SimpleNamespace(
                                    web=SimpleNamespace(
                                        uri="https://www.crewclothing.co.uk/p/merino-half-zip"
                                    )
                                )
                            ]
                        )
                    )
                ],
            )

    class _NoGroundingSpyClient:
        def __init__(self):
            self.calls: list[dict] = []
            self.models = SimpleNamespace(generate_content=self._generate_content)

        def _generate_content(self, *, model, contents, config):
            del model, contents
            tools = getattr(config, "tools", None)
            self.calls.append({"tools": tools})
            if tools:
                raise ClientError(
                    400,
                    {
                        "error": {
                            "code": 400,
                            "status": "INVALID_ARGUMENT",
                            "message": "Google Search grounding is not supported on this model",
                        }
                    },
                )
            return SimpleNamespace(
                text=json.dumps(
                    {
                        "title": "Merino Quarter-Zip",
                        "brand": "Reiss",
                        "sub_range": None,
                        "category": "knitwear_top",
                        "fabric_composition": "100% Merino Wool",
                        "fabric_summary": "100% Merino Wool fine knit",
                        "description": "Breathable fine merino knit.",
                        "matched_url": None,
                        "title_confidence": 85,
                        "brand_confidence": 90,
                        "category_confidence": 90,
                        "fabric_confidence": 78,
                        "reasoning_notes": "Standard structured generation used.",
                    }
                )
            )

    class _LowConfImageClient:
        def __init__(self):
            self.calls: list[dict] = []
            self.models = SimpleNamespace(generate_content=self._generate_content)

        def _generate_content(self, *, model, contents, config):
            del model, contents
            self.calls.append({"tools": getattr(config, "tools", None)})
            return SimpleNamespace(
                text=json.dumps(
                    {
                        "title": "Uploaded Garment",
                        "brand": "",
                        "sub_range": None,
                        "category": "shirts",
                        "estimated_size": "",
                        "fabric_composition": "Cotton",
                        "description": "Plain shirt.",
                        "title_confidence": 40,
                        "brand_confidence": 20,
                        "category_confidence": 75,
                        "size_confidence": 0,
                        "fabric_confidence": 50,
                        "reasoning_notes": "No visible logo.",
                    }
                )
            )

    orig_client_cls = real_genai.Client
    try:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            ai_inspector.GEMINI_MODEL_CACHE_PATH = td_path / ".gemini_model_cache.json"
            ai_inspector.INSPECTOR_CACHE_PATH = td_path / "inspector_cache.sqlite"
            reset_gemini_model_cache(clear_disk=True)

            # 1) Direct enrich_garment_from_details uses tools=[{"google_search": {}}] and returns grounded fields
            direct_client = _GroundedSpyClient()
            res_direct = enrich_garment_from_details(
                "Hollister",
                "Heavyweight Fleece Hoodie",
                category="hoodie_sweatshirt",
                image_bytes=img_bytes,
                api_key="fake-key",
                client=direct_client,
                use_cache=False,
            )
            assert res_direct.source == "gemini"
            assert res_direct.grounded is True
            assert res_direct.brand == "Hollister"
            assert res_direct.fabric_composition == "70% Cotton, 30% Recycled Polyester"
            assert res_direct.fabric_confidence == 94
            assert res_direct.matched_url == "https://www.hollisterco.com/shop/uk/p/heavyweight-fleece-hoodie"
            tools_sent = getattr(direct_client.calls[0]["config"], "tools", None)
            assert tools_sent and hasattr(tools_sent[0], "google_search")

            # Strict privacy check on enrich prompt
            prompt_str = " ".join(
                p for p in direct_client.calls[0]["contents"] if isinstance(p, str)
            ).lower()
            for term in (
                str(int(cfg.profile.user.height_cm)),
                str(int(cfg.profile.user.weight_kg)),
                "height_cm",
                "weight_kg",
                "waist_inches",
                "benchmark_garments",
            ):
                assert term.lower() not in prompt_str

            # 2) Tools+JSON conflict falls back to grounded plain-text + extracts grounding_chunks URL
            conflict_client = _ToolsConflictSpyClient()
            res_conflict = enrich_garment_from_details(
                "Crew Clothing",
                "Merino Half-Zip",
                api_key="fake-key",
                client=conflict_client,
                use_cache=False,
            )
            assert res_conflict.grounded is True
            assert res_conflict.matched_url == "https://www.crewclothing.co.uk/p/merino-half-zip"
            assert "100% Extra-Fine Merino Wool" in res_conflict.fabric_composition
            assert len(conflict_client.calls) == 2

            # 3) Unsupported grounding falls back cleanly to standard structured generation
            noground_client = _NoGroundingSpyClient()
            res_noground = enrich_garment_from_details(
                "Reiss",
                "Merino Quarter-Zip",
                api_key="fake-key",
                client=noground_client,
                use_cache=False,
            )
            assert res_noground.source == "gemini"
            assert res_noground.grounded is False
            assert res_noground.fabric_composition == "100% Merino Wool"
            assert len(noground_client.calls) == 2
            assert noground_client.calls[0]["tools"] is not None
            assert noground_client.calls[1]["tools"] is None

            # 4) inspect_garment_image performs ONE single unified grounded call when brand+title >= 55%
            reset_inspector_cache()
            _GroundedSpyClient.init_count = 0
            _GroundedSpyClient.instances.clear()
            real_genai.Client = _GroundedSpyClient  # type: ignore[misc]
            res_auto = inspect_garment_image(img_bytes, "hollister_hoodie.png", api_key="fake-key")
            assert _GroundedSpyClient.init_count == 1
            assert len(_GroundedSpyClient.instances[-1].calls) == 1
            assert res_auto.source == "gemini"
            assert res_auto.model_used == "gemini-3.5-flash-lite"
            assert res_auto.grounded is True
            assert res_auto.cached is False
            assert res_auto.estimated_size == "M"
            assert res_auto.size_confidence == 88
            assert res_auto.fabric_composition == "70% Cotton, 30% Recycled Polyester"
            assert res_auto.fabric_confidence == 94
            assert res_auto.matched_url == "https://www.hollisterco.com/shop/uk/p/heavyweight-fleece-hoodie"
            assert res_auto.size_guide is not None
            assert "Hollister Size M" in res_auto.size_guide.display_summary
            real_genai.Client = orig_client_cls  # type: ignore[misc]

            # 5) Low-confidence / generic image disables grounding fields cleanly (only 1 call)
            reset_inspector_cache()
            low_client = _LowConfImageClient()
            res_low = inspect_garment_image(
                img_bytes, "photo.png", api_key="fake-key", client=low_client
            )
            assert len(low_client.calls) == 1
            assert res_low.grounded is False
            assert res_low.matched_url is None

            # 6) POST /api/inspect/enrich endpoint (form, JSON, item_id photo attachment, 400 blank)
            reset_inspector_cache()
            paths = _copy_workspace_to_temp(td_path / "ws")
            os.environ["GEMINI_API_KEY"] = "fake-key"
            real_genai.Client = _GroundedSpyClient  # type: ignore[misc]
            with _ScopedAppWorkspace(paths):
                with TestClient(app) as client:
                    r_form = client.post(
                        "/api/inspect/enrich",
                        data={
                            "brand": "Hollister",
                            "title": "Heavyweight Fleece Hoodie",
                            "category": "hoodie_sweatshirt",
                        },
                    )
                    assert r_form.status_code == 200, r_form.text
                    j_form = r_form.json()
                    assert j_form["grounded"] is True
                    assert j_form["brand"] == "Hollister"
                    assert "70% Cotton" in j_form["fabric_composition"]
                    assert j_form["matched_url"] == "https://www.hollisterco.com/shop/uk/p/heavyweight-fleece-hoodie"

                    # Attach existing wardrobe item photo via item_id
                    with Session(app.state.engine) as s:
                        wi_with_photo = s.execute(
                            select(WardrobeItem).where(WardrobeItem.image_path.is_not(None))
                        ).scalars().first()
                        assert wi_with_photo is not None
                        wi_photo_id = wi_with_photo.id

                    r_item = client.post(
                        "/api/inspect/enrich",
                        json={
                            "brand": "Hollister",
                            "title": "Heavyweight Fleece Hoodie",
                            "item_id": wi_photo_id,
                        },
                    )
                    assert r_item.status_code == 200, r_item.text
                    assert r_item.json()["grounded"] is True

                    r_blank = client.post(
                        "/api/inspect/enrich",
                        data={"brand": "  ", "title": ""},
                    )
                    assert r_blank.status_code == 400
    finally:
        reset_gemini_model_cache(clear_disk=True)
        ai_inspector.GEMINI_MODEL_CACHE_PATH = orig_cache_path
        ai_inspector.INSPECTOR_CACHE_PATH = orig_inspector_cache
        real_genai.Client = orig_client_cls  # type: ignore[misc]
        if prev_model_env is not None:
            os.environ["GEMINI_MODEL"] = prev_model_env
        else:
            os.environ.pop("GEMINI_MODEL", None)
        if prev_key is not None:
            os.environ["GEMINI_API_KEY"] = prev_key
        else:
            os.environ.pop("GEMINI_API_KEY", None)

    return "Google Search grounding, fallback cascade, auto-enrich & /api/inspect/enrich OK"


# ------------------------------------------------------------------ Check 8
@check("Copy-to-Notes, Re-enrich buttons, single Clear All & blank Category/Fit/Unknown-Brand validation")
def _():
    with tempfile.TemporaryDirectory() as td:
        paths = _copy_workspace_to_temp(Path(td))
        with _ScopedAppWorkspace(paths):
            with TestClient(app) as client:
                w_resp = client.get("/wardrobe")
                assert w_resp.status_code == 200
                html = w_resp.text

                # One-tap Copy to Notes, Re-enrich buttons in Add & Edit, single Clear All
                assert "data-copy-fabric-btn" in html
                assert "+ Copy to Notes" in html
                assert "data-enrich-btn" in html
                assert "data-edit-enrich-btn" in html
                assert "Re-enrich from Brand/Title" in html
                assert "data-clear-all-btn" in html
                assert "Clear All" in html
                body_markup = html.split("<script>", 1)[0]
                assert "data-dropzone-clear" not in body_markup
                assert '<option value="" selected>Select category…</option>' in html
                assert '<option value="" selected>Select fit rating…</option>' in html
                assert "data-form-validation-box" in html
                assert 'name="confirm_unknown_brand"' in html

                # 1) Blank category -> 422 inline validation error
                r_no_cat = client.post(
                    "/api/wardrobe/upload",
                    data={
                        "name": "Mystery Knit",
                        "brand": "COS",
                        "category": "",
                        "fit_rating": "5",
                        "rating": "4",
                    },
                )
                assert r_no_cat.status_code == 422
                assert "Please select a category before saving." in r_no_cat.text

                # 2) Blank fit_rating -> 422 inline validation error
                r_no_fit = client.post(
                    "/api/wardrobe/upload",
                    data={
                        "name": "Mystery Knit",
                        "brand": "COS",
                        "category": "knitwear_top",
                        "fit_rating": "",
                        "rating": "4",
                    },
                )
                assert r_no_fit.status_code == 422
                assert "Please select a fit rating before saving." in r_no_fit.text

                # 3) Blank brand without confirmation -> 422 prompt asking for Unknown Brand confirmation
                r_no_brand = client.post(
                    "/api/wardrobe/upload",
                    data={
                        "name": "Unbranded Navy Overshirt",
                        "brand": "",
                        "category": "shirts",
                        "fit_rating": "4",
                        "rating": "4",
                    },
                )
                assert r_no_brand.status_code == 422
                assert "Save as Unknown Brand" in r_no_brand.text
                with Session(app.state.engine) as s:
                    assert (
                        s.execute(
                            select(WardrobeItem).where(WardrobeItem.name == "Unbranded Navy Overshirt")
                        ).scalar_one_or_none()
                        is None
                    )

                # 4) Confirmed Unknown Brand -> 200 saved as "Unknown Brand"
                r_unknown_ok = client.post(
                    "/api/wardrobe/upload",
                    data={
                        "name": "Unbranded Navy Overshirt",
                        "brand": "",
                        "category": "shirts",
                        "fit_rating": "4",
                        "rating": "4",
                        "confirm_unknown_brand": "1",
                    },
                )
                assert r_unknown_ok.status_code == 200, r_unknown_ok.text
                assert "Unknown Brand" in r_unknown_ok.text
                with Session(app.state.engine) as s:
                    saved = s.execute(
                        select(WardrobeItem).where(WardrobeItem.name == "Unbranded Navy Overshirt")
                    ).scalar_one()
                    assert saved.brand == "Unknown Brand"
                    assert saved.category == "shirts"
                    assert saved.fit_rating == 4

    return "Copy-to-Notes, Re-enrich UI, single Clear All & Category/Fit/Unknown-Brand validation OK"


# ------------------------------------------------------------------ Check 9
@check("Single-pass grounded inspection, SQLite SHA-256 cache, 429 failover & brand size guide resolution into fit_engine")
def _():
    import google.genai as real_genai
    from google.genai.errors import ClientError

    cfg = load_all_configs()
    orig_client_cls = real_genai.Client
    orig_cache_path = ai_inspector.GEMINI_MODEL_CACHE_PATH
    orig_inspector_cache = ai_inspector.INSPECTOR_CACHE_PATH
    prev_model_env = os.environ.pop("GEMINI_MODEL", None)
    prev_key = os.environ.pop("GEMINI_API_KEY", None)

    class _SinglePassGroundedSpy:
        init_count = 0
        instances: list["_SinglePassGroundedSpy"] = []

        def __init__(self, *, api_key=None, http_options=None, **kwargs):
            del api_key, http_options, kwargs
            type(self).init_count += 1
            type(self).instances.append(self)
            self.calls: list[dict] = []
            self.models = SimpleNamespace(generate_content=self._generate_content)

        def _generate_content(self, *, model, contents, config):
            self.calls.append({"model": model, "contents": contents, "config": config})
            tools = getattr(config, "tools", None)
            if not tools:
                raise AssertionError("Expected google_search grounding tool in single-pass inspect call")
            return SimpleNamespace(
                text=json.dumps(
                    {
                        "title": "Lyle & Scott Harrington Jacket",
                        "brand": "Lyle & Scott",
                        "sub_range": None,
                        "category": "outerwear",
                        "estimated_size": "M",
                        "fabric_composition": "100% Cotton Twill shell, Cotton Tartan lining",
                        "fabric_summary": "100% Cotton Twill shell — durable water-repellent weave",
                        "description": "Classic navy Harrington jacket with funnel collar and golden eagle crest.",
                        "matched_url": "https://www.lyleandscott.com/uk/harrington-jacket-navy",
                        "title_confidence": 92,
                        "brand_confidence": 95,
                        "category_confidence": 94,
                        "size_confidence": 90,
                        "fabric_confidence": 91,
                        "reasoning_notes": "Golden eagle crest and funnel neck matched via Google Search.",
                    }
                ),
                candidates=[
                    SimpleNamespace(
                        grounding_metadata=SimpleNamespace(
                            grounding_chunks=[
                                SimpleNamespace(
                                    web=SimpleNamespace(
                                        uri="https://www.lyleandscott.com/uk/harrington-jacket-navy"
                                    )
                                )
                            ]
                        )
                    )
                ],
            )

        def close(self):
            return None

    class _RateLimitFailoverSpy:
        def __init__(self):
            self.calls: list[str] = []
            self.list_calls = 0
            self.models = SimpleNamespace(
                generate_content=self._generate_content,
                list=self._list_models,
            )

        def _list_models(self):
            self.list_calls += 1
            return []

        def _generate_content(self, *, model, contents, config):
            del contents, config
            self.calls.append(model)
            if model == "gemini-3.5-flash-lite":
                raise ClientError(
                    429,
                    {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED", "message": "Free-tier RPM quota exceeded"}},
                )
            return SimpleNamespace(
                text=json.dumps(
                    {
                        "title": "Crew Clothing Waxed Field Jacket",
                        "brand": "Crew Clothing",
                        "sub_range": None,
                        "category": "outerwear",
                        "estimated_size": "M",
                        "fabric_composition": "100% Waxed Cotton",
                        "fabric_summary": "100% Waxed Cotton canvas",
                        "description": "Navy waxed cotton field jacket.",
                        "matched_url": "https://www.crewclothing.co.uk/p/waxed-jacket",
                        "title_confidence": 90,
                        "brand_confidence": 92,
                        "category_confidence": 93,
                        "size_confidence": 85,
                        "fabric_confidence": 88,
                        "reasoning_notes": "Recovered via gemini-3.8-flash failover.",
                    }
                ),
                candidates=[
                    SimpleNamespace(
                        grounding_metadata=SimpleNamespace(
                            grounding_chunks=[
                                SimpleNamespace(
                                    web=SimpleNamespace(uri="https://www.crewclothing.co.uk/p/waxed-jacket")
                                )
                            ]
                        )
                    )
                ],
            )

    class _UnknownBrandSizeGuideClient:
        def __init__(self):
            self.calls: list[dict] = []
            self.models = SimpleNamespace(generate_content=self._generate_content)

        def _generate_content(self, *, model, contents, config):
            self.calls.append({"model": model, "contents": contents, "config": config})
            return SimpleNamespace(
                text=json.dumps(
                    {
                        "chest_cm_min": 99.0,
                        "chest_cm_max": 104.0,
                        "chest_in_min": 39.0,
                        "chest_in_max": 41.0,
                        "waist_cm_min": None,
                        "waist_cm_max": None,
                        "waist_in_min": None,
                        "waist_in_max": None,
                        "sleeve_cm_min": 65.0,
                        "sleeve_cm_max": 66.5,
                        "sleeve_in_min": 25.6,
                        "sleeve_in_max": 26.2,
                        "inseam_cm_min": None,
                        "inseam_cm_max": None,
                        "inseam_in_min": None,
                        "inseam_in_max": None,
                        "back_length_cm_min": 74.0,
                        "back_length_cm_max": 76.0,
                        "back_length_in_min": 29.1,
                        "back_length_in_max": 29.9,
                        "measurement_basis": "body",
                        "notes": "Barbour official men's jacket size chart (M = 39-41 in chest).",
                    }
                )
            )

    try:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            cache_model_path = td_path / ".gemini_model_cache.json"
            inspector_cache_db = td_path / "inspector_cache.sqlite"
            ai_inspector.GEMINI_MODEL_CACHE_PATH = cache_model_path
            ai_inspector.INSPECTOR_CACHE_PATH = inspector_cache_db
            reset_gemini_model_cache(clear_disk=True)
            reset_inspector_cache()

            lyle_img = _png_bytes((22, 34, 58), (210, 175, 65))
            other_img = _png_bytes((40, 62, 48), (225, 225, 225))

            # (a) Single-pass unified inspection + SQLite SHA-256 cache hit on repeat upload
            single_spy = _SinglePassGroundedSpy()
            res1 = inspect_garment_image(
                lyle_img,
                "IMG_9901.png",
                api_key="fake-key",
                client=single_spy,
            )
            assert len(single_spy.calls) == 1, f"Expected 1 unified API call, got {len(single_spy.calls)}"
            assert single_spy.calls[0]["model"] == "gemini-3.5-flash-lite"
            assert res1.source == "gemini"
            assert res1.model_used == "gemini-3.5-flash-lite"
            assert res1.grounded is True
            assert res1.cached is False
            assert res1.brand == "Lyle & Scott"
            assert res1.estimated_size == "M"
            assert res1.matched_url == "https://www.lyleandscott.com/uk/harrington-jacket-navy"
            assert res1.size_guide is not None
            assert 'Lyle & Scott Size M → Chest 96–101cm / 38–40"' in res1.size_guide.display_summary

            # Repeat upload of exact same image bytes -> 0 new API calls, cached=True
            res2 = inspect_garment_image(
                lyle_img,
                "renamed_harrington.png",
                api_key="fake-key",
                client=single_spy,
            )
            assert len(single_spy.calls) == 1, "Repeat upload must hit SHA-256 SQLite cache with 0 API calls"
            assert res2.cached is True
            assert res2.source == "gemini"
            assert res2.title == res1.title
            assert res2.matched_url == res1.matched_url
            assert res2.size_guide is not None

            # Re-enrich lookup for cached (brand, title) -> 0 new API calls
            res_enr = enrich_garment_from_details(
                "Lyle & Scott",
                "Harrington Jacket",
                category="outerwear",
                size_label="M",
                api_key="fake-key",
                client=single_spy,
            )
            assert len(single_spy.calls) == 1, "(brand, title) enrich lookup must hit SQLite cache with 0 API calls"
            assert res_enr.cached is True
            assert res_enr.size_guide is not None

            assert inspector_cache_db.is_file()
            c_conn = sqlite3.connect(inspector_cache_db)
            try:
                img_cnt = c_conn.execute("SELECT COUNT(*) FROM image_inspection_cache").fetchone()[0]
                enr_cnt = c_conn.execute("SELECT COUNT(*) FROM product_enrichment_cache").fetchone()[0]
            finally:
                c_conn.close()
            assert img_cnt >= 1 and enr_cnt >= 1

            # (b) 429 RESOURCE_EXHAUSTED failover from gemini-3.5-flash-lite -> gemini-3.8-flash
            failover_client = _RateLimitFailoverSpy()
            res_429 = inspect_garment_image(
                other_img,
                "crew_jacket.png",
                api_key="fake-key",
                client=failover_client,
                use_cache=False,
            )
            assert res_429.source == "gemini"
            assert res_429.model_used == "gemini-3.8-flash"
            assert res_429.grounded is True
            assert failover_client.calls == ["gemini-3.5-flash-lite", "gemini-3.8-flash"]
            assert failover_client.list_calls == 0
            assert not cache_model_path.exists()

            # (c) Brand-specific size guide resolution & fit_engine.py integration
            expected_9 = [
                "Lyle & Scott",
                "Crew Clothing",
                "Castore",
                "Gymshark",
                "M&S",
                "Uniqlo",
                "Reiss",
                "Hollister",
                "Adidas",
            ]
            for b_name in expected_9:
                g_b = resolve_brand_size_guide(b_name, "outerwear", "M", allow_gemini=False)
                assert g_b is not None, f"Built-in chart missing for {b_name}"
                assert g_b.source == "builtin", (b_name, g_b.source)
                assert g_b.chest_cm is not None and g_b.chest_in is not None

            g_lyle = resolve_brand_size_guide("Lyle & Scott", "outerwear", "M", allow_gemini=False)
            assert g_lyle is not None
            assert g_lyle.chest_cm == (96.0, 101.0)
            assert g_lyle.chest_in == (38.0, 40.0)
            assert g_lyle.sleeve_in == (25.2, 25.8)
            assert 'Lyle & Scott Size M → Chest 96–101cm / 38–40"' in g_lyle.display_summary

            g_ms = resolve_brand_size_guide("M&S Autograph", "smart_trousers", "32x30", allow_gemini=False)
            assert g_ms is not None
            assert g_ms.source == "builtin"
            assert g_ms.waist_cm == (81.3, 81.3)
            assert g_ms.waist_in == (32.0, 32.0)
            assert g_ms.inseam_in == (30.0, 30.0)
            assert 'M&S Autograph Size 32x30 → Waist 81.3cm / 32"' in g_ms.display_summary

            # Unknown brand lookup -> 1 Gemini call then SQLite cache hit (0 API calls)
            barbour_spy = _UnknownBrandSizeGuideClient()
            g_barbour_1 = resolve_brand_size_guide(
                "Barbour", "outerwear", "M", allow_gemini=True, api_key="fake-key", client=barbour_spy
            )
            assert g_barbour_1 is not None
            assert len(barbour_spy.calls) == 1
            assert g_barbour_1.source in ("gemini", "gemini_grounded")
            assert g_barbour_1.chest_cm == (99.0, 104.0)
            g_barbour_2 = resolve_brand_size_guide(
                "Barbour", "outerwear", "M", allow_gemini=False, api_key=""
            )
            assert g_barbour_2 is not None
            assert g_barbour_2.source == "cache"
            assert g_barbour_2.chest_in == (39.0, 41.0)
            assert len(barbour_spy.calls) == 1

            # Feed Lyle & Scott Size M directly into fit_engine.py (differs from generic outerwear M 43.5-46")
            generic_outerwear_m = deduce_single_garment_measurements(
                "Generic Outerwear", "outerwear", "M", "ideal", cfg.profile
            )
            assert generic_outerwear_m is not None
            assert generic_outerwear_m["chest"]["min"] == 43.5
            assert generic_outerwear_m["chest"]["max"] == 46.0
            assert "sleeve" not in generic_outerwear_m

            lyle_outerwear_m = deduce_single_garment_measurements(
                "Lyle & Scott Harrington",
                "outerwear",
                "M",
                "ideal",
                cfg.profile,
                brand="Lyle & Scott",
                size_guide=g_lyle,
            )
            assert lyle_outerwear_m is not None
            assert lyle_outerwear_m["chest"]["min"] == 43.0
            assert lyle_outerwear_m["chest"]["max"] == 45.0
            assert lyle_outerwear_m["sleeve"]["min"] == 25.2
            assert lyle_outerwear_m["sleeve"]["max"] == 25.8

            lyle_item = WardrobeItem(
                name="Lyle & Scott Harrington",
                brand="Lyle & Scott",
                category="outerwear",
                size_label="M",
                fit_feedback="ideal",
                fit_rating=5,
                size_guide=g_lyle.model_dump(mode="json"),
            )
            fp_lyle = deduce_fit_profile(cfg.profile, wardrobe_items=[lyle_item])
            out_target = fp_lyle.targets["outerwear"]
            assert out_target.extrapolated_from is None
            assert out_target.measurements["chest"].min == 43.0
            assert out_target.measurements["chest"].max == 45.0
            assert out_target.measurements["sleeve"].min == 25.2
            assert out_target.measurements["sleeve"].max == 25.8
            assert any("Lyle & Scott Size M" in bg for bg in out_target.brand_guides)

            # Verify legacy DB ALTER TABLE migration adds wardrobe_items.size_guide cleanly
            legacy_sg_db = td_path / "legacy_sg.db"
            eng_legacy = create_engine(f"sqlite:///{legacy_sg_db}", future=True)
            try:
                with eng_legacy.begin() as conn:
                    conn.exec_driver_sql(
                        """
                        CREATE TABLE wardrobe_items (
                            id INTEGER PRIMARY KEY,
                            name VARCHAR(255) NOT NULL,
                            brand VARCHAR(120),
                            category VARCHAR(50) NOT NULL,
                            size_label VARCHAR(50),
                            fit_feedback VARCHAR(50),
                            colour VARCHAR(50),
                            is_benchmark BOOLEAN NOT NULL DEFAULT 0,
                            use_as_visual_anchor BOOLEAN NOT NULL DEFAULT 1,
                            image_path VARCHAR(500),
                            embedding BLOB,
                            measurements JSON,
                            notes TEXT,
                            rating INTEGER NOT NULL DEFAULT 4,
                            user_notes TEXT,
                            fabric_summary TEXT,
                            fit_notes TEXT,
                            fit_rating INTEGER,
                            created_at DATETIME
                        )
                        """
                    )
            finally:
                eng_legacy.dispose()

            migrated_eng = init_db(legacy_sg_db)
            try:
                migrated_cols = {c["name"] for c in inspect(migrated_eng).get_columns("wardrobe_items")}
                assert "size_guide" in migrated_cols
            finally:
                migrated_eng.dispose()

            # End-to-end API & UI integration via FastAPI TestClient
            ws_paths = _copy_workspace_to_temp(td_path / "ws")
            os.environ["GEMINI_API_KEY"] = "fake-key"
            reset_inspector_cache()
            _SinglePassGroundedSpy.init_count = 0
            _SinglePassGroundedSpy.instances.clear()
            real_genai.Client = _SinglePassGroundedSpy  # type: ignore[misc]
            with _ScopedAppWorkspace(ws_paths):
                with TestClient(app) as client:
                    # 1) GET /api/size-guide
                    sg_resp = client.get(
                        "/api/size-guide",
                        params={"brand": "Lyle & Scott", "category": "outerwear", "size_label": "M"},
                    )
                    assert sg_resp.status_code == 200, sg_resp.text
                    sg_json = sg_resp.json()
                    assert sg_json["resolved"] is True
                    assert 'Lyle & Scott Size M → Chest 96–101cm / 38–40"' in sg_json["display"]

                    # 2) POST /api/inspect/image single pass + repeat SHA-256 cache hit
                    api_img = _png_bytes((15, 25, 45), (200, 170, 60))
                    r_up1 = client.post(
                        "/api/inspect/image",
                        files={"file": ("jacket1.png", api_img, "image/png")},
                    )
                    assert r_up1.status_code == 200, r_up1.text
                    j_up1 = r_up1.json()
                    assert j_up1["cached"] is False
                    assert j_up1["grounded"] is True
                    assert j_up1["model_used"] == "gemini-3.5-flash-lite"
                    assert j_up1["size_guide"] is not None
                    assert _SinglePassGroundedSpy.init_count == 1
                    assert len(_SinglePassGroundedSpy.instances[-1].calls) == 1

                    r_up2 = client.post(
                        "/api/inspect/image",
                        files={"file": ("jacket2.png", api_img, "image/png")},
                    )
                    assert r_up2.status_code == 200, r_up2.text
                    j_up2 = r_up2.json()
                    assert j_up2["cached"] is True
                    assert j_up2["title"] == j_up1["title"]
                    assert _SinglePassGroundedSpy.init_count == 1

                    # 3) POST /api/wardrobe/upload persists size_guide, updates measurements & OOB fit panel
                    real_genai.Client = orig_client_cls  # type: ignore[misc]
                    w_up = client.post(
                        "/api/wardrobe/upload",
                        data={
                            "name": "Lyle & Scott Pocket Jacket",
                            "brand": "Lyle & Scott",
                            "category": "outerwear",
                            "size_label": "M",
                            "fit_rating": "5",
                            "rating": "5",
                            "notes": "Fits well with medium knit beneath.",
                        },
                    )
                    assert w_up.status_code == 200, w_up.text
                    import html as html_lib

                    w_up_html = html_lib.unescape(w_up.text)
                    assert 'Lyle & Scott Size M → Chest 96–101cm / 38–40"' in w_up_html
                    assert "Brand guide:" in w_up_html
                    assert "43–45 in" in w_up_html

                    with Session(app.state.engine) as s:
                        saved_lyle = s.execute(
                            select(WardrobeItem).where(WardrobeItem.name == "Lyle & Scott Pocket Jacket")
                        ).scalar_one()
                        saved_lyle_id = saved_lyle.id
                        assert saved_lyle.size_guide is not None
                        assert saved_lyle.measurements["chest"]["min"] == 43.0
                        assert saved_lyle.measurements["chest"]["max"] == 45.0

                    # 4) Edit size M -> L recalculates Lyle & Scott Size L measurements and fit tolerances OOB
                    w_edit = client.post(
                        f"/api/wardrobe/{saved_lyle_id}/edit",
                        data={
                            "name": "Lyle & Scott Pocket Jacket",
                            "brand": "Lyle & Scott",
                            "category": "outerwear",
                            "size_label": "L",
                            "fit_rating": "5",
                            "rating": "5",
                            "notes": "Sized up for heavy layering.",
                        },
                    )
                    assert w_edit.status_code == 200, w_edit.text
                    w_edit_html = html_lib.unescape(w_edit.text)
                    assert 'Lyle & Scott Size L → Chest 101–107cm / 40–42"' in w_edit_html
                    assert "45–47 in" in w_edit_html
                    with Session(app.state.engine) as s:
                        edited_lyle = s.get(WardrobeItem, saved_lyle_id)
                        assert edited_lyle is not None
                        assert edited_lyle.size_guide is not None
                        assert edited_lyle.measurements["chest"]["min"] == 45.0
                        assert edited_lyle.measurements["chest"]["max"] == 47.0
    finally:
        reset_gemini_model_cache(clear_disk=True)
        ai_inspector.GEMINI_MODEL_CACHE_PATH = orig_cache_path
        ai_inspector.INSPECTOR_CACHE_PATH = orig_inspector_cache
        real_genai.Client = orig_client_cls  # type: ignore[misc]
        if prev_model_env is not None:
            os.environ["GEMINI_MODEL"] = prev_model_env
        else:
            os.environ.pop("GEMINI_MODEL", None)
        if prev_key is not None:
            os.environ["GEMINI_API_KEY"] = prev_key
        else:
            os.environ.pop("GEMINI_API_KEY", None)

    return "Single-pass grounded inspection, SQLite SHA-256 cache, 429 failover & brand size guide resolution OK"


if __name__ == "__main__":
    logging.basicConfig(level=logging.ERROR, format="%(levelname)s %(name)s: %(message)s")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for name, fn in CHECKS:
            try:
                detail = fn() or ""
                results.append((name, True, detail))
            except Exception as exc:  # noqa: BLE001
                results.append((name, False, f"{exc!r}\n{traceback.format_exc()}"))

    relevant_warnings = [
        f"{w.category.__name__} ({Path(w.filename).name}:{w.lineno}): {w.message}"
        for w in caught
    ]
    results.append(
        (
            "Zero warnings emitted during verification",
            len(relevant_warnings) == 0,
            "0 warnings" if not relevant_warnings else "\n  " + "\n  ".join(relevant_warnings),
        )
    )

    print("UX fixes & Wardrobe editing verification")
    print("========================================")
    for name, ok, detail in results:
        print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  — {detail}" if ok and detail else ""))
        if not ok:
            print(detail)
    failed = sum(not ok for _, ok, _ in results)
    print(f"\n{len(results) - failed}/{len(results)} checks passed")
    sys.exit(1 if failed else 0)
