"""Verification for AI inspection timeout/fallback fixes, form simplification,
1-5 fit rating scale, unified note parsing, and full wardrobe item editing.

Run:  .venv/bin/python scripts/verify_ux_fixes.py
Exits non-zero on any failure.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import plistlib
import re
import shutil
import sqlite3
import sys
import tempfile
import time
import traceback
import warnings
from datetime import timedelta  # noqa: E402
from io import BytesIO  # noqa: E402
from pathlib import Path  # noqa: E402
from types import SimpleNamespace  # noqa: E402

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
    DEFAULT_LOCAL_VLM_MODEL,
    GEMINI_HTTP_TIMEOUT_MS,
    GEMINI_MODEL,
    GEMINI_RATE_LIMIT_COOLDOWN_SECONDS,
    INSPECTOR_CACHE_PATH,
    NO_API_KEY_MESSAGE,
    InspectorCache,
    _free_web_product_lookup,
    _inspect_with_local_mlx_vlm,
    _is_quota_exhausted_error,
    _prepare_image_for_gemini,
    _reconcile_category_with_fabric,
    compute_engine_badge,
    discover_best_flash_model,
    enrich_garment_from_details,
    gemini_cooldown_remaining,
    inspect_garment_image,
    inspect_garment_url,
    is_gemini_in_cooldown,
    is_screenshot_filename,
    parse_pass_feedback_reason,
    record_gemini_cooldown,
    reset_gemini_cooldown,
    reset_gemini_model_cache,
    reset_inspector_cache,
    reset_local_vlm_cache,
    resolve_brand_and_subrange,
    resolve_brand_size_guide,
    warmup_local_vlm,
)
from app.config_loader import CONFIG_DIR, ProfileConfig, Source, load_all_configs  # noqa: E402
from app.database import (  # noqa: E402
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
from app.ingestor import (  # noqa: E402
    IngestResult,
    Ingestor,
    ScrapedProduct,
    detect_gender,
    extract_detail_fabric,
    extract_products_from_html,
    get_90_day_price_stats_map,
    reconcile_missing_products,
    save_products,
    source_default_gender,
)
from app.main import app  # noqa: E402
from app.scoring_engine import (  # noqa: E402
    _compute_anchor_centroid,
    classify_bucket,
    load_contextual_fabric_affinities,
    load_fit_note_preferences,
    load_learned_preference_rules,
    load_styling_usage_preferences,
    learn_contextual_fabric_affinities,
    learn_styling_usage_preferences,
    parse_styling_usage_cues,
    parse_unified_wardrobe_notes,
    record_feedback,
    score_all_products,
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
    assert GEMINI_HTTP_TIMEOUT_MS >= 10_000 and GEMINI_HTTP_TIMEOUT_MS == 20_000
    assert main_mod.INSPECT_ENDPOINT_TIMEOUT_SECONDS == 45.0
    autofill_js = (ROOT / "app" / "templates" / "partials" / "ai_autofill_script.html").read_text(
        encoding="utf-8"
    )
    assert "const CLIENT_INSPECT_TIMEOUT_MS = 50000;" in autofill_js

    # Verify prompt hygiene: no brand/sub-range example leakage and explicit hoodie_sweatshirt vs knitwear_top guidance
    prompt_low = ai_inspector._IMAGE_PROMPT.lower()
    for leaked in (
        "airism",
        "autograph",
        "goodmove",
        "reiss",
        "crew clothing",
        "lyle & scott",
        "hollister",
        "castore",
        "uniqlo",
        "m&s",
    ):
        assert leaked not in prompt_low, f"Unexpected prompt example leakage: {leaked}"
    assert "sub_range: leave empty" in prompt_low
    assert "hoodie_sweatshirt" in prompt_low and "loopback" in prompt_low
    assert "knitwear_top" in prompt_low and "visible knitted yarn" in prompt_low

    # Verify HttpOptions(timeout=20_000) is passed to genai.Client and ClientError(404) triggers discovery + retry
    import google.genai as real_genai
    from google.genai.errors import ClientError

    captured_clients: list[dict] = []
    orig_client_cls = real_genai.Client
    orig_cache_path = ai_inspector.GEMINI_MODEL_CACHE_PATH
    orig_inspector_cache = ai_inspector.INSPECTOR_CACHE_PATH
    orig_vlm_auto = ai_inspector.LOCAL_VLM_AUTO_DOWNLOAD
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
            ai_inspector.LOCAL_VLM_AUTO_DOWNLOAD = False
            reset_gemini_cooldown()
            reset_gemini_model_cache(clear_disk=True)

            real_genai.Client = _SpyClient  # type: ignore[misc]
            res_spy = inspect_garment_image(
                img_bytes, "reiss_merino.png", api_key="spy-key", auto_enrich=False, use_cache=False, use_local_vlm=False
            )
            assert res_spy.source == "gemini"
            assert res_spy.model_used == "gemini-3.5-flash-lite"
            assert len(captured_clients) == 1
            opts = captured_clients[0]["http_options"]
            assert opts is not None and opts.timeout >= 10_000 and opts.timeout == 20_000

            # Also check inspect_garment_url prompt has no static brand/sub-range example leakage
            url_spy_prompts: list[str] = []

            class _UrlPromptSpyClient:
                def __init__(self):
                    self.models = SimpleNamespace(generate_content=self._generate_content)

                def _generate_content(self, *, model, contents, config):
                    del model, config
                    url_spy_prompts.extend(str(p) for p in contents if isinstance(p, str))
                    return SimpleNamespace(
                        text='{"title":"Navy Sweatshirt","brand":"Generic Brand","sub_range":"",'
                        '"category":"hoodie_sweatshirt","estimated_size":"M",'
                        '"fabric_composition":"100% Cotton loopback jersey","description":"Loopback sweatshirt.",'
                        '"title_confidence":90,"brand_confidence":90,"category_confidence":95,'
                        '"size_confidence":70,"fabric_confidence":85,"reasoning_notes":"OK"}'
                    )

            inspect_garment_url(
                "https://example.com/product/navy-loopback-sweatshirt",
                api_key="spy-key",
                fetch_page=False,
                client=_UrlPromptSpyClient(),
            )
            url_prompt_low = "\n".join(url_spy_prompts).lower()
            for leaked in (
                "airism",
                "autograph",
                "goodmove",
                "reiss",
                "crew clothing",
                "lyle & scott",
                "hollister",
                "castore",
                "uniqlo",
                "m&s",
            ):
                assert leaked not in url_prompt_low, f"URL prompt leaked {leaked}"
            assert "sub_range: leave empty" in url_prompt_low
            assert "hoodie_sweatshirt" in url_prompt_low and "knitwear_top" in url_prompt_low

            real_genai.Client = orig_client_cls  # type: ignore[misc]
            healing_client = _SelfHealingSpyClient()
            res_heal = inspect_garment_image(
                img_bytes,
                "reiss_merino.png",
                api_key="spy-key",
                client=healing_client,
                auto_enrich=False,
                use_cache=False,
                use_local_vlm=False,
            )
            assert res_heal.source == "gemini"
            assert res_heal.model_used == "gemini-3.9-flash"
            assert healing_client.calls == ["gemini-3.5-flash-lite", "gemini-3.9-flash"]
            assert healing_client.list_calls == 1
    finally:
        reset_gemini_cooldown()
        reset_gemini_model_cache(clear_disk=False)
        ai_inspector.GEMINI_MODEL_CACHE_PATH = orig_cache_path
        ai_inspector.INSPECTOR_CACHE_PATH = orig_inspector_cache
        ai_inspector.LOCAL_VLM_AUTO_DOWNLOAD = orig_vlm_auto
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
            use_local_vlm=False,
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
            r_s = inspect_garment_image(
                img_bytes, s_fn, api_key="", use_vision_hints=False, use_cache=False, use_local_vlm=False
            )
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
        kwargs.setdefault("use_local_vlm", False)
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
                    assert "fashionsiglip" in j_img["reasoning_notes"].lower()

                    shoe_anchor = paths["anchor_dir"] / "anchor_05_asics_gel_resolution_x.png"
                    if shoe_anchor.is_file():
                        r_shoe_to = client.post(
                            "/api/inspect/image",
                            files={
                                "file": (
                                    "Screenshot 2026-11-19 at 15.00.00.png",
                                    shoe_anchor.read_bytes(),
                                    "image/png",
                                )
                            },
                        )
                        assert r_shoe_to.status_code == 200
                        j_shoe = r_shoe_to.json()
                        assert j_shoe["source"] == "local_fallback"
                        assert j_shoe["category"] == "footwear", j_shoe
                        assert j_shoe["category"] != "knitwear_top"
                        assert "timed out" in j_shoe["reasoning_notes"].lower()
                        assert "fashionsiglip" in j_shoe["reasoning_notes"].lower()

                    orig_vision_hint = ai_inspector._vision_category_hint
                    try:
                        ai_inspector._vision_category_hint = lambda *a, **kw: ("footwear", 64, 0.31)
                        r_shoe_mock = client.post(
                            "/api/inspect/image",
                            files={"file": ("Screenshot 2026-11-19 at 15.05.00.png", img_bytes, "image/png")},
                        )
                        assert r_shoe_mock.status_code == 200
                        j_shoe_mock = r_shoe_mock.json()
                        assert j_shoe_mock["source"] == "local_fallback"
                        assert j_shoe_mock["category"] == "footwear"
                        assert j_shoe_mock["category"] != "knitwear_top"
                        assert "timed out" in j_shoe_mock["reasoning_notes"].lower()
                        assert "fashionsiglip" in j_shoe_mock["reasoning_notes"].lower()
                    finally:
                        ai_inspector._vision_category_hint = orig_vision_hint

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

    return "Gemini models/HttpOptions(20s/45s/50s), prompt hygiene, no-key fast fallback, FashionSigLIP timeout fallback & screenshot cleanup OK"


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
                    assert cosine_similarity(centroid_before, centroid_after) < 0.99999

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
                orig_bm_name = load_all_configs(paths["config_dir"]).profile.benchmark_garments[0].name
                with Session(app.state.engine) as s:
                    bm = s.execute(
                        select(WardrobeItem).where(
                            WardrobeItem.is_benchmark.is_(True),
                            WardrobeItem.name == orig_bm_name,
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
                assert orig_bm_name not in bm_names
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
    orig_vlm_auto = ai_inspector.LOCAL_VLM_AUTO_DOWNLOAD
    orig_vlm_cached_fn = ai_inspector._is_local_vlm_cached
    prev_model_env = os.environ.pop("GEMINI_MODEL", None)
    try:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            cache_path = td_path / ".gemini_model_cache.json"
            ai_inspector.GEMINI_MODEL_CACHE_PATH = cache_path
            ai_inspector.INSPECTOR_CACHE_PATH = td_path / "inspector_cache.sqlite"
            ai_inspector.LOCAL_VLM_AUTO_DOWNLOAD = False
            ai_inspector._is_local_vlm_cached = lambda *a, **kw: False  # type: ignore[assignment]
            reset_local_vlm_cache()
            reset_gemini_cooldown()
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
                use_local_vlm=False,
            )
            assert res_both_fail.source == "local_fallback"
            assert client_both_503.calls == ["gemini-3.5-flash-lite", "gemini-3.8-flash"]
            assert client_both_503.list_calls == 0
            assert "gemini-3.5-flash-lite" in res_both_fail.reasoning_notes
            assert "gemini-3.8-flash" in res_both_fail.reasoning_notes
    finally:
        reset_gemini_cooldown()
        reset_local_vlm_cache()
        reset_gemini_model_cache(clear_disk=True)
        ai_inspector.GEMINI_MODEL_CACHE_PATH = orig_cache_path
        ai_inspector.INSPECTOR_CACHE_PATH = orig_inspector_cache
        ai_inspector.LOCAL_VLM_AUTO_DOWNLOAD = orig_vlm_auto
        ai_inspector._is_local_vlm_cached = orig_vlm_cached_fn  # type: ignore[assignment]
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

        prof_check6 = load_all_configs(config_dir).profile
        bm0_name = prof_check6.benchmark_garments[0].name
        bm0_cat = prof_check6.benchmark_garments[0].category
        bm0_size = prof_check6.benchmark_garments[0].size_label
        bm0_slug = re.sub(r"[^a-z0-9]+", "_", bm0_name.lower()).strip("_")

        p_navy = anchor_dir / f"anchor_01_{bm0_slug}.png"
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
                    name=bm0_name,
                    brand="Benchmark",
                    category=bm0_cat,
                    size_label=bm0_size,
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
@check("Free DuckDuckGo + ingestor web lookup, pure Gemini Vision (no google_search), cooldown & POST /api/inspect/enrich")
def _():
    import google.genai as real_genai
    from urllib.parse import quote_plus

    cfg = load_all_configs()
    img_bytes = _png_bytes((24, 38, 72), (225, 225, 225))
    orig_cache_path = ai_inspector.GEMINI_MODEL_CACHE_PATH
    orig_inspector_cache = ai_inspector.INSPECTOR_CACHE_PATH
    orig_vlm_auto = ai_inspector.LOCAL_VLM_AUTO_DOWNLOAD
    orig_web_lookup_fn = ai_inspector._free_web_product_lookup
    prev_model_env = os.environ.pop("GEMINI_MODEL", None)
    prev_key = os.environ.pop("GEMINI_API_KEY", None)

    hollister_url = "https://www.hollisterco.com/shop/uk/p/heavyweight-fleece-hoodie"
    ddg_html = (
        "<html><body>"
        '<div class="result result--ad"><a class="result__a" href="https://duckduckgo.com/y.js?u3=ad">Ad</a></div>'
        '<div class="result"><a class="result__a" href="https://www.pinterest.com/pin/123">Pinterest Pin</a></div>'
        f'<div class="result"><a class="result__a" href="//duckduckgo.com/l/?uddg={quote_plus(hollister_url)}">'
        "Hollister Heavyweight Fleece Hoodie</a>"
        '<a class="result__snippet">80% Cotton, 20% Recycled Polyester heavyweight brushed fleece.</a></div>'
        "</body></html>"
    )
    product_html = (
        "<html><head>"
        '<script type="application/ld+json">'
        '{"@context":"https://schema.org","@type":"Product",'
        '"name":"Hollister Heavyweight Fleece Hoodie",'
        '"brand":{"@type":"Brand","name":"Hollister"},'
        '"description":"Soft brushed fleece pullover hoodie — 80% Cotton, 20% Recycled Polyester.",'
        '"offers":{"@type":"Offer","price":"45.00","priceCurrency":"GBP"}}'
        "</script></head><body>"
        "<h1>Hollister Heavyweight Fleece Hoodie</h1>"
        "<p>Material composition: 80% Cotton, 20% Recycled Polyester heavyweight fleece.</p>"
        "</body></html>"
    )

    transport_calls: list[str] = []

    def _mock_transport_handler(request: httpx.Request) -> httpx.Response:
        url_str = str(request.url)
        transport_calls.append(url_str)
        if url_str.startswith(ai_inspector.DUCKDUCKGO_HTML_URL):
            return httpx.Response(200, text=ddg_html)
        if url_str == hollister_url:
            return httpx.Response(200, text=product_html)
        return httpx.Response(404, text="Not found")

    class _PureGeminiSpyClient:
        init_count = 0
        instances: list["_PureGeminiSpyClient"] = []

        def __init__(self, *, api_key=None, http_options=None, **kwargs):
            del api_key, http_options, kwargs
            type(self).init_count += 1
            type(self).instances.append(self)
            self.calls: list[dict] = []
            self.models = SimpleNamespace(generate_content=self._generate_content)

        def _generate_content(self, *, model, contents, config):
            assert getattr(config, "tools", None) is None, "Must NEVER send paid google_search tools!"
            self.calls.append({"model": model, "contents": contents, "config": config})
            return SimpleNamespace(
                text=json.dumps(
                    {
                        "title": "Hollister Heavyweight Fleece Hoodie",
                        "brand": "Hollister",
                        "sub_range": None,
                        "category": "hoodie_sweatshirt",
                        "estimated_size": "M",
                        "fabric_composition": "80% Cotton, 20% Recycled Polyester",
                        "fabric_summary": "80% Cotton / 20% Recycled Polyester heavyweight fleece",
                        "description": "Soft brushed fleece pullover hoodie with double-lined hood.",
                        "matched_url": hollister_url,
                        "title_confidence": 93,
                        "brand_confidence": 96,
                        "category_confidence": 95,
                        "size_confidence": 88,
                        "fabric_confidence": 94,
                        "reasoning_notes": "Pure Gemini Flash Vision + free DuckDuckGo web product scrape.",
                    }
                )
            )

        def close(self):
            return None

    class _LowConfImageClient:
        def __init__(self):
            self.calls: list[dict] = []
            self.models = SimpleNamespace(generate_content=self._generate_content)

        def _generate_content(self, *, model, contents, config):
            del model, contents
            assert getattr(config, "tools", None) is None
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
            ai_inspector.LOCAL_VLM_AUTO_DOWNLOAD = False
            reset_gemini_cooldown()
            reset_gemini_model_cache(clear_disk=True)
            reset_inspector_cache()

            mock_http = httpx.Client(transport=httpx.MockTransport(_mock_transport_handler))
            try:
                # 1) Direct _free_web_product_lookup parses DuckDuckGo HTML redirect, skips ads/pinterest, always runs fresh (no web_lookup_cache)
                w1 = _free_web_product_lookup("Hollister", "Heavyweight Fleece Hoodie", http_client=mock_http)
                assert w1 is not None
                assert w1["matched_url"] == hollister_url
                assert "80% Cotton, 20% Recycled Polyester" in (w1["fabric"] or "")
                assert len(transport_calls) == 2

                w2 = _free_web_product_lookup("Hollister", "Heavyweight Fleece Hoodie", http_client=mock_http)
                assert w2 is not None and w2["matched_url"] == hollister_url
                assert len(transport_calls) == 4, "2nd lookup must execute fresh (no web_lookup_cache)"
                if ai_inspector.INSPECTOR_CACHE_PATH.is_file():
                    c_web = sqlite3.connect(ai_inspector.INSPECTOR_CACHE_PATH)
                    try:
                        tables_web = {
                            r[0]
                            for r in c_web.execute(
                                "SELECT name FROM sqlite_master WHERE type='table'"
                            ).fetchall()
                        }
                    finally:
                        c_web.close()
                    assert "web_lookup_cache" not in tables_web

                # 2) enrich_garment_from_details uses free web lookup + pure Gemini (tools=None) & strict privacy
                direct_client = _PureGeminiSpyClient()
                res_direct = enrich_garment_from_details(
                    "Hollister",
                    "Heavyweight Fleece Hoodie",
                    category="hoodie_sweatshirt",
                    image_bytes=img_bytes,
                    api_key="fake-key",
                    client=direct_client,
                    http_client=mock_http,
                    use_cache=False,
                )
                assert res_direct.source == "gemini"
                assert res_direct.grounded is True
                assert res_direct.matched_url == hollister_url
                assert res_direct.fabric_composition == "80% Cotton, 20% Recycled Polyester"
                assert getattr(direct_client.calls[0]["config"], "tools", None) is None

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

                # 3) Free web lookup enriches even offline / during 429 cooldown with web-scraped fabric
                res_offline_web = enrich_garment_from_details(
                    "Hollister",
                    "Heavyweight Fleece Hoodie",
                    category="hoodie_sweatshirt",
                    api_key="",
                    http_client=mock_http,
                    use_cache=True,
                    use_local_vlm=False,
                )
                assert res_offline_web.grounded is True
                assert res_offline_web.matched_url == hollister_url
                assert "80% Cotton" in res_offline_web.fabric_composition
                assert res_offline_web.fabric_confidence >= 80
            finally:
                mock_http.close()

            # 4) inspect_garment_image performs ONE pure Gemini Vision call (tools=None) & exposes engine_badge
            reset_inspector_cache()
            _PureGeminiSpyClient.init_count = 0
            _PureGeminiSpyClient.instances.clear()
            real_genai.Client = _PureGeminiSpyClient  # type: ignore[misc]
            res_auto = inspect_garment_image(img_bytes, "hollister_hoodie.png", api_key="fake-key")
            assert _PureGeminiSpyClient.init_count == 1
            assert len(_PureGeminiSpyClient.instances[-1].calls) == 1
            assert getattr(_PureGeminiSpyClient.instances[-1].calls[0]["config"], "tools", None) is None
            assert res_auto.source == "gemini"
            assert res_auto.model_used == "gemini-3.5-flash-lite"
            assert res_auto.engine_badge == "☁️ Gemini Flash (Free Tier)"
            assert res_auto.cached is False
            assert res_auto.estimated_size == "M"
            assert res_auto.size_confidence == 88
            assert res_auto.fabric_composition == "80% Cotton, 20% Recycled Polyester"
            assert res_auto.size_guide is not None
            assert "Hollister Size M" in res_auto.size_guide.display_summary
            real_genai.Client = orig_client_cls  # type: ignore[misc]

            # 5) Low-confidence / generic image (tools=None, only 1 call)
            reset_inspector_cache()
            low_client = _LowConfImageClient()
            res_low = inspect_garment_image(
                img_bytes, "photo.png", api_key="fake-key", client=low_client, use_local_vlm=False
            )
            assert len(low_client.calls) == 1
            assert low_client.calls[0]["tools"] is None
            assert res_low.grounded is False

            # 6) POST /api/inspect/enrich endpoint using mocked _free_web_product_lookup + pure Gemini Flash
            reset_inspector_cache()
            ai_inspector._free_web_product_lookup = lambda *a, **kw: {
                "matched_url": hollister_url,
                "scraped_title": "Hollister Heavyweight Fleece Hoodie",
                "scraped_brand": "Hollister",
                "fabric": "80% Cotton, 20% Recycled Polyester",
                "description": "Soft brushed fleece pullover hoodie.",
                "price": 45.0,
                "image_url": None,
                "category": "hoodie_sweatshirt",
                "snippets": ["80% Cotton, 20% Recycled Polyester heavyweight fleece"],
                "page_excerpt": "80% Cotton, 20% Recycled Polyester",
            }
            paths = _copy_workspace_to_temp(td_path / "ws")
            os.environ["GEMINI_API_KEY"] = "fake-key"
            real_genai.Client = _PureGeminiSpyClient  # type: ignore[misc]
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
                    assert "80% Cotton" in j_form["fabric_composition"]
                    assert j_form["matched_url"] == hollister_url
                    assert j_form["engine_badge"] == "☁️ Gemini Flash (Free Tier)"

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
        reset_gemini_cooldown()
        reset_gemini_model_cache(clear_disk=True)
        ai_inspector._free_web_product_lookup = orig_web_lookup_fn
        ai_inspector.GEMINI_MODEL_CACHE_PATH = orig_cache_path
        ai_inspector.INSPECTOR_CACHE_PATH = orig_inspector_cache
        ai_inspector.LOCAL_VLM_AUTO_DOWNLOAD = orig_vlm_auto
        real_genai.Client = orig_client_cls  # type: ignore[misc]
        if prev_model_env is not None:
            os.environ["GEMINI_MODEL"] = prev_model_env
        else:
            os.environ.pop("GEMINI_MODEL", None)
        if prev_key is not None:
            os.environ["GEMINI_API_KEY"] = prev_key
        else:
            os.environ.pop("GEMINI_API_KEY", None)

    return "Free DuckDuckGo+ingestor web lookup, pure Gemini Vision (no google_search) & /api/inspect/enrich OK"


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
@check("3-Tier Hybrid AI Pipeline: Cache, Pure Gemini + 5-min 429 cooldown, MLX VLM Tier-3, Free Web Lookup & Brand Size Guides")
def _():
    import types as py_types
    from urllib.parse import quote_plus
    import google.genai as real_genai
    from google.genai.errors import ClientError, ServerError

    cfg = load_all_configs()
    orig_client_cls = real_genai.Client
    orig_cache_path = ai_inspector.GEMINI_MODEL_CACHE_PATH
    orig_inspector_cache = ai_inspector.INSPECTOR_CACHE_PATH
    orig_vlm_auto = ai_inspector.LOCAL_VLM_AUTO_DOWNLOAD
    orig_vlm_cached_fn = ai_inspector._is_local_vlm_cached
    orig_sys_mlx = sys.modules.get("mlx_vlm", ...)
    orig_sys_mlx_prompt = sys.modules.get("mlx_vlm.prompt_utils", ...)
    orig_sys_mlx_utils = sys.modules.get("mlx_vlm.utils", ...)
    prev_model_env = os.environ.pop("GEMINI_MODEL", None)
    prev_key = os.environ.pop("GEMINI_API_KEY", None)

    class _PureVisionSpy:
        init_count = 0
        instances: list["_PureVisionSpy"] = []

        def __init__(self, *, api_key=None, http_options=None, **kwargs):
            del api_key, http_options, kwargs
            type(self).init_count += 1
            type(self).instances.append(self)
            self.calls: list[dict] = []
            self.models = SimpleNamespace(generate_content=self._generate_content)

        def _generate_content(self, *, model, contents, config):
            assert getattr(config, "tools", None) is None, "Must NEVER send paid google_search tools!"
            self.calls.append({"model": model, "contents": contents, "config": config})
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
                        "title_confidence": 92,
                        "brand_confidence": 95,
                        "category_confidence": 94,
                        "size_confidence": 90,
                        "fabric_confidence": 91,
                        "reasoning_notes": "Golden eagle crest and funnel collar identified visually.",
                    }
                )
            )

        def close(self):
            return None

    class _RateLimitFailoverSpy:
        def __init__(self, *, fail_both: bool = False):
            self.fail_both = fail_both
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
            del contents
            assert getattr(config, "tools", None) is None
            self.calls.append(model)
            if model == "gemini-3.5-flash-lite" or self.fail_both:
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
                        "title_confidence": 90,
                        "brand_confidence": 92,
                        "category_confidence": 93,
                        "size_confidence": 85,
                        "fabric_confidence": 88,
                        "reasoning_notes": "Recovered via gemini-3.8-flash failover.",
                    }
                )
            )

    class _UnknownBrandSizeGuideClient:
        def __init__(self):
            self.calls: list[dict] = []
            self.models = SimpleNamespace(generate_content=self._generate_content)

        def _generate_content(self, *, model, contents, config):
            assert getattr(config, "tools", None) is None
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
            ai_inspector.LOCAL_VLM_AUTO_DOWNLOAD = False
            reset_gemini_cooldown()
            reset_local_vlm_cache()
            reset_gemini_model_cache(clear_disk=True)
            reset_inspector_cache()

            lyle_img = _png_bytes((22, 34, 58), (210, 175, 65))
            other_img = _png_bytes((40, 62, 48), (225, 225, 225))
            vlm_img = _png_bytes((18, 52, 84), (215, 195, 110))
            fallback_img = _png_bytes((85, 25, 35), (220, 220, 220))

            # (a) Tier-2 pure Gemini Vision (no google_search tools) always executes fresh (no image_inspection_cache)
            assert 'tools=[{"google_search"' not in (ROOT / "app" / "ai_inspector.py").read_text(encoding="utf-8")
            pure_spy = _PureVisionSpy()
            res1 = inspect_garment_image(
                lyle_img,
                "IMG_9901.png",
                api_key="fake-key",
                client=pure_spy,
                use_local_vlm=False,
            )
            assert len(pure_spy.calls) == 1
            assert getattr(pure_spy.calls[0]["config"], "tools", None) is None
            assert pure_spy.calls[0]["model"] == "gemini-3.5-flash-lite"
            assert res1.source == "gemini"
            assert res1.model_used == "gemini-3.5-flash-lite"
            assert res1.engine_badge == "☁️ Gemini Flash (Free Tier)"
            assert res1.grounded is False
            assert res1.cached is False
            assert res1.brand == "Lyle & Scott"
            assert res1.estimated_size == "M"
            assert res1.size_guide is not None
            assert 'Lyle & Scott Size M → Chest 96–101cm / 38–40"' in res1.size_guide.display_summary

            # Repeat upload executes fresh (no SHA-256 image cache) and keeps brand_size_guide_cache-only schema
            res2 = inspect_garment_image(
                lyle_img,
                "renamed_harrington.png",
                api_key="fake-key",
                client=pure_spy,
                use_local_vlm=False,
            )
            assert len(pure_spy.calls) == 2, "Repeat upload must run fresh without image_inspection_cache"
            assert res2.cached is False
            assert res2.engine_badge == "☁️ Gemini Flash (Free Tier)"
            assert res2.source == "gemini"
            assert res2.title == res1.title
            assert res2.size_guide is not None

            if inspector_cache_db.is_file():
                c_conn = sqlite3.connect(inspector_cache_db)
                try:
                    tbls_a = {
                        r[0]
                        for r in c_conn.execute(
                            "SELECT name FROM sqlite_master WHERE type='table'"
                        ).fetchall()
                    }
                finally:
                    c_conn.close()
                assert tbls_a.issubset({"brand_size_guide_cache"}), tbls_a

            # (b) Tier-2 429 failover (3.5-flash-lite -> 3.8-flash) + 5-min cooldown when both hit 429
            failover_client = _RateLimitFailoverSpy(fail_both=False)
            res_429 = inspect_garment_image(
                other_img,
                "crew_jacket.png",
                api_key="fake-key",
                client=failover_client,
                use_cache=False,
                use_local_vlm=False,
            )
            assert res_429.source == "gemini"
            assert res_429.model_used == "gemini-3.8-flash"
            assert failover_client.calls == ["gemini-3.5-flash-lite", "gemini-3.8-flash"]
            assert not is_gemini_in_cooldown()
            assert not cache_model_path.exists()

            # Exhaust both models with 429 -> records 5-minute cooldown
            double_429_client = _RateLimitFailoverSpy(fail_both=True)
            res_cool = inspect_garment_image(
                fallback_img,
                "mens_navy_jumper.png",
                api_key="fake-key",
                client=double_429_client,
                use_cache=False,
                use_local_vlm=False,
            )
            assert res_cool.source == "local_fallback"
            assert res_cool.engine_badge == "🧭 Local FashionSigLIP"
            assert double_429_client.calls == ["gemini-3.5-flash-lite", "gemini-3.8-flash"]
            assert is_gemini_in_cooldown()
            assert (GEMINI_RATE_LIMIT_COOLDOWN_SECONDS - 10) <= gemini_cooldown_remaining() <= GEMINI_RATE_LIMIT_COOLDOWN_SECONDS

            # During active cooldown, Tier 2 is skipped completely (0 Gemini calls!)
            skipped_spy = _PureVisionSpy()
            res_skipped = inspect_garment_image(
                fallback_img,
                "mens_navy_jumper.png",
                api_key="fake-key",
                client=skipped_spy,
                use_cache=False,
                use_local_vlm=False,
            )
            assert len(skipped_spy.calls) == 0, "Cooldown must skip Tier-2 Gemini calls completely!"
            assert res_skipped.source == "local_fallback"
            assert "cooldown" in res_skipped.reasoning_notes.lower()

            # (c) Tier-3 mocked mlx-vlm (Qwen2.5-VL-3B-Instruct-4bit) parsing & cooldown routing
            vlm_calls: list[dict] = []
            fake_mlx_vlm = py_types.ModuleType("mlx_vlm")
            fake_mlx_prompt = py_types.ModuleType("mlx_vlm.prompt_utils")
            fake_mlx_utils = py_types.ModuleType("mlx_vlm.utils")

            fake_mlx_vlm.load = lambda repo_id, **kw: (SimpleNamespace(repo=repo_id), SimpleNamespace(tok="proc"))  # type: ignore[attr-defined]
            fake_mlx_utils.load_config = lambda repo_id, **kw: {"model_type": "qwen2_5_vl"}  # type: ignore[attr-defined]
            fake_mlx_prompt.apply_chat_template = (  # type: ignore[attr-defined]
                lambda processor, config, prompt, num_images=1, **kw: f"<|im_start|>{prompt}<|im_end|>"
            )

            def _fake_mlx_generate(model, processor, prompt, *, image=None, max_tokens=512, verbose=False, **kw):
                del processor, verbose, kw
                vlm_calls.append({"repo": model.repo, "image": list(image or []), "max_tokens": max_tokens, "prompt": prompt})
                assert image and Path(image[0]).is_file(), "Expected readable temp JPEG image for mlx_vlm.generate"
                return SimpleNamespace(
                    text=json.dumps(
                        {
                            "title": "Lyle & Scott Harrington Jacket",
                            "brand": "Lyle & Scott",
                            "sub_range": None,
                            "category": "outerwear",
                            "estimated_size": "M",
                            "fabric_composition": "100% Cotton Twill shell, Tartan lining",
                            "fabric_summary": "100% Cotton Twill shell — durable water-repellent weave",
                            "description": "Classic navy Harrington jacket identified locally.",
                            "title_confidence": 89,
                            "brand_confidence": 92,
                            "category_confidence": 91,
                            "size_confidence": 84,
                            "fabric_confidence": 86,
                            "reasoning_notes": "Parsed on Apple Silicon MLX VLM.",
                        }
                    )
                )

            fake_mlx_vlm.generate = _fake_mlx_generate  # type: ignore[attr-defined]
            sys.modules["mlx_vlm"] = fake_mlx_vlm
            sys.modules["mlx_vlm.prompt_utils"] = fake_mlx_prompt
            sys.modules["mlx_vlm.utils"] = fake_mlx_utils
            ai_inspector._is_local_vlm_cached = lambda *a, **kw: True  # type: ignore[assignment]
            reset_local_vlm_cache()

            direct_vlm = _inspect_with_local_mlx_vlm(vlm_img, "IMG_4411.png")
            assert direct_vlm is not None
            assert direct_vlm.source == "local_vlm"
            assert direct_vlm.model_used == DEFAULT_LOCAL_VLM_MODEL
            assert direct_vlm.engine_badge == "🖥️ Local M3 VLM (Qwen2.5-VL-3B)"
            assert direct_vlm.brand == "Lyle & Scott"
            assert direct_vlm.estimated_size == "M"
            assert len(vlm_calls) == 1

            # During active 429 cooldown, inspect_garment_image skips Tier 2 and runs Tier 3 MLX VLM,
            # WITHOUT locking the local_vlm fallback result into image_inspection_cache.
            tier3_res = inspect_garment_image(
                vlm_img,
                "IMG_4411.png",
                api_key="fake-key",
                client=skipped_spy,
                use_local_vlm=True,
            )
            assert len(skipped_spy.calls) == 0
            assert tier3_res.source == "local_vlm"
            assert tier3_res.cached is False
            assert tier3_res.engine_badge == "🖥️ Local M3 VLM (Qwen2.5-VL-3B)"
            assert tier3_res.size_guide is not None
            assert 'Lyle & Scott Size M → Chest 96–101cm / 38–40"' in tier3_res.size_guide.display_summary
            assert len(vlm_calls) == 2

            if inspector_cache_db.is_file():
                c_vlm = sqlite3.connect(inspector_cache_db)
                try:
                    vlm_tbls = {
                        r[0]
                        for r in c_vlm.execute(
                            "SELECT name FROM sqlite_master WHERE type='table'"
                        ).fetchall()
                    }
                finally:
                    c_vlm.close()
                assert "image_inspection_cache" not in vlm_tbls

            # Repeat upload while still in cooldown runs local VLM again
            tier3_repeat = inspect_garment_image(
                vlm_img,
                "IMG_4411_copy.png",
                api_key="fake-key",
                client=skipped_spy,
                use_local_vlm=True,
            )
            assert tier3_repeat.cached is False
            assert tier3_repeat.source == "local_vlm"
            assert len(vlm_calls) == 3

            # Failover policy with cached Tier-3 local VLM:
            # - 504 DEADLINE_EXCEEDED / ReadTimeout / 503 UNAVAILABLE fail over once to gemini-3.8-flash before Tier-3 local VLM
            # - 429 RESOURCE_EXHAUSTED skips gemini-3.8-flash, starts cooldown, and jumps straight to Tier-3 local VLM
            err_504 = ServerError(
                504,
                {"error": {"code": 504, "status": "DEADLINE_EXCEEDED", "message": "Deadline expired"}},
            )
            err_503 = ServerError(
                503,
                {"error": {"code": 503, "status": "UNAVAILABLE", "message": "Overloaded"}},
            )
            err_429_quota = ClientError(
                429,
                {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED", "message": "Quota exceeded"}},
            )
            assert _is_quota_exhausted_error(err_429_quota) is True
            assert _is_quota_exhausted_error(err_504) is False
            assert _is_quota_exhausted_error(err_503) is False
            assert _is_quota_exhausted_error(httpx.ReadTimeout("slow gemini read")) is False

            class _ModelFailoverSpy:
                def __init__(self, fail_map: dict[str, Exception]):
                    self.fail_map = dict(fail_map)
                    self.calls: list[str] = []
                    self.models = SimpleNamespace(generate_content=self._generate_content)

                def _generate_content(self, *, model, contents, config):
                    del contents, config
                    self.calls.append(model)
                    if model in self.fail_map:
                        raise self.fail_map[model]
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
                                "description": "Navy waxed cotton field jacket with chest emblem.",
                                "title_confidence": 92,
                                "brand_confidence": 94,
                                "category_confidence": 93,
                                "size_confidence": 85,
                                "fabric_confidence": 89,
                                "reasoning_notes": "Recovered via gemini-3.8-flash logo recognition.",
                            }
                        )
                    )

            class _SingleFailSpy:
                def __init__(self, exc: Exception):
                    self.exc = exc
                    self.calls: list[str] = []
                    self.models = SimpleNamespace(generate_content=self._generate_content)

                def _generate_content(self, *, model, contents, config):
                    del contents, config
                    self.calls.append(model)
                    raise self.exc

            # (1) 504 on gemini-3.5-flash-lite fails over once to gemini-3.8-flash and succeeds in cloud
            reset_gemini_cooldown()
            spy_504_ok = _ModelFailoverSpy({"gemini-3.5-flash-lite": err_504})
            res_504_ok = inspect_garment_image(
                vlm_img,
                "IMG_504_ok.png",
                api_key="fake-key",
                client=spy_504_ok,
                use_cache=False,
                use_local_vlm=True,
            )
            assert spy_504_ok.calls == ["gemini-3.5-flash-lite", "gemini-3.8-flash"], spy_504_ok.calls
            assert res_504_ok.source == "gemini"
            assert res_504_ok.model_used == "gemini-3.8-flash"
            assert not is_gemini_in_cooldown()

            # (2) 504 on both gemini-3.5-flash-lite & gemini-3.8-flash falls back cleanly to Tier-3 local VLM
            spy_504_both = _SingleFailSpy(err_504)
            res_504_both = inspect_garment_image(
                vlm_img,
                "IMG_504_both.png",
                api_key="fake-key",
                client=spy_504_both,
                use_cache=False,
                use_local_vlm=True,
            )
            assert spy_504_both.calls == ["gemini-3.5-flash-lite", "gemini-3.8-flash"], spy_504_both.calls
            assert res_504_both.source == "local_vlm"
            assert res_504_both.engine_badge == "🖥️ Local M3 VLM (Qwen2.5-VL-3B)"
            assert not is_gemini_in_cooldown()

            # (3) ReadTimeout on gemini-3.5-flash-lite fails over once to gemini-3.8-flash
            spy_to_ok = _ModelFailoverSpy({"gemini-3.5-flash-lite": httpx.ReadTimeout("slow gemini read")})
            res_to_ok = inspect_garment_image(
                vlm_img,
                "IMG_to_ok.png",
                api_key="fake-key",
                client=spy_to_ok,
                use_cache=False,
                use_local_vlm=True,
            )
            assert spy_to_ok.calls == ["gemini-3.5-flash-lite", "gemini-3.8-flash"], spy_to_ok.calls
            assert res_to_ok.source == "gemini"
            assert res_to_ok.model_used == "gemini-3.8-flash"

            to_both_spy = _SingleFailSpy(httpx.ReadTimeout("slow gemini read"))
            res_fast_to = inspect_garment_image(
                vlm_img,
                "IMG_fast_to.png",
                api_key="fake-key",
                client=to_both_spy,
                use_cache=False,
                use_local_vlm=True,
            )
            assert to_both_spy.calls == ["gemini-3.5-flash-lite", "gemini-3.8-flash"], to_both_spy.calls
            assert res_fast_to.source == "local_vlm"
            assert res_fast_to.engine_badge == "🖥️ Local M3 VLM (Qwen2.5-VL-3B)"
            assert not is_gemini_in_cooldown()

            # (4) 503 UNAVAILABLE on both models falls back to Tier-3 local VLM after trying 3.8-flash
            unavail_fast_spy = _SingleFailSpy(err_503)
            res_fast_503 = inspect_garment_image(
                vlm_img,
                "IMG_fast_503.png",
                api_key="fake-key",
                client=unavail_fast_spy,
                use_cache=False,
                use_local_vlm=True,
            )
            assert unavail_fast_spy.calls == ["gemini-3.5-flash-lite", "gemini-3.8-flash"], unavail_fast_spy.calls
            assert res_fast_503.source == "local_vlm"
            assert not is_gemini_in_cooldown()

            # (5) 429 RESOURCE_EXHAUSTED skips gemini-3.8-flash even when 3.8-flash would succeed, jumping straight to Tier-3 local VLM
            rl_fast_spy = _RateLimitFailoverSpy(fail_both=False)
            res_fast_429 = inspect_garment_image(
                vlm_img,
                "IMG_fast_429.png",
                api_key="fake-key",
                client=rl_fast_spy,
                use_cache=False,
                use_local_vlm=True,
            )
            assert rl_fast_spy.calls == ["gemini-3.5-flash-lite"], rl_fast_spy.calls
            assert is_gemini_in_cooldown()
            assert res_fast_429.source == "local_vlm"
            assert res_fast_429.engine_badge == "🖥️ Local M3 VLM (Qwen2.5-VL-3B)"

            # warmup_local_vlm temporarily sets HF_HUB_OFFLINE="0" and restores previous value in finally
            prev_hf_env = os.environ.get("HF_HUB_OFFLINE")
            hf_const_mod = sys.modules.get("huggingface_hub.constants")
            prev_hf_const = getattr(hf_const_mod, "HF_HUB_OFFLINE", None) if hf_const_mod else None
            observed_warmup_env: list[Optional[str]] = []
            observed_warmup_const: list[Optional[bool]] = []
            orig_fake_load = fake_mlx_vlm.load  # type: ignore[attr-defined]
            try:
                os.environ["HF_HUB_OFFLINE"] = "1"
                if hf_const_mod is not None and hasattr(hf_const_mod, "HF_HUB_OFFLINE"):
                    hf_const_mod.HF_HUB_OFFLINE = True  # type: ignore[attr-defined]

                def _spy_load_ok(repo_id, **kw):
                    observed_warmup_env.append(os.environ.get("HF_HUB_OFFLINE"))
                    if hf_const_mod is not None and hasattr(hf_const_mod, "HF_HUB_OFFLINE"):
                        observed_warmup_const.append(hf_const_mod.HF_HUB_OFFLINE)
                    return orig_fake_load(repo_id, **kw)

                fake_mlx_vlm.load = _spy_load_ok  # type: ignore[attr-defined]
                reset_local_vlm_cache()
                warmup_local_vlm()
                assert observed_warmup_env == ["0"], observed_warmup_env
                if observed_warmup_const:
                    assert observed_warmup_const == [False], observed_warmup_const
                assert os.environ.get("HF_HUB_OFFLINE") == "1"
                if hf_const_mod is not None and hasattr(hf_const_mod, "HF_HUB_OFFLINE"):
                    assert hf_const_mod.HF_HUB_OFFLINE is True

                def _spy_load_err(repo_id, **kw):
                    del repo_id, kw
                    observed_warmup_env.append(os.environ.get("HF_HUB_OFFLINE"))
                    raise RuntimeError("simulated warmup failure")

                fake_mlx_vlm.load = _spy_load_err  # type: ignore[attr-defined]
                reset_local_vlm_cache()
                try:
                    warmup_local_vlm()
                    raise AssertionError("Expected warmup_local_vlm to raise on load error")
                except RuntimeError:
                    pass
                assert observed_warmup_env == ["0", "0"]
                assert os.environ.get("HF_HUB_OFFLINE") == "1"
                if hf_const_mod is not None and hasattr(hf_const_mod, "HF_HUB_OFFLINE"):
                    assert hf_const_mod.HF_HUB_OFFLINE is True
            finally:
                fake_mlx_vlm.load = orig_fake_load  # type: ignore[attr-defined]
                if prev_hf_env is None:
                    os.environ.pop("HF_HUB_OFFLINE", None)
                else:
                    os.environ["HF_HUB_OFFLINE"] = prev_hf_env
                if hf_const_mod is not None and prev_hf_const is not None:
                    hf_const_mod.HF_HUB_OFFLINE = prev_hf_const  # type: ignore[attr-defined]

            # Restore real module references before running web/size-guide checks
            reset_local_vlm_cache()
            ai_inspector._is_local_vlm_cached = orig_vlm_cached_fn  # type: ignore[assignment]
            for mod_name, orig_mod in (
                ("mlx_vlm", orig_sys_mlx),
                ("mlx_vlm.prompt_utils", orig_sys_mlx_prompt),
                ("mlx_vlm.utils", orig_sys_mlx_utils),
            ):
                if orig_mod is ...:
                    sys.modules.pop(mod_name, None)
                else:
                    sys.modules[mod_name] = orig_mod

            # (d) Free _free_web_product_lookup enrichment without google_search (works even during cooldown)
            lyle_url = "https://www.lyleandscott.com/uk/harrington-jacket-navy"
            ddg_lyle_html = (
                "<html><body>"
                f'<div class="result"><a class="result__a" href="//duckduckgo.com/l/?uddg={quote_plus(lyle_url)}">'
                "Lyle &amp; Scott Harrington Jacket Navy</a>"
                '<a class="result__snippet">Shell: 100% Cotton Twill with signature tartan lining.</a></div>'
                "</body></html>"
            )
            lyle_prod_html = (
                "<html><head>"
                '<script type="application/ld+json">'
                '{"@context":"https://schema.org","@type":"Product",'
                '"name":"Lyle & Scott Harrington Jacket",'
                '"brand":{"@type":"Brand","name":"Lyle & Scott"},'
                '"description":"Classic navy Harrington jacket in 100% Cotton Twill.",'
                '"offers":{"@type":"Offer","price":"115.00","priceCurrency":"GBP"}}'
                "</script></head><body>"
                "<h1>Lyle &amp; Scott Harrington Jacket</h1>"
                "<p>Fabric composition: 100% Cotton Twill shell, Cotton Tartan lining.</p>"
                "</body></html>"
            )
            web_requests: list[str] = []

            def _lyle_web_handler(req: httpx.Request) -> httpx.Response:
                web_requests.append(str(req.url))
                if str(req.url).startswith(ai_inspector.DUCKDUCKGO_HTML_URL):
                    return httpx.Response(200, text=ddg_lyle_html)
                if str(req.url) == lyle_url:
                    return httpx.Response(200, text=lyle_prod_html)
                return httpx.Response(404)

            mock_web_http = httpx.Client(transport=httpx.MockTransport(_lyle_web_handler))
            try:
                res_web_enr = enrich_garment_from_details(
                    "Lyle & Scott",
                    "Harrington Jacket",
                    category="outerwear",
                    size_label="M",
                    api_key="fake-key",
                    client=skipped_spy,
                    http_client=mock_web_http,
                    use_local_vlm=False,
                    use_cache=True,
                )
                assert len(skipped_spy.calls) == 0, "Enrichment must respect cooldown and still succeed via free web scrape!"
                assert res_web_enr.grounded is True
                assert res_web_enr.cached is False
                assert res_web_enr.matched_url == lyle_url
                assert "100% Cotton" in res_web_enr.fabric_composition
                assert res_web_enr.size_guide is not None
                first_web_calls = len(web_requests)
                assert first_web_calls == 2

                # Repeat enrich runs fresh (0 product_enrichment_cache / web_lookup_cache hits)
                res_web_fresh = enrich_garment_from_details(
                    "Lyle & Scott",
                    "Harrington Jacket",
                    category="outerwear",
                    size_label="M",
                    api_key="fake-key",
                    client=skipped_spy,
                    http_client=mock_web_http,
                    use_local_vlm=False,
                    use_cache=True,
                )
                assert res_web_fresh.cached is False
                assert res_web_fresh.engine_badge == "🧭 Local FashionSigLIP"
                assert res_web_fresh.matched_url == lyle_url
                assert len(web_requests) == first_web_calls * 2
                if inspector_cache_db.is_file():
                    c_conn2 = sqlite3.connect(inspector_cache_db)
                    try:
                        tbls2 = {
                            r[0]
                            for r in c_conn2.execute(
                                "SELECT name FROM sqlite_master WHERE type='table'"
                            ).fetchall()
                        }
                    finally:
                        c_conn2.close()
                    assert "product_enrichment_cache" not in tbls2
                    assert "web_lookup_cache" not in tbls2
            finally:
                mock_web_http.close()

            # Reset cooldown before brand size guide + FastAPI endpoint checks
            reset_gemini_cooldown()

            # Brand-specific size guide resolution & fit_engine.py integration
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

            # Unknown brand lookup -> 1 pure Gemini JSON call (tools=None) then SQLite cache hit (0 API calls)
            barbour_spy = _UnknownBrandSizeGuideClient()
            g_barbour_1 = resolve_brand_size_guide(
                "Barbour", "outerwear", "M", allow_gemini=True, api_key="fake-key", client=barbour_spy
            )
            assert g_barbour_1 is not None
            assert len(barbour_spy.calls) == 1
            assert g_barbour_1.source == "gemini"
            assert g_barbour_1.chest_cm == (99.0, 104.0)
            g_barbour_2 = resolve_brand_size_guide(
                "Barbour", "outerwear", "M", allow_gemini=False, api_key=""
            )
            assert g_barbour_2 is not None
            assert g_barbour_2.source == "cache"
            assert g_barbour_2.chest_in == (39.0, 41.0)
            assert len(barbour_spy.calls) == 1
            c_sg = sqlite3.connect(inspector_cache_db)
            try:
                sg_tbls = {
                    r[0]
                    for r in c_sg.execute(
                        "SELECT name FROM sqlite_master WHERE type='table'"
                    ).fetchall()
                }
                sg_cnt = c_sg.execute("SELECT COUNT(*) FROM brand_size_guide_cache").fetchone()[0]
            finally:
                c_sg.close()
            assert sg_tbls == {"brand_size_guide_cache"}, sg_tbls
            assert sg_cnt >= 1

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
            reset_gemini_cooldown()
            _PureVisionSpy.init_count = 0
            _PureVisionSpy.instances.clear()
            real_genai.Client = _PureVisionSpy  # type: ignore[misc]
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

                    # 2) POST /api/inspect/image pure vision runs fresh on repeat uploads (no item cache)
                    api_img = _png_bytes((15, 25, 45), (200, 170, 60))
                    r_up1 = client.post(
                        "/api/inspect/image",
                        files={"file": ("jacket1.png", api_img, "image/png")},
                    )
                    assert r_up1.status_code == 200, r_up1.text
                    j_up1 = r_up1.json()
                    assert j_up1["cached"] is False
                    assert j_up1["grounded"] is False
                    assert j_up1["model_used"] == "gemini-3.5-flash-lite"
                    assert j_up1["engine_badge"] == "☁️ Gemini Flash (Free Tier)"
                    assert j_up1["size_guide"] is not None
                    assert _PureVisionSpy.init_count == 1
                    assert len(_PureVisionSpy.instances[-1].calls) == 1

                    r_up2 = client.post(
                        "/api/inspect/image",
                        files={"file": ("jacket2.png", api_img, "image/png")},
                    )
                    assert r_up2.status_code == 200, r_up2.text
                    j_up2 = r_up2.json()
                    assert j_up2["cached"] is False
                    assert j_up2["engine_badge"] == "☁️ Gemini Flash (Free Tier)"
                    assert j_up2["title"] == j_up1["title"]
                    assert _PureVisionSpy.init_count == 2

                    # 3) POST /api/wardrobe/upload persists size_guide, updates measurements & OOB fit panel
                    real_genai.Client = orig_client_cls  # type: ignore[misc]
                    with Session(app.state.engine) as s:
                        for old_ow in s.scalars(
                            select(WardrobeItem).where(WardrobeItem.category == "outerwear")
                        ).all():
                            s.delete(old_ow)
                        s.commit()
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
        reset_gemini_cooldown()
        reset_local_vlm_cache()
        reset_gemini_model_cache(clear_disk=True)
        ai_inspector._is_local_vlm_cached = orig_vlm_cached_fn  # type: ignore[assignment]
        for mod_name, orig_mod in (
            ("mlx_vlm", orig_sys_mlx),
            ("mlx_vlm.prompt_utils", orig_sys_mlx_prompt),
            ("mlx_vlm.utils", orig_sys_mlx_utils),
        ):
            if orig_mod is ...:
                sys.modules.pop(mod_name, None)
            else:
                sys.modules[mod_name] = orig_mod
        ai_inspector.GEMINI_MODEL_CACHE_PATH = orig_cache_path
        ai_inspector.INSPECTOR_CACHE_PATH = orig_inspector_cache
        ai_inspector.LOCAL_VLM_AUTO_DOWNLOAD = orig_vlm_auto
        real_genai.Client = orig_client_cls  # type: ignore[misc]
        if prev_model_env is not None:
            os.environ["GEMINI_MODEL"] = prev_model_env
        else:
            os.environ.pop("GEMINI_MODEL", None)
        if prev_key is not None:
            os.environ["GEMINI_API_KEY"] = prev_key
        else:
            os.environ.pop("GEMINI_API_KEY", None)

    return "3-Tier Hybrid AI (Fresh Pure Gemini+Cooldown, Mocked MLX VLM, Free Web Lookup & Brand Size Guides) OK"


# ------------------------------------------------------------------ Check 10
@check("No item/image/URL/web-lookup caching (fresh execution, legacy table drop migration, brand_size_guide_cache preserved)")
def _():
    from urllib.parse import quote_plus
    import google.genai as real_genai
    from app.fit_engine import BrandSizeGuide, normalize_size_guide_cache_key

    orig_client_cls = real_genai.Client
    orig_cache_path = ai_inspector.GEMINI_MODEL_CACHE_PATH
    orig_inspector_cache = ai_inspector.INSPECTOR_CACHE_PATH
    orig_vlm_auto = ai_inspector.LOCAL_VLM_AUTO_DOWNLOAD
    orig_vlm_cached_fn = ai_inspector._is_local_vlm_cached
    orig_ingest_url_fn = main_mod.ingest_single_product_url
    orig_make_client = ai_inspector._make_enrichment_http_client
    prev_model_env = os.environ.pop("GEMINI_MODEL", None)
    prev_key = os.environ.pop("GEMINI_API_KEY", None)

    class _VersionedGeminiSpy:
        version_seq: list[str] = []
        calls: list[dict] = []

        def __init__(self, *, api_key=None, http_options=None, **kwargs):
            del api_key, http_options, kwargs
            self.models = SimpleNamespace(generate_content=self._generate_content)

        def _generate_content(self, *, model, contents, config):
            del contents, config
            idx = len(type(self).calls)
            label = (
                type(self).version_seq[idx]
                if idx < len(type(self).version_seq)
                else f"V{idx + 1}"
            )
            type(self).calls.append({"model": model, "label": label})
            return SimpleNamespace(
                text=json.dumps(
                    {
                        "title": f"{label} Merino Quarter-Zip",
                        "brand": "Reiss",
                        "sub_range": None,
                        "category": "knitwear_top",
                        "estimated_size": "M",
                        "fabric_composition": "100% Merino Wool",
                        "fabric_summary": "100% Extra-fine Merino Wool",
                        "description": f"{label} fine merino knit.",
                        "title_confidence": 92,
                        "brand_confidence": 90,
                        "category_confidence": 94,
                        "size_confidence": 85,
                        "fabric_confidence": 90,
                        "reasoning_notes": f"Fresh cloud inspection {label}.",
                    }
                )
            )

        def close(self):
            return None

    def _seed_legacy_cache_tables(db_path: Path) -> None:
        barbour_guide = BrandSizeGuide(
            brand="Barbour",
            category="outerwear",
            size_label="M",
            canonical_size="M",
            chest_cm=(99.0, 104.0),
            chest_in=(39.0, 41.0),
            measurement_basis="body",
            source="gemini",
            notes="Preserved Barbour size guide.",
        )
        c_seed = sqlite3.connect(db_path)
        try:
            c_seed.execute(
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
            c_seed.execute(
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
            c_seed.execute(
                """
                CREATE TABLE IF NOT EXISTS web_lookup_cache (
                    brand_norm TEXT NOT NULL,
                    title_norm TEXT NOT NULL,
                    lookup_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (brand_norm, title_norm)
                )
                """
            )
            c_seed.execute(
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
            c_seed.execute(
                "INSERT OR REPLACE INTO image_inspection_cache VALUES ('abc', '{}', 'gemini', 'm', '2026-11-19T00:00:00Z')"
            )
            c_seed.execute(
                "INSERT OR REPLACE INTO product_enrichment_cache VALUES ('reiss', 'jumper', '{}', 'gemini', 'm', '2026-11-19T00:00:00Z')"
            )
            c_seed.execute(
                "INSERT OR REPLACE INTO web_lookup_cache VALUES ('reiss', 'jumper', '{}', '2026-11-19T00:00:00Z')"
            )
            b_k, c_k, s_k = normalize_size_guide_cache_key("Barbour", "outerwear", "M")
            c_seed.execute(
                "INSERT OR REPLACE INTO brand_size_guide_cache VALUES (?, ?, ?, ?, 'gemini', '2026-11-19T00:00:00Z')",
                (b_k, c_k, s_k, barbour_guide.model_dump_json()),
            )
            c_seed.commit()
        finally:
            c_seed.close()

    try:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            cache_db = td_path / "inspector_cache.sqlite"
            ai_inspector.GEMINI_MODEL_CACHE_PATH = td_path / ".gemini_model_cache.json"
            ai_inspector.INSPECTOR_CACHE_PATH = cache_db
            ai_inspector.LOCAL_VLM_AUTO_DOWNLOAD = False
            ai_inspector._is_local_vlm_cached = lambda *a, **kw: False  # type: ignore[assignment]
            reset_gemini_cooldown()
            reset_local_vlm_cache()
            reset_gemini_model_cache(clear_disk=True)
            reset_inspector_cache()

            # (1) Legacy table drop migration preserves brand_size_guide_cache
            _seed_legacy_cache_tables(cache_db)
            migrated_cache = InspectorCache(cache_db)
            c_after = sqlite3.connect(cache_db)
            try:
                tables = {
                    r[0]
                    for r in c_after.execute(
                        "SELECT name FROM sqlite_master WHERE type='table'"
                    ).fetchall()
                }
            finally:
                c_after.close()
            assert tables == {"brand_size_guide_cache"}, tables
            preserved = migrated_cache.get_size_guide("Barbour", "outerwear", "M")
            assert preserved is not None
            assert preserved.chest_cm == (99.0, 104.0)
            for removed_attr in (
                "get_image_result",
                "set_image_result",
                "get_enrichment_result",
                "set_enrichment_result",
                "get_web_lookup",
                "set_web_lookup",
            ):
                assert not hasattr(migrated_cache, removed_attr), removed_attr

            # (2) compute_engine_badge & frontend never emit ⚡ Cached
            assert compute_engine_badge("gemini", cached=True) == "☁️ Gemini Flash (Free Tier)"
            assert compute_engine_badge("local_vlm", cached=True) == "🖥️ Local M3 VLM (Qwen2.5-VL-3B)"
            assert compute_engine_badge("local_fallback", cached=True) == "🧭 Local FashionSigLIP"
            ai_src = (ROOT / "app" / "ai_inspector.py").read_text(encoding="utf-8")
            autofill_js = (
                ROOT / "app" / "templates" / "partials" / "ai_autofill_script.html"
            ).read_text(encoding="utf-8")
            assert "⚡ Cached" not in ai_src
            assert "⚡ Cached" not in autofill_js
            assert "bypass_cache" not in autofill_js

            # (3) Direct inspect_garment_image, inspect_garment_url, _free_web_product_lookup, enrich_garment_from_details always run fresh
            img_refresh = _png_bytes((15, 25, 45), (200, 175, 70))
            _VersionedGeminiSpy.calls.clear()
            _VersionedGeminiSpy.version_seq = ["IMG_V1", "IMG_V2", "IMG_V3"]
            vspy = _VersionedGeminiSpy()

            r_img_1 = inspect_garment_image(
                img_refresh,
                "half_zip.png",
                api_key="fake-key",
                client=vspy,
                use_local_vlm=False,
            )
            r_img_2 = inspect_garment_image(
                img_refresh,
                "half_zip.png",
                api_key="fake-key",
                client=vspy,
                use_local_vlm=False,
            )
            r_img_3 = inspect_garment_image(
                img_refresh,
                "half_zip.png",
                api_key="fake-key",
                client=vspy,
                use_local_vlm=False,
                bypass_cache=True,
            )
            assert [r_img_1.title, r_img_2.title, r_img_3.title] == [
                "IMG_V1 Merino Quarter-Zip",
                "IMG_V2 Merino Quarter-Zip",
                "IMG_V3 Merino Quarter-Zip",
            ]
            assert all(r.cached is False for r in (r_img_1, r_img_2, r_img_3))
            assert all(r.engine_badge == "☁️ Gemini Flash (Free Tier)" for r in (r_img_1, r_img_2, r_img_3))
            assert len(_VersionedGeminiSpy.calls) == 3

            _VersionedGeminiSpy.calls.clear()
            _VersionedGeminiSpy.version_seq = ["URL_V1", "URL_V2", "URL_V3"]
            clean_url = "https://www.reiss.com/style/su123456/merino-quarter-zip"
            r_url_1 = inspect_garment_url(
                clean_url, api_key="fake-key", fetch_page=False, client=vspy
            )
            r_url_2 = inspect_garment_url(
                clean_url, api_key="fake-key", fetch_page=False, client=vspy
            )
            r_url_3 = inspect_garment_url(
                clean_url, api_key="fake-key", fetch_page=False, client=vspy, bypass_cache=True
            )
            assert [r_url_1.title, r_url_2.title, r_url_3.title] == [
                "URL_V1 Merino Quarter-Zip",
                "URL_V2 Merino Quarter-Zip",
                "URL_V3 Merino Quarter-Zip",
            ]
            assert all(r.cached is False for r in (r_url_1, r_url_2, r_url_3))
            assert len(_VersionedGeminiSpy.calls) == 3

            reiss_url = "https://www.reiss.com/style/su123456/merino-quarter-zip"
            ddg_reiss_html = (
                "<html><body>"
                f'<div class="result"><a class="result__a" href="//duckduckgo.com/l/?uddg={quote_plus(reiss_url)}">'
                "Reiss Merino Quarter-Zip</a>"
                '<a class="result__snippet">100% Extra-fine Merino Wool knitwear.</a></div>'
                "</body></html>"
            )
            reiss_prod_html = (
                "<html><head>"
                '<script type="application/ld+json">'
                '{"@context":"https://schema.org","@type":"Product",'
                '"name":"Reiss Merino Quarter-Zip",'
                '"brand":{"@type":"Brand","name":"Reiss"},'
                '"description":"Fine gauge 100% Merino Wool quarter-zip jumper.",'
                '"offers":{"@type":"Offer","price":"118.00","priceCurrency":"GBP"}}'
                "</script></head><body>"
                "<h1>Reiss Merino Quarter-Zip</h1>"
                "<p>Composition: 100% Merino Wool.</p>"
                "</body></html>"
            )
            http_hits: list[str] = []

            def _fresh_http_handler(req: httpx.Request) -> httpx.Response:
                u = str(req.url)
                http_hits.append(u)
                if u.startswith(ai_inspector.DUCKDUCKGO_HTML_URL):
                    return httpx.Response(200, text=ddg_reiss_html)
                if u == reiss_url:
                    return httpx.Response(200, text=reiss_prod_html)
                return httpx.Response(404)

            def _mock_enrich_client(*, timeout: float = 5.0, accept: str = "text/html,application/xhtml+xml"):
                return httpx.Client(
                    headers={"User-Agent": ai_inspector.USER_AGENT, "Accept": accept},
                    timeout=httpx.Timeout(timeout),
                    follow_redirects=True,
                    transport=httpx.MockTransport(_fresh_http_handler),
                )

            ai_inspector._make_enrichment_http_client = _mock_enrich_client  # type: ignore[assignment]
            with _mock_enrich_client() as direct_http:
                w_a = _free_web_product_lookup("Reiss", "Merino Quarter-Zip", http_client=direct_http)
                w_b = _free_web_product_lookup("Reiss", "Merino Quarter-Zip", http_client=direct_http)
                assert w_a is not None and w_b is not None
                assert len(http_hits) == 4

                _VersionedGeminiSpy.calls.clear()
                _VersionedGeminiSpy.version_seq = ["ENR_V1", "ENR_V2"]
                e1 = enrich_garment_from_details(
                    "Reiss",
                    "Merino Quarter-Zip",
                    category="knitwear_top",
                    api_key="fake-key",
                    client=vspy,
                    http_client=direct_http,
                    use_local_vlm=False,
                )
                e2 = enrich_garment_from_details(
                    "Reiss",
                    "Merino Quarter-Zip",
                    category="knitwear_top",
                    api_key="fake-key",
                    client=vspy,
                    http_client=direct_http,
                    use_local_vlm=False,
                    bypass_cache=True,
                )
                assert e1.cached is False and e2.cached is False
                assert len(_VersionedGeminiSpy.calls) == 2
                assert len(http_hits) == 8

            # (4) FastAPI lifespan startup drops seeded legacy tables while preserving brand_size_guide_cache,
            #     and repeated /api/inspect/{image,url,enrich} calls all execute fresh
            _seed_legacy_cache_tables(cache_db)
            ws_paths = _copy_workspace_to_temp(td_path / "ws")
            os.environ["GEMINI_API_KEY"] = "fake-key"
            reset_gemini_cooldown()
            _VersionedGeminiSpy.calls.clear()
            _VersionedGeminiSpy.version_seq = [
                "API_IMG_V1",
                "API_IMG_V2",
                "API_IMG_V3",
                "API_URL_V1",
                "API_URL_V2",
                "API_URL_V3",
                "API_ENR_V1",
                "API_ENR_V2",
            ]
            real_genai.Client = _VersionedGeminiSpy  # type: ignore[misc]

            async def _mock_ingest_url(*args, **kwargs):
                del args, kwargs
                return None

            main_mod.ingest_single_product_url = _mock_ingest_url  # type: ignore[assignment]
            with _ScopedAppWorkspace(ws_paths):
                with TestClient(app) as client:
                    c_startup = sqlite3.connect(cache_db)
                    try:
                        startup_tables = {
                            r[0]
                            for r in c_startup.execute(
                                "SELECT name FROM sqlite_master WHERE type='table'"
                            ).fetchall()
                        }
                    finally:
                        c_startup.close()
                    assert startup_tables == {"brand_size_guide_cache"}, startup_tables
                    assert resolve_brand_size_guide("Barbour", "outerwear", "M", allow_gemini=False) is not None

                    api_img_bytes = _png_bytes((24, 42, 74), (225, 220, 210))
                    ri1 = client.post(
                        "/api/inspect/image",
                        files={"file": ("knit.png", api_img_bytes, "image/png")},
                    )
                    ri2 = client.post(
                        "/api/inspect/image",
                        files={"file": ("knit.png", api_img_bytes, "image/png")},
                    )
                    ri3 = client.post(
                        "/api/inspect/image",
                        data={"bypass_cache": "true"},
                        files={"file": ("knit.png", api_img_bytes, "image/png")},
                    )
                    assert all(r.status_code == 200 for r in (ri1, ri2, ri3))
                    assert [r.json()["title"] for r in (ri1, ri2, ri3)] == [
                        "API_IMG_V1 Merino Quarter-Zip",
                        "API_IMG_V2 Merino Quarter-Zip",
                        "API_IMG_V3 Merino Quarter-Zip",
                    ]
                    assert all(r.json()["cached"] is False for r in (ri1, ri2, ri3))
                    assert all(r.json()["engine_badge"] == "☁️ Gemini Flash (Free Tier)" for r in (ri1, ri2, ri3))

                    api_url = "https://www.reiss.com/style/su999999/cashmere-knit"
                    ru1 = client.post("/api/inspect/url", data={"url": api_url})
                    ru2 = client.post("/api/inspect/url", data={"url": api_url})
                    ru3 = client.post(
                        "/api/inspect/url",
                        json={"url": api_url, "bypass_cache": True},
                    )
                    assert all(r.status_code == 200 for r in (ru1, ru2, ru3))
                    assert [r.json()["title"] for r in (ru1, ru2, ru3)] == [
                        "API_URL_V1 Merino Quarter-Zip",
                        "API_URL_V2 Merino Quarter-Zip",
                        "API_URL_V3 Merino Quarter-Zip",
                    ]
                    assert all(r.json()["cached"] is False for r in (ru1, ru2, ru3))

                    http_hits.clear()
                    re1 = client.post(
                        "/api/inspect/enrich",
                        data={"brand": "Reiss", "title": "Merino Quarter-Zip", "category": "knitwear_top"},
                    )
                    re2 = client.post(
                        "/api/inspect/enrich",
                        data={
                            "brand": "Reiss",
                            "title": "Merino Quarter-Zip",
                            "category": "knitwear_top",
                            "bypass_cache": "true",
                        },
                    )
                    assert re1.status_code == 200 and re2.status_code == 200
                    assert re1.json()["cached"] is False and re2.json()["cached"] is False
                    assert len(http_hits) == 4
                    assert len(_VersionedGeminiSpy.calls) == 8

                    sg_api = client.get(
                        "/api/size-guide",
                        params={"brand": "Barbour", "category": "outerwear", "size_label": "M"},
                    )
                    assert sg_api.status_code == 200
                    assert sg_api.json()["resolved"] is True

                    c_final = sqlite3.connect(cache_db)
                    try:
                        final_tables = {
                            r[0]
                            for r in c_final.execute(
                                "SELECT name FROM sqlite_master WHERE type='table'"
                            ).fetchall()
                        }
                    finally:
                        c_final.close()
                    assert final_tables == {"brand_size_guide_cache"}, final_tables
    finally:
        reset_gemini_cooldown()
        reset_local_vlm_cache()
        reset_gemini_model_cache(clear_disk=True)
        ai_inspector._make_enrichment_http_client = orig_make_client  # type: ignore[assignment]
        ai_inspector._is_local_vlm_cached = orig_vlm_cached_fn  # type: ignore[assignment]
        main_mod.ingest_single_product_url = orig_ingest_url_fn  # type: ignore[assignment]
        ai_inspector.GEMINI_MODEL_CACHE_PATH = orig_cache_path
        ai_inspector.INSPECTOR_CACHE_PATH = orig_inspector_cache
        ai_inspector.LOCAL_VLM_AUTO_DOWNLOAD = orig_vlm_auto
        real_genai.Client = orig_client_cls  # type: ignore[misc]
        if prev_model_env is not None:
            os.environ["GEMINI_MODEL"] = prev_model_env
        else:
            os.environ.pop("GEMINI_MODEL", None)
        if prev_key is not None:
            os.environ["GEMINI_API_KEY"] = prev_key
        else:
            os.environ.pop("GEMINI_API_KEY", None)

    return "No item/image/URL/web-lookup caching (fresh execution, legacy drop migration, brand_size_guide_cache preserved) OK"


# ------------------------------------------------------------------ Check 11
@check("Deterministic sweatshirt vs. knitwear fabric reconciliation (Gemini & Local VLM)")
def _():
    import types as py_types
    import google.genai as real_genai

    # (a) Direct unit assertions for _reconcile_category_with_fabric
    assert (
        _reconcile_category_with_fabric(
            "knitwear_top",
            "100% Cotton loopback jersey",
            "Smooth half-zip top with ribbed cuffs",
            "Navy Quarter-Zip Top",
        )
        == "hoodie_sweatshirt"
    )
    assert (
        _reconcile_category_with_fabric(
            "shirts",
            "100% Cotton loopback jersey",
            "",
            "Crewneck Top",
        )
        == "hoodie_sweatshirt"
    )
    for phrase in (
        "100% Cotton loopback jersey knit",
        "80% Cotton, 20% Polyester French Terry",
        "Heavyweight sweatshirt cotton",
        "Brushed cotton-blend fleece",
        "Soft cotton jersey",
    ):
        assert (
            _reconcile_category_with_fabric("knitwear_top", phrase, "ribbed cuffs", "Navy Half-Zip")
            == "hoodie_sweatshirt"
        ), phrase
        assert (
            _reconcile_category_with_fabric("shirts", phrase, "", "Navy Half-Zip")
            == "hoodie_sweatshirt"
        ), phrase

    # Knit-yarn exclusions preserve knitwear_top
    for knit_phrase, notes in (
        ("100% Merino Wool", "Fine-gauge knitted jumper"),
        ("100% Cotton knitted yarn", "Sweatshirt-style neckline"),
        ("80% Lambswool, 20% Nylon", "Fleece-lined collar knit"),
        ("100% Cashmere", "Soft sweater"),
        ("Cotton rib-knit", "Structured cotton jersey feel"),
        ("Heavy cable knit wool", ""),
        ("Chunky wool yarn", ""),
    ):
        assert (
            _reconcile_category_with_fabric("knitwear_top", knit_phrase, notes, "Navy Jumper")
            == "knitwear_top"
        ), (knit_phrase, notes)

    # Unrelated categories stay unchanged even if fabric mentions fleece or loopback
    assert (
        _reconcile_category_with_fabric("outerwear", "Brushed fleece", "Fleece zip jacket", "Fleece Jacket")
        == "outerwear"
    )
    assert (
        _reconcile_category_with_fabric("track_pants", "100% Cotton loopback jersey", "", "Loopback Joggers")
        == "track_pants"
    )

    # (b) End-to-end Gemini & Local MLX VLM payload normalization
    orig_client_cls = real_genai.Client
    orig_cache_path = ai_inspector.GEMINI_MODEL_CACHE_PATH
    orig_inspector_cache = ai_inspector.INSPECTOR_CACHE_PATH
    orig_vlm_auto = ai_inspector.LOCAL_VLM_AUTO_DOWNLOAD
    orig_vlm_cached_fn = ai_inspector._is_local_vlm_cached
    orig_sys_mlx = sys.modules.get("mlx_vlm", ...)
    orig_sys_mlx_prompt = sys.modules.get("mlx_vlm.prompt_utils", ...)
    orig_sys_mlx_utils = sys.modules.get("mlx_vlm.utils", ...)
    prev_model_env = os.environ.pop("GEMINI_MODEL", None)

    class _LoopbackGeminiClient:
        def __init__(self, payload: dict):
            self.payload = payload
            self.models = SimpleNamespace(generate_content=self._generate_content)

        def _generate_content(self, *, model, contents, config):
            del model, contents, config
            return SimpleNamespace(text=json.dumps(self.payload))

    img_bytes = _png_bytes((24, 38, 72), (220, 220, 220))
    try:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            ai_inspector.GEMINI_MODEL_CACHE_PATH = td_path / ".gemini_model_cache.json"
            ai_inspector.INSPECTOR_CACHE_PATH = td_path / "inspector_cache.sqlite"
            ai_inspector.LOCAL_VLM_AUTO_DOWNLOAD = False
            reset_gemini_cooldown()
            reset_gemini_model_cache(clear_disk=True)

            loopback_payload = {
                "title": "Navy Half-Zip Top",
                "brand": "Generic",
                "sub_range": None,
                "category": "knitwear_top",
                "estimated_size": "M",
                "fabric_composition": "100% Cotton loopback jersey",
                "fabric_summary": "100% Cotton loopback jersey",
                "description": "Smooth cotton loopback jersey half-zip top with ribbed cuffs.",
                "title_confidence": 88,
                "brand_confidence": 80,
                "category_confidence": 82,
                "size_confidence": 75,
                "fabric_confidence": 86,
                "reasoning_notes": "Smooth loopback cotton jersey face with half-zip collar.",
            }
            res_gem_loopback = inspect_garment_image(
                img_bytes,
                "navy_halfzip.png",
                api_key="fake-key",
                client=_LoopbackGeminiClient(loopback_payload),
                use_cache=False,
                use_local_vlm=False,
            )
            assert res_gem_loopback.source == "gemini"
            assert res_gem_loopback.category == "hoodie_sweatshirt", res_gem_loopback

            merino_payload = {
                "title": "Navy Merino Half-Zip Jumper",
                "brand": "Generic",
                "sub_range": None,
                "category": "knitwear_top",
                "estimated_size": "M",
                "fabric_composition": "100% Merino Wool",
                "fabric_summary": "100% Merino Wool fine-gauge knit",
                "description": "Fine-gauge merino wool knitted half-zip jumper.",
                "title_confidence": 90,
                "brand_confidence": 80,
                "category_confidence": 92,
                "size_confidence": 75,
                "fabric_confidence": 89,
                "reasoning_notes": "Visible knitted merino yarn texture.",
            }
            res_gem_merino = inspect_garment_image(
                img_bytes,
                "navy_merino.png",
                api_key="fake-key",
                client=_LoopbackGeminiClient(merino_payload),
                use_cache=False,
                use_local_vlm=False,
            )
            assert res_gem_merino.source == "gemini"
            assert res_gem_merino.category == "knitwear_top", res_gem_merino

            # Local MLX VLM returning knitwear_top + "100% Cotton loopback jersey" is reconciled to hoodie_sweatshirt
            fake_mlx_vlm = py_types.ModuleType("mlx_vlm")
            fake_mlx_prompt = py_types.ModuleType("mlx_vlm.prompt_utils")
            fake_mlx_utils = py_types.ModuleType("mlx_vlm.utils")
            fake_mlx_vlm.load = lambda repo_id, **kw: (SimpleNamespace(repo=repo_id), SimpleNamespace(tok="proc"))  # type: ignore[attr-defined]
            fake_mlx_utils.load_config = lambda repo_id, **kw: {"model_type": "qwen2_5_vl"}  # type: ignore[attr-defined]
            fake_mlx_prompt.apply_chat_template = (  # type: ignore[attr-defined]
                lambda processor, config, prompt, num_images=1, **kw: prompt
            )
            fake_mlx_vlm.generate = lambda *a, **kw: SimpleNamespace(text=json.dumps(loopback_payload))  # type: ignore[attr-defined]
            sys.modules["mlx_vlm"] = fake_mlx_vlm
            sys.modules["mlx_vlm.prompt_utils"] = fake_mlx_prompt
            sys.modules["mlx_vlm.utils"] = fake_mlx_utils
            ai_inspector._is_local_vlm_cached = lambda *a, **kw: True  # type: ignore[assignment]
            reset_local_vlm_cache()

            res_vlm_loopback = _inspect_with_local_mlx_vlm(img_bytes, "navy_halfzip.png")
            assert res_vlm_loopback is not None
            assert res_vlm_loopback.source == "local_vlm"
            assert res_vlm_loopback.category == "hoodie_sweatshirt", res_vlm_loopback

            # Also verify URL inspection & enrichment payload reconciliation
            res_url_loopback = inspect_garment_url(
                "https://example.com/product/navy-loopback-half-zip",
                api_key="fake-key",
                fetch_page=False,
                client=_LoopbackGeminiClient(loopback_payload),
                use_cache=False,
            )
            assert res_url_loopback.category == "hoodie_sweatshirt", res_url_loopback

            res_enrich_loopback = enrich_garment_from_details(
                "Generic",
                "Navy Half-Zip Top",
                category="knitwear_top",
                api_key="fake-key",
                client=_LoopbackGeminiClient(loopback_payload),
                allow_web_lookup=False,
                use_cache=False,
                use_local_vlm=False,
            )
            assert res_enrich_loopback.category == "hoodie_sweatshirt", res_enrich_loopback
    finally:
        reset_gemini_cooldown()
        reset_local_vlm_cache()
        reset_gemini_model_cache(clear_disk=True)
        ai_inspector._is_local_vlm_cached = orig_vlm_cached_fn  # type: ignore[assignment]
        for mod_name, orig_mod in (
            ("mlx_vlm", orig_sys_mlx),
            ("mlx_vlm.prompt_utils", orig_sys_mlx_prompt),
            ("mlx_vlm.utils", orig_sys_mlx_utils),
        ):
            if orig_mod is ...:
                sys.modules.pop(mod_name, None)
            else:
                sys.modules[mod_name] = orig_mod
        ai_inspector.GEMINI_MODEL_CACHE_PATH = orig_cache_path
        ai_inspector.INSPECTOR_CACHE_PATH = orig_inspector_cache
        ai_inspector.LOCAL_VLM_AUTO_DOWNLOAD = orig_vlm_auto
        real_genai.Client = orig_client_cls  # type: ignore[misc]
        if prev_model_env is not None:
            os.environ["GEMINI_MODEL"] = prev_model_env
        else:
            os.environ.pop("GEMINI_MODEL", None)

    return "Sweatshirt vs. knitwear fabric reconciliation (Gemini & Local VLM) OK"


# ------------------------------------------------------------------ Check 12
@check("Subtle brand emblem prompt & image-grounded visual candidate ranking in POST /api/inspect/enrich")
def _():
    from urllib.parse import quote_plus
    import google.genai as real_genai

    # 1) Prompt explicitly mentions non-text brand marks without brand/sub-range example leakage
    prompt_low = ai_inspector._IMAGE_PROMPT.lower()
    for expected_cue in (
        "tongue",
        "heel tab",
        "chest crest",
        "zipper pull",
        "stitching",
        "sub-brand",
    ):
        assert expected_cue in prompt_low, f"Missing subtle brand cue '{expected_cue}' in _IMAGE_PROMPT"
    for forbidden_brand in ("decathlon", "kipsta", "crew clothing", "hollister", "uniqlo", "reiss"):
        assert forbidden_brand not in prompt_low, f"Unexpected brand example in _IMAGE_PROMPT: {forbidden_brand}"

    # Parent brand + sub-brand text/domain mapping (e.g. Decathlon / Kipsta)
    det_b, det_sub, det_conf = ai_inspector._detect_brand_and_subrange(
        "Decathlon Kipsta Eskudo Futsal Shoes"
    )
    assert det_b == "Decathlon" and det_sub == "Kipsta" and det_conf >= 75, (det_b, det_sub, det_conf)
    assert ai_inspector.ENRICH_CANDIDATE_IMAGE_TIMEOUT_SECONDS == 3.0

    # Prepare distinct shoe query image, slightly recompressed shoe thumbnail, and unrelated decoy image
    shoe_src = ROOT / "data" / "anchor_images" / "anchor_05_asics_gel_resolution_x.png"
    decoy_src = ROOT / "data" / "anchor_images" / "anchor_01_crew_clothing_striped_half_zip.png"
    if shoe_src.is_file() and decoy_src.is_file():
        query_shoe_bytes = shoe_src.read_bytes()
        with Image.open(BytesIO(query_shoe_bytes)) as im:
            rgb_shoe = im.convert("RGB")
            rgb_shoe.thumbnail((384, 384))
            buf_match = BytesIO()
            rgb_shoe.save(buf_match, format="JPEG", quality=78)
            cand_match_img_bytes = buf_match.getvalue()
        with Image.open(decoy_src) as im_dec:
            rgb_dec = im_dec.convert("RGB")
            rgb_dec.thumbnail((384, 384))
            buf_dec = BytesIO()
            rgb_dec.save(buf_dec, format="JPEG", quality=78)
            cand_decoy_img_bytes = buf_dec.getvalue()
    else:
        query_shoe_bytes = _png_bytes((240, 240, 240), (30, 90, 200))
        cand_match_img_bytes = _png_bytes((235, 235, 235), (32, 92, 198))
        cand_decoy_img_bytes = _png_bytes((18, 22, 24), (160, 40, 40))

    decoy_url = "https://www.decathlon.co.uk/p/essential-canvas-plimsolls"
    match_url = "https://www.decathlon.co.uk/p/kipsta-ginka-pro-futsal-shoes"
    timeout_url = "https://www.decathlon.co.uk/p/agility-100-indoor-trainers"

    decoy_img_url = "https://cdn.decathlon.co.uk/images/decoy-canvas-shoe.jpg"
    match_img_url = "https://cdn.decathlon.co.uk/images/kipsta-ginka-pro.jpg"
    timeout_img_url = "https://cdn.decathlon.co.uk/images/slow-agility-100.jpg"

    ddg_html = (
        "<html><body>"
        f'<div class="result"><a class="result__a" href="//duckduckgo.com/l/?uddg={quote_plus(decoy_url)}">'
        "Decathlon Essential Canvas Plimsolls</a>"
        '<a class="result__snippet">Lightweight canvas everyday trainers.</a></div>'
        f'<div class="result"><a class="result__a" href="//duckduckgo.com/l/?uddg={quote_plus(match_url)}">'
        "Decathlon Kipsta Ginka Pro Futsal Shoes</a>"
        '<a class="result__snippet">Low-profile court futsal shoes with polyurethane upper and natural rubber outsole.</a></div>'
        f'<div class="result"><a class="result__a" href="//duckduckgo.com/l/?uddg={quote_plus(timeout_url)}">'
        "Decathlon Agility 100 Indoor Trainers</a>"
        '<a class="result__snippet">Entry-level indoor trainers.</a></div>'
        "</body></html>"
    )
    decoy_page_html = (
        "<html><head>"
        "<title>Decathlon Essential Canvas Plimsolls</title>"
        f'<meta property="og:image" content="{decoy_img_url}" />'
        '<script type="application/ld+json">'
        '{"@context":"https://schema.org","@type":"Product",'
        '"name":"Decathlon Essential Canvas Plimsolls",'
        '"brand":{"@type":"Brand","name":"Decathlon"},'
        '"description":"Casual canvas plimsoll trainers in 100% Cotton Canvas with rubber sole.",'
        '"offers":{"@type":"Offer","price":"19.99","priceCurrency":"GBP"}}'
        "</script></head><body>"
        "<p>Material composition: 100% Cotton Canvas upper, Vulcanized Rubber outsole.</p>"
        "</body></html>"
    )
    match_page_html = (
        "<html><head>"
        "<title>Decathlon Kipsta Ginka Pro Futsal Shoes</title>"
        f'<meta property="og:image" content="{match_img_url}" />'
        '<meta property="og:description" content="Flexible futsal shoes with leather-feel polyurethane upper and natural rubber outsole." />'
        "</head><body>"
        "<h1>Decathlon Kipsta Ginka Pro Futsal Shoes</h1>"
        "<p>Upper: 70% Polyurethane, 30% Polyester mesh; Outsole: 100% Natural Rubber.</p>"
        "</body></html>"
    )
    timeout_page_html = (
        "<html><head>"
        "<title>Decathlon Agility 100 Indoor Trainers</title>"
        f'<meta property="og:image" content="{timeout_img_url}" />'
        "</head><body>"
        "<h1>Decathlon Agility 100 Indoor Trainers</h1>"
        "<p>Upper: 100% Synthetic Polyurethane; Outsole: 100% Rubber.</p>"
        "</body></html>"
    )

    seen_timeouts: list[tuple[str, object]] = []
    seen_urls: list[str] = []

    def _enrichment_transport(request: httpx.Request) -> httpx.Response:
        url_str = str(request.url)
        seen_urls.append(url_str)
        timeout_ext = request.extensions.get("timeout")
        if url_str in (decoy_img_url, match_img_url, timeout_img_url):
            seen_timeouts.append((url_str, timeout_ext))
        if url_str.startswith(ai_inspector.DUCKDUCKGO_HTML_URL):
            return httpx.Response(200, text=ddg_html)
        if url_str == decoy_url:
            return httpx.Response(200, text=decoy_page_html)
        if url_str == match_url:
            return httpx.Response(200, text=match_page_html)
        if url_str == timeout_url:
            return httpx.Response(200, text=timeout_page_html)
        if url_str == decoy_img_url:
            return httpx.Response(200, content=cand_decoy_img_bytes, headers={"content-type": "image/jpeg"})
        if url_str == match_img_url:
            return httpx.Response(200, content=cand_match_img_bytes, headers={"content-type": "image/jpeg"})
        if url_str == timeout_img_url:
            raise httpx.ReadTimeout("Simulated >3s thumbnail timeout", request=request)
        return httpx.Response(404, text="Not found")

    orig_make_client = ai_inspector._make_enrichment_http_client
    orig_client_cls = real_genai.Client
    orig_cache_path = ai_inspector.GEMINI_MODEL_CACHE_PATH
    orig_inspector_cache = ai_inspector.INSPECTOR_CACHE_PATH
    orig_vlm_auto = ai_inspector.LOCAL_VLM_AUTO_DOWNLOAD
    orig_vlm_cached_fn = ai_inspector._is_local_vlm_cached
    prev_model_env = os.environ.pop("GEMINI_MODEL", None)
    prev_key = os.environ.pop("GEMINI_API_KEY", None)

    class _VisualEnrichGeminiSpy:
        calls: list[dict] = []

        def __init__(self, *, api_key=None, http_options=None, **kwargs):
            del api_key, http_options, kwargs
            self.models = SimpleNamespace(generate_content=self._generate_content)

        def _generate_content(self, *, model, contents, config):
            del config
            type(self).calls.append({"model": model, "contents": list(contents)})
            return SimpleNamespace(
                text=json.dumps(
                    {
                        "title": "Decathlon Kipsta Ginka Pro Futsal Shoes",
                        "brand": "Decathlon",
                        "sub_range": "Kipsta",
                        "category": "footwear",
                        "fabric_composition": "70% Polyurethane, 30% Polyester mesh upper; 100% Natural Rubber outsole",
                        "fabric_summary": "70% Polyurethane / 30% Polyester mesh upper with natural rubber court sole",
                        "description": "Low-profile indoor futsal shoes matching the uploaded tongue & panel silhouette.",
                        "matched_url": match_url,
                        "title_confidence": 94,
                        "brand_confidence": 96,
                        "category_confidence": 98,
                        "fabric_confidence": 91,
                        "reasoning_notes": "Matched tongue/heel proportions and court rubber outsole against ranked candidates.",
                    }
                )
            )

        def close(self):
            return None

    try:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            ai_inspector.GEMINI_MODEL_CACHE_PATH = td_path / ".gemini_model_cache.json"
            ai_inspector.INSPECTOR_CACHE_PATH = td_path / "inspector_cache.sqlite"
            ai_inspector.LOCAL_VLM_AUTO_DOWNLOAD = False
            ai_inspector._is_local_vlm_cached = lambda *a, **kw: False  # type: ignore[assignment]
            reset_gemini_cooldown()
            reset_local_vlm_cache()
            reset_gemini_model_cache(clear_disk=True)
            reset_inspector_cache()

            def _mock_factory(*, timeout: float = 5.0, accept: str = "text/html,application/xhtml+xml"):
                return httpx.Client(
                    headers={"User-Agent": ai_inspector.USER_AGENT, "Accept": accept},
                    timeout=httpx.Timeout(timeout),
                    follow_redirects=True,
                    transport=httpx.MockTransport(_enrichment_transport),
                )

            ai_inspector._make_enrichment_http_client = _mock_factory  # type: ignore[assignment]

            # 2) _free_web_product_lookup(..., limit=5) collects all candidates + og:image URLs (no early break)
            with _mock_factory() as direct_http:
                multi = _free_web_product_lookup(
                    "Decathlon",
                    "Futsal Shoes",
                    limit=5,
                    category="footwear",
                    use_cache=False,
                    http_client=direct_http,
                )
            assert multi is not None
            assert isinstance(multi.get("candidates"), list)
            assert len(multi["candidates"]) == 3, multi
            cand_urls = [c["url"] for c in multi["candidates"]]
            assert cand_urls == [decoy_url, match_url, timeout_url], cand_urls
            assert multi["candidates"][0]["image_url"] == decoy_img_url
            assert multi["candidates"][1]["image_url"] == match_img_url
            assert "Polyurethane" in (multi["candidates"][1]["fabric"] or "")

            ws_paths = _copy_workspace_to_temp(td_path / "ws")
            with _ScopedAppWorkspace(ws_paths):
                with TestClient(app) as client:
                    # 3a) Uploaded photo via POST /api/inspect/enrich (no GEMINI_API_KEY -> FashionSigLIP ranking picks match_url over DDG #1 decoy)
                    seen_timeouts.clear()
                    seen_urls.clear()
                    r_upload = client.post(
                        "/api/inspect/enrich",
                        data={
                            "brand": "Decathlon",
                            "title": "Futsal Shoes",
                            "category": "footwear",
                        },
                        files={"file": ("Screenshot 2026-11-20 at 10.00.00.png", query_shoe_bytes, "image/png")},
                    )
                    assert r_upload.status_code == 200, r_upload.text
                    j_up = r_upload.json()
                    assert j_up["grounded"] is True
                    assert j_up["matched_url"] == match_url, j_up
                    assert j_up["image_url"] == match_img_url, j_up
                    assert j_up["title"] == "Decathlon Kipsta Ginka Pro Futsal Shoes", j_up
                    assert j_up["brand_display"] == "Decathlon Kipsta", j_up
                    assert "Polyurethane" in j_up["fabric_composition"], j_up
                    assert j_up["visual_match_score"] is not None and j_up["visual_match_score"] > 0.7, j_up
                    assert "fashionsiglip" in j_up["reasoning_notes"].lower()

                    # Verify strict 3.0s per-image timeout on every thumbnail request & resilience to ReadTimeout on candidate 3
                    assert len(seen_timeouts) == 3, seen_timeouts
                    for thumb_u, t_ext in seen_timeouts:
                        assert isinstance(t_ext, dict) and t_ext.get("read") == 3.0, (thumb_u, t_ext)

                    # 3b) Wardrobe item_id photo + Gemini Vision receives uploaded photo + visually ranked top candidate
                    save_resp = client.post(
                        "/api/wardrobe/upload",
                        data={
                            "name": "Futsal Shoes",
                            "brand": "Decathlon",
                            "category": "footwear",
                            "size_label": "UK 8.5",
                            "fit_rating": "5",
                            "rating": "5",
                        },
                        files={"file": ("futsal_shoe.png", query_shoe_bytes, "image/png")},
                    )
                    assert save_resp.status_code == 200, save_resp.text
                    with Session(app.state.engine) as s:
                        shoe_wi = s.execute(
                            select(WardrobeItem).where(WardrobeItem.name == "Futsal Shoes")
                        ).scalar_one()
                        shoe_item_id = shoe_wi.id

                    os.environ["GEMINI_API_KEY"] = "fake-key"
                    _VisualEnrichGeminiSpy.calls.clear()
                    real_genai.Client = _VisualEnrichGeminiSpy  # type: ignore[misc]
                    r_item = client.post(
                        "/api/inspect/enrich",
                        data={
                            "brand": "Decathlon",
                            "title": "Futsal Shoes",
                            "category": "footwear",
                            "item_id": str(shoe_item_id),
                            "bypass_cache": "true",
                        },
                    )
                    assert r_item.status_code == 200, r_item.text
                    j_item = r_item.json()
                    assert j_item["source"] == "gemini"
                    assert j_item["grounded"] is True
                    assert j_item["matched_url"] == match_url, j_item
                    assert j_item["image_url"] == match_img_url, j_item
                    assert j_item["brand_display"] == "Decathlon Kipsta", j_item
                    assert j_item["title"] == "Decathlon Kipsta Ginka Pro Futsal Shoes", j_item
                    assert j_item["visual_match_score"] is not None and j_item["visual_match_score"] > 0.7
                    assert len(_VisualEnrichGeminiSpy.calls) == 1
                    sent_contents = _VisualEnrichGeminiSpy.calls[0]["contents"]
                    has_image_part = any(
                        getattr(part, "inline_data", None) is not None for part in sent_contents
                    )
                    assert has_image_part, "Expected attached wardrobe photo bytes in Gemini enrichment call"
                    prompt_blob = "\n".join(str(p) for p in sent_contents if isinstance(p, str))
                    assert match_url in prompt_blob
                    assert "ranked_candidates" in prompt_blob

            # 4) Verify frontend JS attaches dropzone _selectedFile and edit-card item_id/file
            autofill_js = (
                ROOT / "app" / "templates" / "partials" / "ai_autofill_script.html"
            ).read_text(encoding="utf-8")
            assert "dropzone._selectedFile" in autofill_js
            assert "allowVisualModelUpdate" in autofill_js
            assert 'fd.append("item_id", itemId)' in autofill_js
            assert 'fd.append("file", selectedFile' in autofill_js
    finally:
        reset_gemini_cooldown()
        reset_local_vlm_cache()
        reset_gemini_model_cache(clear_disk=True)
        ai_inspector._make_enrichment_http_client = orig_make_client  # type: ignore[assignment]
        ai_inspector._is_local_vlm_cached = orig_vlm_cached_fn  # type: ignore[assignment]
        ai_inspector.GEMINI_MODEL_CACHE_PATH = orig_cache_path
        ai_inspector.INSPECTOR_CACHE_PATH = orig_inspector_cache
        ai_inspector.LOCAL_VLM_AUTO_DOWNLOAD = orig_vlm_auto
        real_genai.Client = orig_client_cls  # type: ignore[misc]
        if prev_model_env is not None:
            os.environ["GEMINI_MODEL"] = prev_model_env
        else:
            os.environ.pop("GEMINI_MODEL", None)
        if prev_key is not None:
            os.environ["GEMINI_API_KEY"] = prev_key
        else:
            os.environ.pop("GEMINI_API_KEY", None)

    return "Subtle brand emblem prompt & image-grounded Marqo-FashionSigLIP candidate ranking OK"


# ------------------------------------------------------------------ Check 13
@check("Wishlist Bought -> Move to Wardrobe copies image/embedding, resolves size guide & archives wishlist item")
def _():
    img_merino = _png_bytes((22, 34, 62), (210, 195, 165))
    img_polo = _png_bytes((40, 75, 55), (235, 235, 230))

    with tempfile.TemporaryDirectory() as td:
        paths = _copy_workspace_to_temp(Path(td))
        with _ScopedAppWorkspace(paths):
            with TestClient(app) as client:
                # 1) Add a photo-backed item to Wishlist
                add_res = client.post(
                    "/api/wishlist/add-photo",
                    data={
                        "title": "Merino Quarter-Zip",
                        "brand": "Lyle & Scott",
                        "category": "knitwear_top",
                        "price": "55.00",
                        "fabric": "100% Merino Wool",
                        "size_hint": "M",
                        "notes": "Fine knit for smart-casual layering",
                    },
                    files={"file": ("merino_qzip.png", img_merino, "image/png")},
                )
                assert add_res.status_code == 200, add_res.text

                with Session(app.state.engine) as s:
                    prod = s.execute(
                        select(Product).where(Product.title == "Merino Quarter-Zip")
                    ).scalar_one()
                    prod_id = prod.id
                    orig_emb = bytes_to_embedding(prod.embedding)
                    assert orig_emb is not None

                # Verify Wishlist UI renders Bought -> Move to Wardrobe button
                wl_page = client.get("/wishlist")
                assert wl_page.status_code == 200
                assert f"/api/wishlist/{prod_id}/move-to-wardrobe" in wl_page.text
                assert "Bought → Move to Wardrobe" in wl_page.text

                # 2) Move to Wardrobe with explicit size, sub_range, 5-star love & 4-star Good fit
                move_res = client.post(
                    f"/api/wishlist/{prod_id}/move-to-wardrobe",
                    data={
                        "size_label": "M",
                        "rating": "5",
                        "fit_rating": "4",
                        "sub_range": "Heritage",
                    },
                )
                import html as html_lib

                assert move_res.status_code == 200, move_res.text
                assert "Moved 'Merino Quarter-Zip' to My Wardrobe" in html_lib.unescape(move_res.text)
                assert f'id="wishlist-card-{prod_id}"' not in move_res.text

                with Session(app.state.engine) as s:
                    # Removed from active Wishlist (SAVE) and recorded as OWNED
                    save_rows = s.scalars(
                        select(UserFeedback).where(
                            UserFeedback.product_id == prod_id,
                            UserFeedback.action == FeedbackAction.SAVE,
                        )
                    ).all()
                    assert len(save_rows) == 0, save_rows
                    owned_rows = s.scalars(
                        select(UserFeedback).where(
                            UserFeedback.product_id == prod_id,
                            UserFeedback.action == FeedbackAction.OWNED,
                        )
                    ).all()
                    assert len(owned_rows) == 1

                    # WardrobeItem created with copied image, preserved embedding & resolved size guide
                    wi = s.execute(
                        select(WardrobeItem).where(WardrobeItem.product_id == prod_id)
                    ).scalar_one()
                    assert wi.name == "Merino Quarter-Zip"
                    assert wi.brand == "Lyle & Scott Heritage"
                    assert wi.category == "knitwear_top"
                    assert wi.size_label == "M"
                    assert wi.rating == 5
                    assert wi.fit_rating == 4
                    assert wi.fit_feedback == "good"
                    assert wi.fabric_summary == "100% Merino Wool"
                    assert wi.user_notes == "Fine knit for smart-casual layering"
                    assert wi.use_as_visual_anchor is True
                    assert wi.image_path is not None
                    copied_file = paths["anchor_dir"] / Path(wi.image_path).name
                    assert copied_file.is_file(), f"Missing copied anchor image {copied_file}"
                    moved_emb = bytes_to_embedding(wi.embedding)
                    assert moved_emb is not None
                    assert cosine_similarity(orig_emb, moved_emb) > 0.999
                    assert wi.size_guide is not None
                    assert wi.size_guide.get("chest_cm") == [96.0, 101.0], wi.size_guide
                    assert "Lyle & Scott" in (wi.size_guide.get("display_summary") or "")

                # Wardrobe page renders the newly moved item cleanly
                wd_page = client.get("/wardrobe")
                assert wd_page.status_code == 200
                assert "Merino Quarter-Zip" in wd_page.text
                assert "Lyle &amp; Scott Heritage" in wd_page.text or "Lyle & Scott Heritage" in wd_page.text
                assert "4/5 Good Fit" in wd_page.text

                # 3) One-click move with defaults (4★ Love, 4/5 Good fit, no size)
                add_default = client.post(
                    "/api/wishlist/add-photo",
                    data={
                        "title": "Autograph Pique Polo",
                        "brand": "M&S Autograph",
                        "category": "polo",
                        "price": "38.00",
                        "fabric": "100% Cotton Pique",
                    },
                    files={"file": ("polo.png", img_polo, "image/png")},
                )
                assert add_default.status_code == 200, add_default.text
                with Session(app.state.engine) as s:
                    p2 = s.execute(
                        select(Product).where(Product.title == "Autograph Pique Polo")
                    ).scalar_one()
                    p2_id = p2.id

                default_move = client.post(f"/api/wishlist/{p2_id}/move-to-wardrobe")
                assert default_move.status_code == 200, default_move.text
                assert f'id="wishlist-card-{p2_id}"' not in default_move.text
                with Session(app.state.engine) as s:
                    wi2 = s.execute(
                        select(WardrobeItem).where(WardrobeItem.product_id == p2_id)
                    ).scalar_one()
                    assert wi2.rating == 4
                    assert wi2.fit_rating == 4
                    assert wi2.fit_feedback == "good"
                    assert wi2.size_label is None
                    assert wi2.size_guide is None
                    assert wi2.brand == "M&S Autograph"

    return "Wishlist Bought -> Move to Wardrobe endpoint, UI, image/embedding copy & BrandSizeGuide OK"


# ------------------------------------------------------------------ Check 14
@check("Phase 1 Deals Engine: 1-obs low_sub fix, calibrated visual_sub/buckets, OOS/size filter, colourway grouping & score sync")
def _():
    # (a) 1-observation historical_low inflation fix + multi-obs verified drop check
    cfg = load_all_configs()
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        iso_db = td_path / "phase1.db"
        eng = init_db(iso_db)
        now = utcnow()
        with Session(eng) as s:
            p_full = Product(
                url="https://example.com/p/full-1obs",
                source_name="Reiss Sale",
                brand="Reiss",
                title="Merino Crew Knit",
                category="knitwear_top",
                current_price=80.0,
                rrp=80.0,
                in_stock=True,
                sizes_available=["M"],
            )
            p_sale = Product(
                url="https://example.com/p/sale-1obs",
                source_name="Reiss Sale",
                brand="Reiss",
                title="Merino Half-Zip Knit",
                category="knitwear_top",
                current_price=55.0,
                rrp=100.0,
                in_stock=True,
                sizes_available=["M"],
            )
            p_flat2 = Product(
                url="https://example.com/p/flat-2obs",
                source_name="Reiss Sale",
                brand="Reiss",
                title="Flat Price Polo",
                category="polo",
                current_price=40.0,
                rrp=60.0,
                in_stock=True,
                sizes_available=["M"],
            )
            p_drop2 = Product(
                url="https://example.com/p/drop-2obs",
                source_name="Reiss Sale",
                brand="Reiss",
                title="Dropped Merino Quarter-Zip",
                category="knitwear_top",
                current_price=45.0,
                rrp=100.0,
                in_stock=True,
                sizes_available=["M"],
            )
            s.add_all([p_full, p_sale, p_flat2, p_drop2])
            s.flush()
            s.add_all(
                [
                    PriceHistory(product_id=p_full.id, price=80.0, rrp=80.0, in_stock=True, scraped_at=now),
                    PriceHistory(product_id=p_sale.id, price=55.0, rrp=100.0, in_stock=True, scraped_at=now),
                    PriceHistory(product_id=p_flat2.id, price=40.0, rrp=60.0, in_stock=True, scraped_at=now - timedelta(days=5)),
                    PriceHistory(product_id=p_flat2.id, price=40.0, rrp=60.0, in_stock=True, scraped_at=now),
                    PriceHistory(product_id=p_drop2.id, price=70.0, rrp=100.0, in_stock=True, scraped_at=now - timedelta(days=7)),
                    PriceHistory(product_id=p_drop2.id, price=45.0, rrp=100.0, in_stock=True, scraped_at=now),
                ]
            )
            s.commit()

            sp_full = score_product(p_full, session=s, profile=cfg.profile, discounts_cfg=cfg.discounts, sources_cfg=cfg.sources, persist=False)
            sp_sale = score_product(p_sale, session=s, profile=cfg.profile, discounts_cfg=cfg.discounts, sources_cfg=cfg.sources, persist=False)
            sp_flat2 = score_product(p_flat2, session=s, profile=cfg.profile, discounts_cfg=cfg.discounts, sources_cfg=cfg.sources, persist=False)
            sp_drop2 = score_product(p_drop2, session=s, profile=cfg.profile, discounts_cfg=cfg.discounts, sources_cfg=cfg.sources, persist=False)

            assert sp_full.subscores["historical_low"] == 50.0, sp_full.subscores
            assert "At 90-Day Low" not in sp_full.badges
            assert sp_sale.subscores["historical_low"] == 60.0, sp_sale.subscores
            assert "At 90-Day Low" not in sp_sale.badges
            assert sp_flat2.subscores["historical_low"] == 60.0, sp_flat2.subscores
            assert "At 90-Day Low" not in sp_flat2.badges
            assert sp_drop2.subscores["historical_low"] == 100.0, sp_drop2.subscores
            assert "At 90-Day Low" in sp_drop2.badges

            # (b) Calibrated visual_sub ([0.45, 0.80] -> [0, 100]) & tightened bucket thresholds
            dim = 768
            centroid = np.zeros(dim, dtype=np.float32)
            centroid[0] = 1.0
            for cos_target, expected_vis in [(0.45, 0.0), (0.625, 50.0), (0.80, 100.0)]:
                v = np.zeros(dim, dtype=np.float32)
                v[0] = cos_target
                v[1] = float(np.sqrt(max(0.0, 1.0 - cos_target * cos_target)))
                p_full.embedding = l2_normalize(v).tobytes()
                sp_v = score_product(
                    p_full,
                    session=s,
                    profile=cfg.profile,
                    discounts_cfg=cfg.discounts,
                    sources_cfg=cfg.sources,
                    taste_centroid=centroid,
                    persist=False,
                )
                assert abs(sp_v.subscores["visual"] - expected_vis) <= 0.2, (cos_target, sp_v.subscores["visual"])

            assert classify_bucket(78.0, 75.0) == "Unicorn"
            assert classify_bucket(77.9, 75.0) == "Steal"
            assert classify_bucket(76.0, 74.9) == "Grail"
            assert classify_bucket(75.9, 74.9) == "Standard"
            assert classify_bucket(55.0, 75.0) == "Steal"
            assert classify_bucket(54.9, 75.0) == "Standard"
            assert classify_bucket(70.0, 70.0) == "Standard"
        eng.dispose()

        # (c), (d), (e) Full /deals filtering, colourway grouping & score sync on DB copy
        paths = _copy_workspace_to_temp(td_path / "ws")
        fix_eng = init_db(paths["db_path"])
        try:
            with Session(fix_eng) as fs:
                apex_row = fs.scalars(
                    select(Product).where(Product.title == "Apex Shorts").order_by(Product.id)
                ).first()
                assert apex_row is not None
                apex_row.in_stock = True
                apex_row.sizes_available = ["XS", "S", "M", "L", "XL"]

                arrival_rows = fs.scalars(
                    select(Product).where(Product.title == "Arrival T-Shirt").order_by(Product.id)
                ).all()
                assert len(arrival_rows) >= 5
                for idx, a_row in enumerate(arrival_rows):
                    a_row.in_stock = idx < 5
                    a_row.sizes_available = ["xs", "s", "m"] if idx < 5 else []

                for coat_title in (
                    "Men's Hooded Lightweight Coat - Black",
                    "Men's Hooded Lightweight Coat - Grey",
                ):
                    coat_row = fs.scalars(
                        select(Product).where(Product.title == coat_title).order_by(Product.id)
                    ).first()
                    assert coat_row is not None, f"Missing expected fixture row: {coat_title}"
                    coat_row.in_stock = True
                    coat_row.sizes_available = ["S", "M", "L"]

                fs.commit()
                raw_in_stock_count = len(
                    fs.scalars(select(Product.id).where(Product.in_stock.is_(True))).all()
                )
        finally:
            fix_eng.dispose()

        with _ScopedAppWorkspace(paths):
            with TestClient(app) as client:
                # Live DB already contains OOS id=69 (Golf Club Essential Polo - White),
                # size-mismatch id=66 (Unisex Waterproof Jacket - Black ['S']) / id=77 (['2XL','3XL']),
                # letter-sized shorts (Apex Shorts ['XS'..'XL']),
                # and duplicate colourways (Arrival T-Shirt, Men's Hooded Lightweight Coat - Black/Grey).
                deals_default = client.get("/deals")
                assert deals_default.status_code == 200
                import html as html_lib

                deals_body = html_lib.unescape(deals_default.text)
                assert "Include OOS / Other Sizes" in deals_body
                assert "Golf Club Essential Polo - White" not in deals_body
                assert "Unisex Waterproof Jacket - Black" not in deals_body
                assert "Official Haas Team Men's Driver T-Shirt" not in deals_body
                # Letter-sized Gymshark shorts (contains M) must remain visible
                assert "Apex Shorts" in deals_body

                # Duplicate colourways collapse to 1 primary card + sibling pill
                q_arrival = client.get("/deals", params={"q": "Arrival T-Shirt", "partial": "grid"})
                assert q_arrival.status_code == 200
                assert q_arrival.text.count("<article") == 1, q_arrival.text.count("<article")
                assert "+4 colourways" in q_arrival.text
                arrival_cards = re.findall(r'id="deal-card-\d+"', deals_body)
                assert len(arrival_cards) < raw_in_stock_count, (
                    f"Expected colourways & size filters to collapse cards below {raw_in_stock_count}, got {len(arrival_cards)}"
                )
                assert "Men's Hooded Lightweight Coat - Black" in deals_body
                assert "+1 colourway" in deals_body
                # Searching for sibling colour still finds grouped primary card
                q_grey = client.get("/deals", params={"q": "Lightweight Coat", "partial": "grid"})
                assert q_grey.status_code == 200
                assert q_grey.text.count("<article") == 1
                assert "Grey" in q_grey.text

                # include_oos=1 brings back OOS and Other Sizes items with clear badges
                deals_oos = client.get("/deals", params={"include_oos": "1"})
                assert deals_oos.status_code == 200
                deals_oos_body = html_lib.unescape(deals_oos.text)
                assert "Golf Club Essential Polo - White" in deals_oos_body
                assert "Unisex Waterproof Jacket - Black" in deals_oos_body
                assert "Out of Stock" in deals_oos_body
                assert "Other Sizes" in deals_oos_body

                # Feedback persistence: posting feedback immediately re-scores persisted Product rows
                with Session(app.state.engine) as s:
                    target_prod = s.scalars(
                        select(Product).where(Product.in_stock.is_(True), Product.embedding.is_not(None)).order_by(Product.id)
                    ).first()
                    assert target_prod is not None
                    fb_pid = target_prod.id

                fb_resp = client.post(
                    f"/api/feedback/{fb_pid}",
                    data={"action": "pass", "reason": "fleece"},
                )
                assert fb_resp.status_code == 200

                with Session(app.state.engine) as s:
                    cfg_now = load_all_configs(paths["config_dir"])
                    lw_now = s.execute(select(LearnedWeights).where(LearnedWeights.name == "default")).scalar_one()
                    stats_now = get_90_day_price_stats_map(s)
                    fab_now = load_contextual_fabric_affinities(s)
                    fit_now = load_fit_note_preferences(s)
                    sty_now = load_styling_usage_preferences(s)
                    centroid_now = bytes_to_embedding(lw_now.taste_embedding)
                    for row in s.scalars(select(Product).order_by(Product.id)).all()[:15]:
                        st = stats_now.get(row.id)
                        fresh = score_product(
                            row,
                            session=s,
                            profile=cfg_now.profile,
                            discounts_cfg=cfg_now.discounts,
                            sources_cfg=cfg_now.sources,
                            taste_centroid=centroid_now,
                            low_90d=st[0] if st is not None else None,
                            high_90d=st[1] if st is not None else None,
                            price_obs_count=st[2] if st is not None else 0,
                            weights=lw_now,
                            fabric_affinities=fab_now,
                            fit_note_prefs=fit_now,
                            styling_prefs=sty_now,
                            persist=False,
                        )
                        assert row.goodness_score == fresh.goodness_score, (
                            row.id,
                            row.goodness_score,
                            fresh.goodness_score,
                        )
                        assert row.deal_score == fresh.deal_score, (
                            row.id,
                            row.deal_score,
                            fresh.deal_score,
                        )

    return "1-obs low_sub fix, calibrated visual_sub/buckets, OOS/size filter, colourway grouping & score sync OK"


# ------------------------------------------------------------------ Check 15
@check("Phase 2 Ingestion: explicit gender config, SPA JSON/card extractors & bounded detail_fabric_limit hydration")
def _():
    cfg = load_all_configs()
    by_name = {s.name: s for s in cfg.sources.whitelisted_sources}

    # (a) Explicit gender: mens overrides URL heuristics safely while preserving women's detection
    ms_src = by_name["M&S Autograph"]
    lyle_src = by_name["Lyle & Scott Mens Sale"]
    assert source_default_gender(ms_src) == "mens"
    assert source_default_gender(lyle_src) == "mens"
    assert detect_gender(None, "Autograph Textured Knit Polo", default=source_default_gender(ms_src)) == "mens"
    assert detect_gender(None, "Women's Running Trainer", default=source_default_gender(ms_src)) == "womens"

    # (b) Expanded SPA JSON & HTML card extraction fixtures
    # 1. Next.js props.pageProps with GraphQL edges/node
    nextjs_html = f"""
    <html><body>
      <script id="__NEXT_DATA__" type="application/json">{json.dumps({
          "props": {
              "pageProps": {
                  "catalog": {
                      "products": {
                          "edges": [
                              {
                                  "node": {
                                      "title": "Merino Funnel Neck Half-Zip",
                                      "pdpLink": "/shop/merino-half-zip-navy",
                                      "currentPrice": "£68.00",
                                      "wasPrice": "£125.00",
                                      "sizes": [{"label": "M", "inStock": True}, {"label": "L", "inStock": False}],
                                      "images": [{"url": "/img/halfzip.jpg"}],
                                  }
                              },
                              {
                                  "node": {
                                      "title": "Pleated Tailored Trousers",
                                      "seoUrl": "/shop/pleated-trousers-charcoal",
                                      "salePrice": 55.0,
                                      "originalPrice": 110.0,
                                      "availableSizes": ["32R", "34R"],
                                      "imageUrl": "https://cdn.example.com/trousers.jpg",
                                  }
                              },
                          ]
                      }
                  }
              }
          }
      })}</script>
    </body></html>
    """
    next_items = extract_products_from_html(nextjs_html, by_name["Reiss Sale"], "https://www.reiss.com/shop/feat-sale")
    assert len(next_items) == 2, f"Expected 2 Next.js edge/node items, got {len(next_items)}"
    assert next_items[0].title == "Merino Funnel Neck Half-Zip"
    assert next_items[0].current_price == 68.0 and next_items[0].rrp == 125.0
    assert next_items[0].sizes_available == ["M"]
    assert next_items[0].image_url == "https://www.reiss.com/img/halfzip.jpg"
    assert next_items[1].sizes_available == ["32R", "34R"]

    # 2. window.__APOLLO_STATE__ normalized cache dict
    apollo_payload = json.dumps({
        "ROOT_QUERY": {"__typename": "Query"},
        "Image:1": {"__typename": "Image", "url": "https://img.example.com/skip.jpg"},
        "Product:101": {
            "name": "Autograph Cashmere Blend Crew",
            "url": "/p/autograph-cashmere-crew",
            "price": {"current": 75.0, "previousPrice": 130.0},
            "availableSizes": ["M", "L"],
            "image": "https://img.example.com/cashmere.jpg",
        },
        "Product:102": {
            "name": "Autograph Wool Blend Overshirt",
            "url": "/p/autograph-wool-overshirt",
            "price": {"current": 65.0, "previousPrice": 110.0},
            "availableSizes": ["M"],
            "image": "https://img.example.com/overshirt.jpg",
        },
    })
    apollo_html = f"<html><body><script>window.__APOLLO_STATE__ = {apollo_payload};</script></body></html>"
    apollo_items = extract_products_from_html(apollo_html, ms_src, str(ms_src.url))
    assert len(apollo_items) == 2, f"Expected 2 Apollo items, got {len(apollo_items)}"
    assert all(p.gender == "mens" for p in apollo_items)
    assert apollo_items[0].current_price == 75.0 and apollo_items[0].rrp == 130.0
    assert apollo_items[0].image_url == "https://img.example.com/cashmere.jpg"

    # 3. Uniqlo / FastRetailing JSON payload
    uniqlo_src = by_name["Uniqlo AIRism"]
    uniqlo_html = f"""
    <html><body>
      <script id="__PRELOADED_STATE__" type="application/json">{json.dumps({
          "products": [
              {
                  "l1Name": "AIRism Cotton Crew Neck T-Shirt",
                  "productId": "E465185-000",
                  "priceGroup": "00",
                  "prices": {
                      "promo": {"value": 12.9},
                      "base": {"value": 19.9},
                  },
                  "images": {"main": {"09": {"image": "https://image.uniqlo.com/UQ/ST3/uk/imagesgoods/465185/item/ukgoods_09_465185.jpg"}}},
                  "sizes": [{"name": "M", "displayFlag": True}, {"name": "L", "displayFlag": False}],
              },
              {
                  "l1Name": "AIRism UV Protection Hoodie",
                  "productId": "E465190-000",
                  "priceGroup": "00",
                  "prices": {
                      "promo": None,
                      "base": {"value": 29.9},
                  },
                  "images": {"main": {"69": {"image": "https://image.uniqlo.com/UQ/ST3/uk/imagesgoods/465190/item/ukgoods_69_465190.jpg"}}},
                  "sizes": [{"name": "M", "displayFlag": True}],
              },
          ]
      })}</script>
    </body></html>
    """
    uniqlo_items = extract_products_from_html(uniqlo_html, uniqlo_src, "https://www.uniqlo.com/uk/en/men/airism")
    assert len(uniqlo_items) == 2
    assert uniqlo_items[0].url == "https://www.uniqlo.com/uk/en/products/E465185-000/00"
    assert uniqlo_items[0].current_price == 12.9 and uniqlo_items[0].rrp == 19.9
    assert uniqlo_items[0].sizes_available == ["M"]
    assert "465185" in (uniqlo_items[0].image_url or "")
    assert uniqlo_items[1].current_price == 29.9 and uniqlo_items[1].rrp == 29.9

    # 4. HTML <article> and data-product cards with £ prices & <img> tags
    boohoo_src = by_name["boohooMAN Mens"]
    dp_attr = json.dumps({
        "title": "Boxy Heavyweight Loopback Hoodie",
        "url": "/p/boxy-loopback-hoodie",
        "currentPrice": "£18.00",
        "originalPrice": "£36.00",
        "sizes": ["S", "M"],
    }).replace('"', "&quot;")
    card_html = f"""
    <html><body>
      <article class="product-tile" data-product="{dp_attr}">
        <img data-src="https://media.boohooman.com/hoodie.jpg" />
      </article>
      <article class="product-tile">
        <a href="/p/tailored-relaxed-chino">
          <img src="/img/chino.jpg" alt="Tailored Relaxed Chino" />
          <h3>Tailored Relaxed Chino</h3>
        </a>
        <span data-size="32R">32R</span>
        <span data-size="M">M</span>
        <span class="was">£40.00</span>
        <span class="now">£22.00</span>
      </article>
    </body></html>
    """
    card_items = extract_products_from_html(card_html, boohoo_src, "https://www.boohooman.com/categories/mens-sale")
    assert len(card_items) == 2
    by_title = {p.title: p for p in card_items}
    assert by_title["Boxy Heavyweight Loopback Hoodie"].current_price == 18.0
    assert by_title["Boxy Heavyweight Loopback Hoodie"].rrp == 36.0
    assert by_title["Boxy Heavyweight Loopback Hoodie"].image_url == "https://media.boohooman.com/hoodie.jpg"
    assert by_title["Tailored Relaxed Chino"].current_price == 22.0
    assert by_title["Tailored Relaxed Chino"].rrp == 40.0
    assert by_title["Tailored Relaxed Chino"].sizes_available == ["32R", "M"]
    assert by_title["Tailored Relaxed Chino"].image_url == "https://www.boohooman.com/img/chino.jpg"

    # Detail-page fabric composition extraction
    detail_html = "<html><body><ul><li>100% Merino Wool</li><li>Machine washable</li></ul></body></html>"
    assert extract_detail_fabric(detail_html) == "100% Merino Wool"

    # (c) Bounded detail_fabric_limit hydration & POST /api/sync wiring
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        iso_db = td_path / "phase2_hydrate.db"
        eng = init_db(iso_db)
        base_ts = utcnow()
        with Session(eng) as s:
            s.add_all(
                [
                    Product(
                        url="https://example.com/p/missing-1",
                        source_name="Reiss Sale",
                        brand="Reiss",
                        title="Item Missing Fabric 1",
                        category="knitwear_top",
                        current_price=50.0,
                        rrp=100.0,
                        in_stock=True,
                        fabric=None,
                        first_seen=base_ts,
                        last_seen=base_ts,
                    ),
                    Product(
                        url="https://example.com/p/missing-2",
                        source_name="Reiss Sale",
                        brand="Reiss",
                        title="Item Missing Fabric 2 (Blocked)",
                        category="knitwear_top",
                        current_price=40.0,
                        rrp=80.0,
                        in_stock=True,
                        fabric=None,
                        first_seen=base_ts - timedelta(seconds=10),
                        last_seen=base_ts - timedelta(seconds=10),
                    ),
                    Product(
                        url="https://example.com/p/missing-3",
                        source_name="Reiss Sale",
                        brand="Reiss",
                        title="Item Missing Fabric 3",
                        category="shirts",
                        current_price=35.0,
                        rrp=70.0,
                        in_stock=True,
                        fabric=None,
                        first_seen=base_ts - timedelta(seconds=20),
                        last_seen=base_ts - timedelta(seconds=20),
                    ),
                    Product(
                        url="https://example.com/p/missing-4-beyond-cap",
                        source_name="Reiss Sale",
                        brand="Reiss",
                        title="Item Missing Fabric 4 (Beyond Limit)",
                        category="polo",
                        current_price=30.0,
                        rrp=60.0,
                        in_stock=True,
                        fabric=None,
                        first_seen=base_ts - timedelta(seconds=30),
                        last_seen=base_ts - timedelta(seconds=30),
                    ),
                    Product(
                        url="https://example.com/p/oos-missing",
                        source_name="Reiss Sale",
                        brand="Reiss",
                        title="OOS Item Missing Fabric",
                        category="polo",
                        current_price=20.0,
                        rrp=60.0,
                        in_stock=False,
                        fabric=None,
                        first_seen=base_ts,
                        last_seen=base_ts,
                    ),
                    Product(
                        url="https://example.com/p/already-hydrated",
                        source_name="Reiss Sale",
                        brand="Reiss",
                        title="Already Hydrated Knit",
                        category="knitwear_top",
                        current_price=60.0,
                        rrp=120.0,
                        in_stock=True,
                        fabric="100% Merino Wool",
                        first_seen=base_ts,
                        last_seen=base_ts,
                    ),
                ]
            )
            s.commit()

        ing = Ingestor(
            sources_cfg=cfg.sources,
            engine=eng,
            detail_fabric_limit=3,
            detail_fabric_concurrency=2,
            detail_fabric_timeout_s=2.0,
            polite_delay_s=0.0,
        )
        attempted: list[str] = []
        active = 0
        peak_active = 0

        async def _fake_fetch_detail(url: str):
            nonlocal active, peak_active
            attempted.append(url)
            active += 1
            peak_active = max(peak_active, active)
            try:
                await asyncio.sleep(0.02)
                if "missing-1" in url:
                    return "100% Cotton"
                if "missing-2" in url:
                    return None  # simulates blocked/timed-out detail page
                if "missing-3" in url:
                    return "88% Polyester, 12% Elastane"
                return "100% Linen"
            finally:
                active -= 1

        ing._fetch_detail_fabric_for_url = _fake_fetch_detail  # type: ignore[method-assign]
        hydrated_count = asyncio.run(ing.hydrate_missing_fabrics())
        assert hydrated_count == 2, f"Expected 2 persisted fabrics, got {hydrated_count}"
        assert len(attempted) == 3, f"Expected strictly 3 URLs attempted, got {attempted}"
        assert peak_active <= 2, f"Concurrency cap violated: peak={peak_active}"
        assert "https://example.com/p/oos-missing" not in attempted
        assert "https://example.com/p/already-hydrated" not in attempted

        with Session(eng) as s:
            rows = {r.url: r.fabric for r in s.scalars(select(Product)).all()}
            assert rows["https://example.com/p/missing-1"] == "100% Cotton"
            assert rows["https://example.com/p/missing-2"] is None
            assert rows["https://example.com/p/missing-3"] == "88% Polyester, 12% Elastane"
            assert rows["https://example.com/p/missing-4-beyond-cap"] is None
            assert rows["https://example.com/p/oos-missing"] is None
            assert rows["https://example.com/p/already-hydrated"] == "100% Merino Wool"
        eng.dispose()

        # Verify POST /api/sync with scrape=true forwards detail_fabric_limit=20
        paths = _copy_workspace_to_temp(td_path / "ws_sync")
        sync_kwargs_seen: list[dict] = []

        async def _stub_run_ingestion(*args, **kwargs):
            del args
            sync_kwargs_seen.append(kwargs)
            return []

        orig_run_ing = main_mod.run_ingestion
        try:
            main_mod.run_ingestion = _stub_run_ingestion  # type: ignore[assignment]
            with _ScopedAppWorkspace(paths):
                with TestClient(app) as client:
                    resp = client.post("/api/sync", data={"scrape": "true"})
                    assert resp.status_code == 200, resp.text
        finally:
            main_mod.run_ingestion = orig_run_ing  # type: ignore[assignment]
        assert sync_kwargs_seen and sync_kwargs_seen[0].get("detail_fabric_limit") == 20, sync_kwargs_seen

    return "Explicit gender:mens config, SPA Next.js/Apollo/Uniqlo/card extraction & bounded detail_fabric_limit OK"


# ------------------------------------------------------------------ Check 16
@check("Phase 3 lifecycle: Product.last_seen preservation, OOS reconciliation, PriceHistory dedupe & daily scraper")
def _():
    from datetime import timezone

    import scripts.daily_scrape as daily_scrape

    def _as_utc(dt):
        return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)

    assert Product.__table__.c.last_seen.onupdate is None, "Product.last_seen must not have SQLAlchemy onupdate"
    assert daily_scrape.DEFAULT_MAX_SHOPIFY_PAGES == 2
    assert daily_scrape.DEFAULT_MAX_PRODUCTS_PER_SOURCE == 150
    assert daily_scrape.DEFAULT_DETAIL_FABRIC_LIMIT == 25

    cfg = load_all_configs()
    src = cfg.sources.active_sources[0]
    other_source_name = (
        cfg.sources.active_sources[1].name
        if len(cfg.sources.active_sources) > 1
        else "Other Source"
    )
    vis = get_vision_engine()

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        paths = _copy_workspace_to_temp(td_path / "ws")
        eng = init_db(paths["db_path"])
        try:
            old_ts = utcnow() - timedelta(days=5)
            kept_url = "https://example.com/phase3/kept-tee"
            gone_url = "https://example.com/phase3/disappeared-polo"
            wishlist_url = "https://example.com/phase3/wishlist-knit"
            other_url = "https://example.com/phase3/other-source-jacket"
            dedupe_url = "https://example.com/phase3/dedupe-shirt"

            with Session(eng) as s:
                # Seed isolated products for Phase 3 checks (remove copied products so score_all_products is fast)
                s.query(PriceHistory).delete()
                s.query(UserFeedback).delete()
                s.query(Product).delete()
                s.flush()

                kept_p = Product(
                    url=kept_url,
                    source_name=src.name,
                    brand="TestBrand",
                    title="Kept Crew T-Shirt",
                    category="tshirt",
                    gender="mens",
                    current_price=30.0,
                    rrp=50.0,
                    sizes_available=["M", "L"],
                    in_stock=True,
                    first_seen=old_ts,
                    last_seen=old_ts,
                )
                gone_p = Product(
                    url=gone_url,
                    source_name=src.name,
                    brand="TestBrand",
                    title="Disappeared Pique Polo",
                    category="polo",
                    gender="mens",
                    current_price=45.0,
                    rrp=75.0,
                    sizes_available=["M", "L"],
                    in_stock=True,
                    first_seen=old_ts,
                    last_seen=old_ts,
                )
                wl_p = Product(
                    url=wishlist_url,
                    source_name=src.name,
                    brand="TestBrand",
                    title="Saved Wishlist Merino Jumper",
                    category="knitwear_top",
                    gender="mens",
                    current_price=65.0,
                    rrp=110.0,
                    sizes_available=["L"],
                    in_stock=True,
                    first_seen=old_ts,
                    last_seen=old_ts,
                )
                other_p = Product(
                    url=other_url,
                    source_name=other_source_name,
                    brand="OtherBrand",
                    title="Unrelated Source Jacket",
                    category="outerwear",
                    gender="mens",
                    current_price=90.0,
                    rrp=150.0,
                    sizes_available=["M"],
                    in_stock=True,
                    first_seen=old_ts,
                    last_seen=old_ts,
                )
                s.add_all([kept_p, gone_p, wl_p, other_p])
                s.flush()
                s.add(
                    UserFeedback(
                        product_id=wl_p.id,
                        action=FeedbackAction.SAVE,
                        reason="target:55",
                        price_at_time=65.0,
                    )
                )
                s.commit()

                # (a) score_all_products must NOT mutate Product.last_seen
                score_all_products(
                    s,
                    embed_missing=False,
                    anchor_dir=paths["anchor_dir"],
                    cache_path=paths["cache_path"],
                    vision_engine=vis,
                )
                s.commit()

            with Session(eng) as s:
                for u in (kept_url, gone_url, wishlist_url, other_url):
                    row = s.scalar(select(Product).where(Product.url == u))
                    assert row is not None
                    assert row.goodness_score is not None and row.deal_score is not None
                    diff_s = abs((_as_utc(row.last_seen) - _as_utc(old_ts)).total_seconds())
                    assert diff_s < 1.0, f"score_all_products mutated last_seen for {u}: {row.last_seen} vs {old_ts}"

            # (b) Disappearing/delisted product reconciliation in Ingestor.ingest_source
            ing = Ingestor(
                sources_cfg=cfg.sources,
                engine=eng,
                max_products_per_source=2,
                detail_fabric_limit=0,
                polite_delay_s=0.0,
            )

            # 1) Empty 0-item scrape (error) must NOT mark anything OOS
            async def _scrape_empty(_src, _res):
                return []

            ing.scrape_source = _scrape_empty  # type: ignore[method-assign]
            res_empty = asyncio.run(ing.ingest_source(src, hydrate_fabric=False))
            assert res_empty.status == "error"
            assert res_empty.reconciled_oos == 0

            # 2) Truncated scrape (> max_products) must NOT mark anything OOS
            kept_sp = ScrapedProduct(
                title="Kept Crew T-Shirt",
                url=kept_url,
                source_name=src.name,
                brand="TestBrand",
                current_price=30.0,
                rrp=50.0,
                sizes_available=["M", "L"],
                category="tshirt",
                gender="mens",
                in_stock=True,
            )
            extra_sp_1 = ScrapedProduct(
                title="Extra Tee 1",
                url="https://example.com/phase3/extra-1",
                source_name=src.name,
                brand="TestBrand",
                current_price=25.0,
                rrp=40.0,
                sizes_available=["M"],
                category="tshirt",
                gender="mens",
                in_stock=True,
            )
            extra_sp_2 = ScrapedProduct(
                title="Extra Tee 2",
                url="https://example.com/phase3/extra-2",
                source_name=src.name,
                brand="TestBrand",
                current_price=25.0,
                rrp=40.0,
                sizes_available=["L"],
                category="tshirt",
                gender="mens",
                in_stock=True,
            )

            async def _scrape_truncated(_src, _res):
                return [kept_sp, extra_sp_1, extra_sp_2]

            ing.scrape_source = _scrape_truncated  # type: ignore[method-assign]
            res_trunc = asyncio.run(ing.ingest_source(src, hydrate_fabric=False))
            assert res_trunc.status == "ok" and res_trunc.truncated is True
            assert res_trunc.reconciled_oos == 0
            with Session(eng) as s:
                assert s.scalar(select(Product).where(Product.url == gone_url)).in_stock is True

            # 3) Full non-truncated scrape reconciles missing non-wishlist products for that source
            async def _scrape_full(_src, _res):
                return [kept_sp, extra_sp_1]

            ing.scrape_source = _scrape_full  # type: ignore[method-assign]
            res_full = asyncio.run(ing.ingest_source(src, hydrate_fabric=False))
            assert res_full.status == "ok" and res_full.truncated is False
            assert res_full.reconciled_oos == 1, res_full

            with Session(eng) as s:
                kept_after = s.scalar(select(Product).where(Product.url == kept_url))
                gone_after = s.scalar(select(Product).where(Product.url == gone_url))
                wl_after = s.scalar(select(Product).where(Product.url == wishlist_url))
                other_after = s.scalar(select(Product).where(Product.url == other_url))

                assert kept_after is not None and kept_after.in_stock is True
                assert _as_utc(kept_after.last_seen) > _as_utc(old_ts) + timedelta(days=4)

                assert gone_after is not None
                assert gone_after.in_stock is False
                assert gone_after.sizes_available == []
                assert abs((_as_utc(gone_after.last_seen) - _as_utc(old_ts)).total_seconds()) < 1.0
                gone_hist = s.scalars(
                    select(PriceHistory).where(PriceHistory.product_id == gone_after.id)
                ).all()
                assert len(gone_hist) == 1 and gone_hist[0].in_stock is False and gone_hist[0].price == 45.0

                # Wishlist product protected from OOS reconciliation
                assert wl_after is not None and wl_after.in_stock is True and wl_after.sizes_available == ["L"]
                # Unrelated source untouched
                assert other_after is not None and other_after.in_stock is True and other_after.sizes_available == ["M"]

            # Re-running the same full scrape must not duplicate OOS history rows
            res_full_2 = asyncio.run(ing.ingest_source(src, hydrate_fabric=False))
            assert res_full_2.reconciled_oos == 0
            with Session(eng) as s:
                gone_id = s.scalar(select(Product.id).where(Product.url == gone_url))
                gone_hist_2 = s.scalars(select(PriceHistory).where(PriceHistory.product_id == gone_id)).all()
                assert len(gone_hist_2) == 1

            # (c) PriceHistory deduplication within 12 hours
            def _dedupe_item(price: float, rrp: float, in_stock: bool) -> ScrapedProduct:
                return ScrapedProduct(
                    title="Dedupe Oxford Shirt",
                    url=dedupe_url,
                    source_name=src.name,
                    brand="TestBrand",
                    current_price=price,
                    rrp=rrp,
                    sizes_available=["M"] if in_stock else [],
                    category="shirts",
                    gender="mens",
                    in_stock=in_stock,
                )

            with Session(eng) as s:
                _, _, r1 = save_products(s, [_dedupe_item(50.0, 80.0, True)])
                s.commit()
                assert r1 == 1

                # Identical re-scrape within 12h -> 0 new PriceHistory rows
                _, _, r2 = save_products(s, [_dedupe_item(50.0, 80.0, True)])
                s.commit()
                assert r2 == 0

                # Price drop within 12h -> appends row
                _, _, r3 = save_products(s, [_dedupe_item(42.0, 80.0, True)])
                s.commit()
                assert r3 == 1

                # RRP change within 12h -> appends row
                _, _, r4 = save_products(s, [_dedupe_item(42.0, 85.0, True)])
                s.commit()
                assert r4 == 1

                # in_stock transition within 12h -> appends row
                _, _, r5 = save_products(s, [_dedupe_item(42.0, 85.0, False)])
                s.commit()
                assert r5 == 1

                # Backdate latest PriceHistory >= 12h -> identical scrape appends row
                dedupe_id = s.scalar(select(Product.id).where(Product.url == dedupe_url))
                latest_ph = s.scalars(
                    select(PriceHistory)
                    .where(PriceHistory.product_id == dedupe_id)
                    .order_by(PriceHistory.scraped_at.desc(), PriceHistory.id.desc())
                    .limit(1)
                ).first()
                assert latest_ph is not None
                latest_ph.scraped_at = utcnow() - timedelta(hours=13)
                s.commit()

                _, _, r6 = save_products(s, [_dedupe_item(42.0, 85.0, False)])
                s.commit()
                assert r6 == 1

                all_dedupe_hist = s.scalars(
                    select(PriceHistory).where(PriceHistory.product_id == dedupe_id)
                ).all()
                assert len(all_dedupe_hist) == 5, len(all_dedupe_hist)
        finally:
            eng.dispose()

        # (d) Verify launchd scraper plist configuration (repo template + installed LaunchAgent)
        repo_scraper_plist = ROOT / "scripts" / "com.wardrobescout.scraper.plist"
        assert repo_scraper_plist.is_file(), f"Missing plist: {repo_scraper_plist}"
        with open(repo_scraper_plist, "rb") as pf:
            repo_plist_data = plistlib.load(pf)
        assert repo_plist_data["Label"] == "com.wardrobescout.scraper"
        assert repo_plist_data["RunAtLoad"] is False
        assert repo_plist_data["StartCalendarInterval"] == {"Hour": 7, "Minute": 30}
        assert repo_plist_data["StandardOutPath"] == "/tmp/wardrobescout.scraper.out.log"
        assert repo_plist_data["StandardErrorPath"] == "/tmp/wardrobescout.scraper.err.log"
        assert "/path/to/wardrobe-scout/.venv/bin/python" in repo_plist_data["ProgramArguments"]
        assert "/path/to/wardrobe-scout/scripts/daily_scrape.py" in repo_plist_data["ProgramArguments"]
        assert repo_plist_data["WorkingDirectory"] == "/path/to/wardrobe-scout"
        home_needle = "/" + "Users" + "/"
        assert home_needle not in repo_scraper_plist.read_text(encoding="utf-8")

        live_scraper_plist = Path.home() / "Library" / "LaunchAgents" / "com.wardrobescout.scraper.plist"
        if live_scraper_plist.is_file():
            with open(live_scraper_plist, "rb") as pf:
                live_plist_data = plistlib.load(pf)
            assert live_plist_data["Label"] == "com.wardrobescout.scraper"
            assert live_plist_data["RunAtLoad"] is False
            assert live_plist_data["StartCalendarInterval"] == {"Hour": 7, "Minute": 30}
            assert str(ROOT / ".venv" / "bin" / "python") in live_plist_data["ProgramArguments"]
            assert str(ROOT / "scripts" / "daily_scrape.py") in live_plist_data["ProgramArguments"]

    return "Product.last_seen preservation, OOS reconciliation, 12h PriceHistory dedupe & daily scraper plist OK"


# ------------------------------------------------------------------ Check 17
@check("Daily Deals feed hygiene (Owned/Wishlist/Passed exclusion), Pass & Teach rules, Rocchio -0.35 & match_reason pills")
def _():
    import html as html_lib
    import google.genai as real_genai

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        paths = _copy_workspace_to_temp(td_path)
        vis = get_vision_engine()

        # (a) Verify LearnedPreferenceRule auto-migration and offline + Gemini Flash-Lite Pass parsing
        prev_key = os.environ.pop("GEMINI_API_KEY", None)
        try:
            reset_gemini_cooldown()
            rules_poly_qz = parse_pass_feedback_reason(
                "wrong_fabric",
                "don't like quarter zips in polyester",
                {"title": "Tech Quarter-Zip Pullover", "brand": "Castore", "category": "knitwear_top", "fabric": "100% Polyester"},
                api_key="",
            )
            assert any(
                r["rule_type"] == "avoid_trait" and r["target_value"] == "quarter zip + polyester"
                for r in rules_poly_qz
            ), rules_poly_qz

            rules_back = parse_pass_feedback_reason(
                "big_logo",
                "too loud on the back",
                {"title": "Graphic Tee", "brand": "Hollister", "category": "tshirt"},
                api_key="",
            )
            assert any(
                r["rule_type"] == "avoid_trait" and r["target_value"] == "back graphic"
                for r in rules_back
            ), rules_back

            # Mocked Gemini Flash-Lite path verifies 10s timeout + structured output
            captured_gemini: list[dict] = []
            orig_client_cls = real_genai.Client

            class _PassSpyClient:
                def __init__(self, *, api_key=None, http_options=None, **kwargs):
                    captured_gemini.append({"api_key": api_key, "http_options": http_options})
                    self.models = SimpleNamespace(generate_content=self._gen)

                def _gen(self, *, model, contents, config):
                    del contents, config
                    captured_gemini[-1]["model"] = model
                    return SimpleNamespace(
                        text='{"rules":[{"rule_type":"avoid_trait","target_value":"quarter zip + polyester","weight":-16.0}]}'
                    )

                def close(self):
                    return None

            try:
                real_genai.Client = _PassSpyClient  # type: ignore[misc]
                rules_gem = parse_pass_feedback_reason(
                    "",
                    "don't like quarter zips in polyester",
                    {"title": "Tech Quarter-Zip", "brand": "Castore", "fabric": "100% Polyester"},
                    api_key="spy-key",
                )
                assert len(captured_gemini) == 1
                assert captured_gemini[0]["model"] == DEFAULT_GEMINI_LITE_MODEL
                assert captured_gemini[0]["http_options"].timeout == 10_000
                assert rules_gem == [
                    {
                        "rule_type": "avoid_trait",
                        "target_value": "quarter zip + polyester",
                        "weight": -16.0,
                        "source_text": "don't like quarter zips in polyester",
                    }
                ], rules_gem
            finally:
                real_genai.Client = orig_client_cls  # type: ignore[misc]
        finally:
            if prev_key is not None:
                os.environ["GEMINI_API_KEY"] = prev_key

        # (b) Seed isolated workspace DB to test exclusion, rule scoring, Rocchio -0.35, HTMX dismiss & match_reason
        eng = init_db(paths["db_path"])
        try:
            cols = {c["name"] for c in inspect(eng).get_columns("learned_preference_rules")}
            assert {"id", "rule_type", "target_value", "source_text", "weight", "created_at"} <= cols, cols

            dim = 768
            v_pos = np.zeros(dim, dtype=np.float32)
            v_pos[0] = 1.0
            v_reject = np.zeros(dim, dtype=np.float32)
            v_reject[1] = 1.0
            v_reject_b = np.zeros(dim, dtype=np.float32)
            v_reject_b[0] = 0.2
            v_reject_b[1] = float(np.sqrt(1.0 - 0.04))

            with Session(eng) as s:
                s.query(PriceHistory).delete()
                s.query(UserFeedback).delete()
                s.query(LearnedPreferenceRule).delete()
                s.query(WardrobeItem).delete()
                s.query(Product).delete()
                s.flush()

                # Benchmark wardrobe anchor (5-star Crew Clothing knitwear) + another item to match by URL/title
                wi_crew = WardrobeItem(
                    name="Padstow Merino Half-Zip",
                    brand="Crew Clothing",
                    category="knitwear_top",
                    size_label="M",
                    fit_rating=5,
                    fit_feedback="ideal",
                    rating=5,
                    is_benchmark=False,
                    use_as_visual_anchor=True,
                    embedding=l2_normalize(v_pos).tobytes(),
                )
                wi_url_only = WardrobeItem(
                    name="Unrelated Local Label",
                    brand="OtherLabel",
                    category="shirts",
                    size_label="M",
                    rating=4,
                    notes="Bought from https://www.crewclothing.co.uk/products/owned-by-url?variant=999",
                    use_as_visual_anchor=False,
                )
                wi_brand_title = WardrobeItem(
                    name="Signature Oxford Shirt!",
                    brand="Crew Clothing",
                    category="shirts",
                    size_label="M",
                    rating=4,
                    use_as_visual_anchor=False,
                )
                s.add_all([wi_crew, wi_url_only, wi_brand_title])

                p_fresh_merino = Product(
                    url="https://crewclothing.co.uk/products/fresh-merino-quarter-zip",
                    source_name="Crew Clothing Mens Sale",
                    brand="Crew Clothing",
                    title="Fresh Merino Quarter-Zip Jumper",
                    category="knitwear_top",
                    gender="mens",
                    fabric="100% Cotton & Merino",
                    current_price=48.0,
                    rrp=95.0,
                    sizes_available=["S", "M", "L"],
                    in_stock=True,
                    embedding=l2_normalize(v_pos).tobytes(),
                )
                p_poly_qz_target = Product(
                    url="https://castore.com/products/reject-poly-quarter-zip",
                    source_name="Castore Steal of the Day",
                    brand="Castore",
                    title="Pro Performance Quarter-Zip Pullover",
                    category="knitwear_top",
                    gender="mens",
                    fabric="100% Polyester",
                    current_price=40.0,
                    rrp=80.0,
                    sizes_available=["M", "L"],
                    in_stock=True,
                    embedding=l2_normalize(v_reject).tobytes(),
                )
                p_poly_qz_future = Product(
                    url="https://castore.com/products/future-poly-quarter-zip",
                    source_name="Castore Steal of the Day",
                    brand="Castore",
                    title="Apex Quarter Zip Fleece Top",
                    category="knitwear_top",
                    gender="mens",
                    fabric="100% Polyester",
                    current_price=42.0,
                    rrp=85.0,
                    sizes_available=["M", "L"],
                    in_stock=True,
                    embedding=l2_normalize(v_reject_b).tobytes(),
                )
                p_poly_tee_safe = Product(
                    url="https://castore.com/products/safe-poly-tee",
                    source_name="Castore Steal of the Day",
                    brand="Castore",
                    title="Lightweight Training T-Shirt",
                    category="tshirt",
                    gender="mens",
                    fabric="100% Polyester",
                    current_price=20.0,
                    rrp=40.0,
                    sizes_available=["M"],
                    in_stock=True,
                    embedding=l2_normalize(v_pos).tobytes(),
                )
                p_owned_fb = Product(
                    url="https://example.com/p/owned-via-feedback",
                    source_name="Reiss Sale",
                    brand="Reiss",
                    title="Owned Feedback Blazer",
                    category="outerwear",
                    gender="mens",
                    current_price=120.0,
                    rrp=240.0,
                    sizes_available=["M"],
                    in_stock=True,
                )
                p_owned_url = Product(
                    url="http://crewclothing.co.uk/products/owned-by-url/",
                    source_name="Crew Clothing Mens Sale",
                    brand="Crew Clothing",
                    title="Owned By Normalized URL Chino",
                    category="chinos",
                    gender="mens",
                    current_price=45.0,
                    rrp=75.0,
                    sizes_available=["32x30"],
                    in_stock=True,
                )
                p_owned_bt = Product(
                    url="https://example.com/p/owned-by-brand-title",
                    source_name="Crew Clothing Mens Sale",
                    brand="  crew clothing ",
                    title="Signature Oxford Shirt",
                    category="shirts",
                    gender="mens",
                    current_price=35.0,
                    rrp=65.0,
                    sizes_available=["M"],
                    in_stock=True,
                )
                p_saved_wl = Product(
                    url="https://example.com/p/wishlist-saved-coat",
                    source_name="Reiss Sale",
                    brand="Reiss",
                    title="Saved Wishlist Wool Overcoat",
                    category="outerwear",
                    gender="mens",
                    current_price=140.0,
                    rrp=280.0,
                    sizes_available=["M"],
                    in_stock=True,
                )
                p_passed = Product(
                    url="https://example.com/p/already-passed-hoodie",
                    source_name="Gymshark Outlet",
                    brand="Gymshark",
                    title="Already Passed Hoodie",
                    category="hoodie_sweatshirt",
                    gender="mens",
                    current_price=28.0,
                    rrp=55.0,
                    sizes_available=["M"],
                    in_stock=True,
                )
                s.add_all(
                    [
                        p_fresh_merino,
                        p_poly_qz_target,
                        p_poly_qz_future,
                        p_poly_tee_safe,
                        p_owned_fb,
                        p_owned_url,
                        p_owned_bt,
                        p_saved_wl,
                        p_passed,
                    ]
                )
                s.flush()
                s.add_all(
                    [
                        UserFeedback(product_id=p_owned_fb.id, action=FeedbackAction.OWNED),
                        UserFeedback(product_id=p_saved_wl.id, action=FeedbackAction.SAVE),
                        UserFeedback(product_id=p_passed.id, action=FeedbackAction.PASS, reason="too_boxy"),
                    ]
                )
                s.commit()

                cfg_now = load_all_configs(paths["config_dir"])
                score_all_products(
                    s,
                    embed_missing=False,
                    anchor_dir=paths["anchor_dir"],
                    cache_path=paths["cache_path"],
                    vision_engine=vis,
                )
                s.commit()

                fresh_id = p_fresh_merino.id
                poly_target_id = p_poly_qz_target.id
                poly_future_id = p_poly_qz_future.id
                poly_tee_id = p_poly_tee_safe.id
                poly_future_g_before = float(p_poly_qz_future.goodness_score)
                fresh_merino_g_before = float(p_fresh_merino.goodness_score)
                poly_tee_g_before = float(p_poly_tee_safe.goodness_score)

                sp_fresh = score_product(
                    p_fresh_merino,
                    session=s,
                    profile=cfg_now.profile,
                    discounts_cfg=cfg_now.discounts,
                    sources_cfg=cfg_now.sources,
                    persist=False,
                )
                assert "5★" in sp_fresh.match_reason and "Crew Clothing" in sp_fresh.match_reason, sp_fresh.match_reason
                assert "Your size M" in sp_fresh.match_reason, sp_fresh.match_reason
        finally:
            eng.dispose()

        with _ScopedAppWorkspace(paths):
            with TestClient(app) as client:
                # 1) Default GET / and GET /deals exclude Owned, Wishlist-saved, and Passed items
                for route in ("/", "/deals"):
                    resp = client.get(route)
                    assert resp.status_code == 200
                    body = html_lib.unescape(resp.text)
                    assert "Show Saved / Passed" in body
                    assert "Fresh Merino Quarter-Zip Jumper" in body
                    assert "Pro Performance Quarter-Zip Pullover" in body
                    assert "Owned Feedback Blazer" not in body
                    assert "Owned By Normalized URL Chino" not in body
                    assert "Signature Oxford Shirt" not in body
                    assert "Saved Wishlist Wool Overcoat" not in body
                    assert "Already Passed Hoodie" not in body
                    # Transparent match_reason pill rendered on deal cards
                    assert "data-match-reason" in body
                    assert "Matches your 5★ Crew Clothing" in body
                    # All 8 new Pass & Teach quick-tap labels + input present
                    for label in (
                        "Too Slim / Tight",
                        "Too Boxy / Oversized",
                        "Wrong Fabric",
                        "Colour / Pattern",
                        "Big Logo / Graphic",
                        "Overpriced",
                        "Already Have Similar",
                        "Not My Style",
                        "Pass & Teach",
                    ):
                        assert label in body, f"Missing Pass UI label {label!r}"

                # 2) include_hidden=1 restores Owned, Saved, and Passed items
                resp_hidden = client.get("/deals", params={"include_hidden": "1"})
                assert resp_hidden.status_code == 200
                hidden_body = html_lib.unescape(resp_hidden.text)
                for hidden_title in (
                    "Owned Feedback Blazer",
                    "Owned By Normalized URL Chino",
                    "Signature Oxford Shirt",
                    "Saved Wishlist Wool Overcoat",
                    "Already Passed Hoodie",
                ):
                    assert hidden_title in hidden_body, f"Expected {hidden_title!r} when include_hidden=1"

                # 3) HTMX Pass & Teach with plain-English note dismisses card, persists LearnedPreferenceRule,
                #    strengthens Rocchio repulsion (-0.35), and lowers future matching garment scores immediately
                prev_key = os.environ.pop("GEMINI_API_KEY", None)
                try:
                    with Session(app.state.engine) as s:
                        lw_before = s.scalar(select(LearnedWeights).where(LearnedWeights.name == "default"))
                        centroid_before = bytes_to_embedding(lw_before.taste_embedding)

                    pass_resp = client.post(
                        f"/api/feedback/{poly_target_id}",
                        data={
                            "action": "pass",
                            "reason": "wrong_fabric",
                            "reason_text": "don't like quarter zips in polyester",
                            "dismiss": "1",
                            "include_hidden": "0",
                        },
                    )
                    assert pass_resp.status_code == 200
                    assert 'data-dismissed-card="true"' in pass_resp.text
                    assert "hx-swap-oob" in pass_resp.text

                    # Verify passed card is now excluded from default /deals
                    after_deals = html_lib.unescape(client.get("/deals").text)
                    assert "Pro Performance Quarter-Zip Pullover" not in after_deals

                    # Verify LearnedPreferenceRule created, matching polyester quarter-zip dropped sharply,
                    # while merino quarter-zip and polyester t-shirt were NOT penalized by the compound rule
                    with Session(app.state.engine) as s:
                        rules = load_learned_preference_rules(s)
                        assert any(
                            r.rule_type == "avoid_trait" and r.target_value == "quarter zip + polyester"
                            for r in rules
                        ), rules
                        poly_future_now = s.get(Product, poly_future_id)
                        fresh_now = s.get(Product, fresh_id)
                        poly_tee_now = s.get(Product, poly_tee_id)
                        assert poly_future_now.goodness_score <= poly_future_g_before - 12.0, (
                            poly_future_g_before,
                            poly_future_now.goodness_score,
                        )
                        assert any("Pass Rule: Avoid quarter zip + polyester" in t for t in (poly_future_now.tags or []))
                        assert not any("Pass Rule:" in t for t in (fresh_now.tags or []))
                        assert not any("Pass Rule:" in t for t in (poly_tee_now.tags or []))
                        assert fresh_now.goodness_score >= fresh_merino_g_before - 2.0
                        assert poly_tee_now.goodness_score >= poly_tee_g_before - 2.0

                        # Verify Rocchio repulsion pushed centroid away from rejected embedding (gamma=0.35)
                        lw_after = s.scalar(select(LearnedWeights).where(LearnedWeights.name == "default"))
                        centroid_after = bytes_to_embedding(lw_after.taste_embedding)
                        sim_before = cosine_similarity(centroid_before, v_reject)
                        sim_after = cosine_similarity(centroid_after, v_reject)
                        assert sim_after < sim_before - 0.15, (sim_before, sim_after)
                finally:
                    if prev_key is not None:
                        os.environ["GEMINI_API_KEY"] = prev_key

                # 4) Passing inside include_hidden=1 keeps card inline without dismissal
                r_keep = client.post(
                    f"/api/feedback/{fresh_id}",
                    data={
                        "action": "pass",
                        "reason": "overpriced",
                        "dismiss": "0",
                        "include_hidden": "1",
                    },
                )
                assert r_keep.status_code == 200
                assert "data-dismissed-card" not in r_keep.text
                assert "Passed (overpriced)" in r_keep.text

    return "Feed hygiene (Owned/Wishlist/Passed), Pass & Teach rules, Rocchio -0.35, HTMX dismiss & match_reason pills OK"


# ------------------------------------------------------------------ Check 18
@check("Brands & Sources Studio UI, LLM brand resolver, /api/brands/add & rule deletion")
def _():
    import html as html_lib

    prev_key = os.environ.pop("GEMINI_API_KEY", None)
    try:
        # (a) resolve_brand_and_subrange normalizes brand + sub-range names cleanly and probes feeds
        r_ms = resolve_brand_and_subrange("M&S Autograph", affinity="love", probe_urls=False)
        assert r_ms["canonical_brand"] == "M&S", r_ms
        assert r_ms["sub_range"] == "Autograph", r_ms
        assert r_ms["tier"] == "high_end_high_street", r_ms
        assert r_ms["suggested_boost"] == 12.0, r_ms
        assert len(r_ms["rationale"]) > 15, r_ms

        r_uni = resolve_brand_and_subrange("uniqlo airism", affinity="like", probe_urls=False)
        assert r_uni["canonical_brand"] == "Uniqlo", r_uni
        assert r_uni["sub_range"] == "AIRism", r_uni
        assert r_uni["tier"] == "value_staple", r_uni
        assert r_uni["suggested_boost"] == 6.0, r_uni

        r_perc = resolve_brand_and_subrange("Percival", affinity="love", probe_urls=False)
        assert r_perc["canonical_brand"] == "Percival", r_perc
        assert r_perc["sub_range"] == "", r_perc
        assert r_perc["tier"] == "high_end_high_street", r_perc

        r_acg = resolve_brand_and_subrange("Nike ACG", affinity="love", probe_urls=False)
        assert r_acg["canonical_brand"] == "Nike", r_acg
        assert r_acg["sub_range"] == "ACG", r_acg
        assert r_acg["tier"] == "specialist_sport", r_acg

        def _mock_transport(request: httpx.Request) -> httpx.Response:
            url = str(request.url)
            if url == "https://waxlondon.com/collections/mens-sale/products.json?limit=1":
                return httpx.Response(200, json={"products": [{"id": 101, "title": "Whiting Overshirt"}]})
            return httpx.Response(404, text="Not found")

        with httpx.Client(transport=httpx.MockTransport(_mock_transport), timeout=4.0) as mock_http:
            r_wax = resolve_brand_and_subrange(
                "Wax London", affinity="love", probe_urls=True, http_client=mock_http
            )
        assert r_wax["canonical_brand"] == "Wax London", r_wax
        assert r_wax["sub_range"] == "", r_wax
        assert r_wax["tier"] == "high_end_high_street", r_wax
        assert r_wax["suggested_boost"] == 12.0, r_wax
        assert any(
            c["scrape_type"] == "shopify_or_crawl"
            and c["url"] == "https://waxlondon.com/collections/mens-sale"
            and c["verified"] is True
            for c in r_wax["candidate_sale_urls"]
        ), r_wax["candidate_sale_urls"]

        with tempfile.TemporaryDirectory() as td:
            paths = _copy_workspace_to_temp(Path(td))
            eng = init_db(paths["db_path"])
            try:
                cfg_init = load_all_configs(paths["config_dir"])
                with Session(eng) as s:
                    wax_prod = Product(
                        url="https://waxlondon.com/products/whiting-overshirt-navy",
                        source_name="Wax London Mens Sale",
                        brand="Wax London",
                        title="Whiting Overshirt Navy",
                        category="outerwear",
                        gender="mens",
                        fabric="100% Cotton",
                        sizes_available=["M", "L"],
                        current_price=65.0,
                        rrp=130.0,
                        currency="GBP",
                        in_stock=True,
                        tags=[],
                    )
                    s.add(wax_prod)
                    temp_rule = LearnedPreferenceRule(
                        rule_type="avoid_trait",
                        target_value="overshirt",
                        source_text="avoid overshirts for this test",
                        weight=-14.0,
                    )
                    s.add(temp_rule)
                    s.flush()
                    score_product(
                        wax_prod,
                        session=s,
                        profile=cfg_init.profile,
                        discounts_cfg=cfg_init.discounts,
                        sources_cfg=cfg_init.sources,
                        learned_rules=[temp_rule],
                        persist=True,
                    )
                    wax_id = wax_prod.id
                    rule_id = temp_rule.id
                    g_initial = float(wax_prod.goodness_score)
                    s.commit()
            finally:
                eng.dispose()

            with _ScopedAppWorkspace(paths):
                with TestClient(app) as client:
                    # (b) POST /api/brands/add updates profile.yaml and immediately re-scores products
                    r_add = client.post(
                        "/api/brands/add",
                        json={"user_input": "Wax London", "affinity": "love", "add_source": False},
                    )
                    assert r_add.status_code == 200, r_add.text
                    add_data = r_add.json()
                    assert add_data["ok"] is True
                    assert add_data["affinity"]["brand"] == "Wax London"
                    assert add_data["affinity"]["boost"] == 12.0

                    prof_after_add = load_all_configs(paths["config_dir"]).profile
                    wax_rule = next(
                        (a for a in prof_after_add.brand_affinities if a.brand == "Wax London"),
                        None,
                    )
                    assert wax_rule is not None and wax_rule.sentiment == "love" and wax_rule.boost == 12.0

                    with Session(app.state.engine) as s:
                        wax_now = s.get(Product, wax_id)
                        g_after_brand = float(wax_now.goodness_score)
                        assert g_after_brand >= g_initial + 10.0, (g_initial, g_after_brand)
                        assert any("Loved Brand: Wax London" in t for t in (wax_now.tags or [])), wax_now.tags

                    # (d) GET /sources renders all four studio sections + top nav Brands & Sources link
                    studio_resp = client.get("/sources")
                    assert studio_resp.status_code == 200
                    studio_html = html_lib.unescape(studio_resp.text)
                    assert 'href="/sources"' in studio_html
                    assert "Brands & Sources" in studio_html
                    assert "Add Brand or Sub-Range" in studio_html
                    assert "Your Preferred & Surfaced Brands" in studio_html
                    assert "Why Each Brand Is Shown" in studio_html
                    assert "Scraped Websites & Feed Health" in studio_html
                    assert "Active Pass & Teach Rules" in studio_html
                    assert "Wax London" in studio_html
                    assert "Pinned Love (+12)" in studio_html
                    assert "avoid overshirts for this test" in studio_html
                    assert "Shopify JSON" in studio_html
                    assert "SPA Browser" in studio_html

                    # Also confirm top nav across other tabs points to Brands & Sources
                    deals_html = html_lib.unescape(client.get("/deals").text)
                    assert 'href="/sources"' in deals_html and "Brands & Sources" in deals_html

                    # (c) DELETE /api/learned-rules/{rule_id} removes learned rule and re-scores
                    r_del_rule = client.delete(f"/api/learned-rules/{rule_id}")
                    assert r_del_rule.status_code == 200, r_del_rule.text
                    assert r_del_rule.json()["deleted_id"] == rule_id
                    with Session(app.state.engine) as s:
                        assert s.get(LearnedPreferenceRule, rule_id) is None
                        wax_after_rule_del = s.get(Product, wax_id)
                        g_after_rule_del = float(wax_after_rule_del.goodness_score)
                        assert g_after_rule_del >= g_after_brand + 10.0, (g_after_brand, g_after_rule_del)

                    # Also verify DELETE /api/brands/affinity cleanly removes affinity and re-scores
                    r_del_aff = client.delete("/api/brands/affinity", params={"brand": "Wax London"})
                    assert r_del_aff.status_code == 200, r_del_aff.text
                    prof_after_del = load_all_configs(paths["config_dir"]).profile
                    assert not any(a.brand == "Wax London" for a in prof_after_del.brand_affinities)
                    with Session(app.state.engine) as s:
                        wax_after_aff_del = s.get(Product, wax_id)
                        assert float(wax_after_aff_del.goodness_score) <= g_after_rule_del - 10.0
    finally:
        if prev_key is not None:
            os.environ["GEMINI_API_KEY"] = prev_key

    return "resolve_brand_and_subrange, POST /api/brands/add, DELETE /api/brands/affinity, DELETE /api/learned-rules/{id} & GET /sources Studio OK"


# ------------------------------------------------------------------ Check 19
@check("Design System specification, workspace skill, CSS tokens & GET /design-system specimen")
def _():
    ds_md = ROOT / "DESIGN_SYSTEM.md"
    assert ds_md.is_file(), "Missing DESIGN_SYSTEM.md"
    ds_text = ds_md.read_text(encoding="utf-8")
    for required in (
        "#FAF8F5",
        "#FFFFFF",
        "#F3EFEA",
        "#E5E0D8",
        "#18181B",
        "#57534E",
        "#1B2A4A",
        "#111C33",
        "Newsreader",
        "Plus Jakarta Sans",
        "0 12px 32px -8px rgba(24, 24, 27, 0.12)",
        "hx-*",
    ):
        assert required in ds_text, f"DESIGN_SYSTEM.md missing {required}"

    skill_md = ROOT / ".agents" / "skills" / "wardrobe-design-system" / "SKILL.md"
    assert skill_md.is_file(), "Missing .agents/skills/wardrobe-design-system/SKILL.md"
    skill_text = skill_md.read_text(encoding="utf-8")
    assert skill_text.startswith("---\n"), "SKILL.md missing YAML frontmatter"
    assert "name: wardrobe-design-system" in skill_text
    assert "description:" in skill_text

    rules_text = (ROOT / "AGENT_RULES.md").read_text(encoding="utf-8")
    assert "DESIGN_SYSTEM.md" in rules_text
    assert ".agents/skills/wardrobe-design-system/SKILL.md" in rules_text

    tokens_css = ROOT / "app" / "static" / "css" / "design_tokens.css"
    assert tokens_css.is_file(), "Missing app/static/css/design_tokens.css"
    css_text = tokens_css.read_text(encoding="utf-8")
    for required_tok in (
        "--ws-bg-canvas: #FAF8F5",
        "--ws-bg-surface: #FFFFFF",
        "--ws-bg-subtle: #F3EFEA",
        "--ws-border: #E5E0D8",
        "--ws-ink-primary: #18181B",
        "--ws-ink-secondary: #57534E",
        "--ws-accent: #1B2A4A",
        "--ws-accent-hover: #111C33",
        "--ws-font-display:",
        "Newsreader",
        "--ws-font-sans:",
        "Plus Jakarta Sans",
        "--ws-radius-control: 6px",
        "--ws-radius-card: 12px",
        "--ws-radius-pill: 9999px",
        "--ws-shadow-float: 0 12px 32px -8px rgba(24, 24, 27, 0.12)",
        "--ws-space-4: 4px",
        "--ws-space-64: 64px",
        "--ws-text-12: 12px",
        "--ws-text-36: 36px",
    ):
        assert required_tok in css_text, f"design_tokens.css missing {required_tok}"
    assert "prefers-color-scheme: dark" not in css_text.lower()
    assert re.search(r"\b(Inter|Roboto|Arial|Space Grotesk)\b", css_text, re.I) is None, (
        "Banned font reference found in design_tokens.css"
    )

    with tempfile.TemporaryDirectory() as td:
        paths = _copy_workspace_to_temp(Path(td))
        with _ScopedAppWorkspace(paths):
            with TestClient(app) as client:
                css_resp = client.get("/static/css/design_tokens.css")
                assert css_resp.status_code == 200
                assert "--ws-accent" in css_resp.text and "#1B2A4A" in css_resp.text

                ds_resp = client.get("/design-system")
                assert ds_resp.status_code == 200
                html_text = ds_resp.text
                assert "/static/css/design_tokens.css" in html_text
                for expected in (
                    "Newsreader",
                    "Plus Jakarta Sans",
                    "#1B2A4A",
                    "Unicorn",
                    "Grail",
                    "Steal",
                    "Open Specimen Modal",
                    "Toggle Floating Popover",
                ):
                    assert expected in html_text, f"/design-system missing {expected}"
                assert re.search(
                    r"font-family\s*:[^;\"'\n]*(?:Inter|Roboto|Arial|Space Grotesk)",
                    html_text,
                    re.I,
                ) is None, "Banned font declaration found in /design-system HTML"
                assert "prefers-color-scheme: dark" not in html_text.lower()

    return "DESIGN_SYSTEM.md, SKILL.md, AGENT_RULES.md, design_tokens.css & GET /design-system OK"


# ------------------------------------------------------------------ Check 20
@check("Design System rollout across all app routes (tokens, zero banned fonts/gradients/dark-mode, HTMX hooks intact)")
def _():
    banned_fonts_re = re.compile(r"\b(Inter|Roboto|Arial|Space Grotesk)\b", re.I)
    legacy_gradient_re = re.compile(
        r"(bg-gradient-|linear-gradient|radial-gradient|<linearGradient|background-clip\s*:\s*text)",
        re.I,
    )
    dark_utility_re = re.compile(r'(?:^|[\s"\'])dark:')

    with tempfile.TemporaryDirectory() as td:
        paths = _copy_workspace_to_temp(Path(td))
        with _ScopedAppWorkspace(paths):
            with TestClient(app) as client:
                for route in ("/deals", "/wardrobe", "/wishlist", "/sources", "/profile", "/scout"):
                    resp = client.get(route)
                    assert resp.status_code == 200, f"{route} returned {resp.status_code}"
                    html_text = resp.text

                    assert "/static/css/design_tokens.css" in html_text, f"{route} missing design_tokens.css"
                    assert "Newsreader" in html_text, f"{route} missing Newsreader font"
                    assert "Plus+Jakarta+Sans" in html_text or "Plus Jakarta Sans" in html_text, (
                        f"{route} missing Plus Jakarta Sans font"
                    )
                    assert "ws-light-only" in html_text, f"{route} missing ws-light-only"
                    assert "ws-page" in html_text, f"{route} missing ws-page"

                    m_font = banned_fonts_re.search(html_text)
                    assert m_font is None, f"{route} contains banned font name: {m_font.group(0)!r}"

                    m_grad = legacy_gradient_re.search(html_text)
                    assert m_grad is None, f"{route} contains legacy gradient: {m_grad.group(0)!r}"

                    assert "prefers-color-scheme: dark" not in html_text.lower(), (
                        f"{route} contains prefers-color-scheme: dark"
                    )
                    m_dark = dark_utility_re.search(html_text)
                    assert m_dark is None, f"{route} contains dark: utility class: {m_dark.group(0)!r}"

                    assert 'id="nav-vfm-weights"' in html_text, f"{route} missing #nav-vfm-weights"
                    assert 'hx-post="/api/sync"' in html_text, f"{route} missing Sync & Rescore hx-post"
                    if route == "/wishlist":
                        assert 'id="wishlist-count-badge"' in html_text, "/wishlist missing #wishlist-count-badge"

    return "/deals, /wardrobe, /wishlist, /sources, /profile & /scout Design System rollout OK"


# ------------------------------------------------------------------ Check 21
@check("Public repo hygiene: .gitignore, *.example.yaml auto-bootstrap, lifecycle scripts, README.md & ? Guide modal")
def _():
    import subprocess

    # 1. Verify .gitignore ignores sensitive/local files while preserving templates
    ignored_samples = [
        ".env",
        "data/wardrobe.db",
        "data/inspector_cache.sqlite",
        "data/anchor_images/a.png",
        "data/wishlist_images/w.png",
        "backups/wardrobescout-backup-20261130-120000.tar.gz",
        "scripts/local.plist",
        "config/profile.yaml",
        "config/sources.yaml",
        "config/discounts.yaml",
    ]
    for rel in ignored_samples:
        res = subprocess.run(
            ["git", "check-ignore", "-q", rel],
            cwd=str(ROOT),
            check=False,
        )
        assert res.returncode == 0, f"Expected .gitignore to ignore {rel!r}"

    tracked_templates = [
        ".env.example",
        "config/profile.example.yaml",
        "config/sources.example.yaml",
        "config/discounts.example.yaml",
        "scripts/com.wardrobescout.app.plist",
        "scripts/com.wardrobescout.scraper.plist",
    ]
    for rel in tracked_templates:
        res = subprocess.run(
            ["git", "check-ignore", "-q", rel],
            cwd=str(ROOT),
            check=False,
        )
        assert res.returncode != 0, f"Template {rel!r} must NOT be gitignored"

    # 2. Verify git ls-files contains zero personal data/configs or local home paths
    ls_proc = subprocess.run(
        ["git", "ls-files"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    tracked_files = [line.strip() for line in ls_proc.stdout.splitlines() if line.strip()]
    forbidden_tracked = {
        ".env",
        "config/profile.yaml",
        "config/sources.yaml",
        "config/discounts.yaml",
    }
    for tf in tracked_files:
        assert tf not in forbidden_tracked, f"Personal/runtime file is still git-tracked: {tf}"
        assert not tf.startswith("data/"), f"Local data file is git-tracked: {tf}"
        assert not tf.startswith("backups/"), f"Backup file is git-tracked: {tf}"

    user_path_needle = "/Us" + "ers/"
    home_path_needle = "/ho" + "me/"
    for tf in tracked_files:
        fp = ROOT / tf
        if not fp.is_file():
            continue
        if fp.suffix in {".md", ".sh", ".plist", ".yaml", ".example"} or tf == ".env.example":
            txt = fp.read_text(encoding="utf-8", errors="ignore")
            assert user_path_needle not in txt, f"Tracked file {tf} leaks {user_path_needle}"
            assert home_path_needle not in txt, f"Tracked file {tf} leaks {home_path_needle}"

    # 3. Verify .env.example and *.example.yaml auto-bootstrap without overwriting
    env_example = (ROOT / ".env.example").read_text(encoding="utf-8")
    assert "GEMINI_API_KEY=" in env_example
    assert "WARDROBE_PORT=8420" in env_example

    with tempfile.TemporaryDirectory() as td:
        cfg_dir = Path(td) / "config"
        cfg_dir.mkdir(parents=True, exist_ok=True)
        for ex_name in ("profile.example.yaml", "sources.example.yaml", "discounts.example.yaml"):
            shutil.copy2(ROOT / "config" / ex_name, cfg_dir / ex_name)

        boot_cfg = load_all_configs(cfg_dir)
        assert (cfg_dir / "profile.yaml").is_file()
        assert (cfg_dir / "sources.yaml").is_file()
        assert (cfg_dir / "discounts.yaml").is_file()
        fp = deduce_fit_profile(boot_cfg.profile)
        assert not fp.conflicts, f"Starter profile.example.yaml produced fit conflicts: {fp.conflicts}"

        # Ensure existing runtime config is never overwritten on subsequent loads
        raw_prof = (cfg_dir / "profile.yaml").read_text(encoding="utf-8")
        assert "name: Owner" in raw_prof
        (cfg_dir / "profile.yaml").write_text(
            raw_prof.replace("name: Owner", "name: CustomTester", 1),
            encoding="utf-8",
        )
        reloaded = load_all_configs(cfg_dir)
        assert reloaded.profile.user.name == "CustomTester"

    # 4. Verify all 4 macOS lifecycle scripts exist, are executable, pass bash -n, and have required flags
    script_specs = {
        "install.sh": ("--no-daily-scrape", "127.0.0.1", "Wardrobe Scout.app", "init_db"),
        "backup.sh": ("--restore", "wardrobescout-backup-", "inspector_cache.sqlite"),
        "update.sh": ("backup.sh", "git pull --ff-only", "init_db", "launchctl kickstart -k"),
        "uninstall.sh": ("--purge-data", "com.wardrobescout.app.plist", "com.wardrobescout.scraper.plist", "Wardrobe Scout.app"),
    }
    for fname, tokens in script_specs.items():
        sp = ROOT / "scripts" / fname
        assert sp.is_file(), f"Missing lifecycle script: {sp}"
        assert os.access(sp, os.X_OK), f"Lifecycle script is not executable: {sp}"
        syn = subprocess.run(["bash", "-n", str(sp)], capture_output=True, text=True, check=False)
        assert syn.returncode == 0, f"bash -n failed on {fname}: {syn.stderr}"
        text = sp.read_text(encoding="utf-8")
        for tok in tokens:
            assert tok in text, f"{fname} missing {tok!r}"

    # 5. Verify README.md completeness
    readme_text = (ROOT / "README.md").read_text(encoding="utf-8")
    for token in (
        "Apple Silicon",
        "Intel",
        "Marqo-FashionSigLIP",
        "Gemini",
        "MLX",
        "90-day",
        "Pass & Teach",
        "./scripts/install.sh",
        "GEMINI_API_KEY",
        "./scripts/backup.sh",
        "--restore",
        "./scripts/update.sh",
        "./scripts/uninstall.sh",
        "--purge-data",
    ):
        assert token in readme_text, f"README.md missing {token!r}"

    # 6. Verify ? Guide modal in /deals obeys DESIGN_SYSTEM.md
    banned_fonts_re = re.compile(r"\b(Inter|Roboto|Arial|Space Grotesk)\b", re.I)
    legacy_gradient_re = re.compile(
        r"(bg-gradient-|linear-gradient|radial-gradient|<linearGradient|background-clip\s*:\s*text)",
        re.I,
    )
    dark_utility_re = re.compile(r'(?:^|[\s"\'])dark:')

    with tempfile.TemporaryDirectory() as td:
        paths = _copy_workspace_to_temp(Path(td))
        with _ScopedAppWorkspace(paths):
            with TestClient(app) as client:
                resp = client.get("/deals")
                assert resp.status_code == 200
                html_text = resp.text
                for expected in (
                    'id="open-guide-modal-btn"',
                    'id="guide-modal"',
                    "ws-float",
                    'role="dialog"',
                    'aria-modal="true"',
                    "My Wardrobe",
                    "Daily Deals",
                    "Wishlist",
                    "Brands &amp; Sources",
                ):
                    assert expected in html_text, f"/deals missing {expected!r}"
                assert banned_fonts_re.search(html_text) is None
                assert legacy_gradient_re.search(html_text) is None
                assert "prefers-color-scheme: dark" not in html_text.lower()
                assert dark_utility_re.search(html_text) is None

    return "Git hygiene, *.example.yaml bootstrap, 4 bash scripts, README.md & ? Guide modal OK"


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
