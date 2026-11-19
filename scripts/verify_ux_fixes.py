"""Verification for AI inspection timeout/fallback fixes, form simplification,
1-5 fit rating scale, unified note parsing, and full wardrobe item editing.

Run:  .venv/bin/python scripts/verify_ux_fixes.py
Exits non-zero on any failure.
"""

from __future__ import annotations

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
from PIL import Image, ImageDraw  # noqa: E402
from sqlalchemy import create_engine, inspect, select  # noqa: E402
from sqlalchemy.orm import Session  # noqa: E402

import app.ai_inspector as ai_inspector  # noqa: E402
import app.main as main_mod  # noqa: E402
from app.ai_inspector import (  # noqa: E402
    DEFAULT_GEMINI_MODEL,
    GEMINI_HTTP_TIMEOUT_MS,
    GEMINI_MODEL,
    NO_API_KEY_MESSAGE,
    inspect_garment_image,
    inspect_garment_url,
    is_screenshot_filename,
    reset_gemini_model_cache,
)
from app.config_loader import CONFIG_DIR, ProfileConfig, load_all_configs  # noqa: E402
from app.database import DEFAULT_DB_PATH, LearnedWeights, Product, WardrobeItem, init_db  # noqa: E402
from app.fit_engine import (  # noqa: E402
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
    learn_contextual_fabric_affinities,
    learn_styling_usage_preferences,
    parse_styling_usage_cues,
    parse_unified_wardrobe_notes,
    score_product,
)
from app.vision_engine import (  # noqa: E402
    DEFAULT_ANCHOR_DIR,
    DEFAULT_CACHE_PATH,
    bytes_to_embedding,
    cosine_similarity,
    get_vision_engine,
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
    assert DEFAULT_GEMINI_MODEL == "gemini-3.8-flash"
    assert GEMINI_MODEL == "gemini-3.8-flash"
    assert GEMINI_HTTP_TIMEOUT_MS == 10_000

    # Verify HttpOptions(timeout=10_000) is passed to genai.Client and ClientError(404) triggers discovery + retry
    import google.genai as real_genai
    from google.genai.errors import ClientError

    captured_clients: list[dict] = []
    orig_client_cls = real_genai.Client
    orig_cache_path = ai_inspector.GEMINI_MODEL_CACHE_PATH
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
            if model == "gemini-3.8-flash":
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
            reset_gemini_model_cache(clear_disk=True)

            real_genai.Client = _SpyClient  # type: ignore[misc]
            res_spy = inspect_garment_image(img_bytes, "reiss_merino.png", api_key="spy-key")
            assert res_spy.source == "gemini"
            assert res_spy.model_used == "gemini-3.8-flash"
            assert len(captured_clients) == 1
            opts = captured_clients[0]["http_options"]
            assert opts is not None and opts.timeout == 10_000

            real_genai.Client = orig_client_cls  # type: ignore[misc]
            healing_client = _SelfHealingSpyClient()
            res_heal = inspect_garment_image(
                img_bytes,
                "reiss_merino.png",
                api_key="spy-key",
                client=healing_client,
            )
            assert res_heal.source == "gemini"
            assert res_heal.model_used == "gemini-3.9-flash"
            assert healing_client.calls == ["gemini-3.8-flash", "gemini-3.9-flash"]
            assert healing_client.list_calls == 1
    finally:
        reset_gemini_model_cache(clear_disk=False)
        ai_inspector.GEMINI_MODEL_CACHE_PATH = orig_cache_path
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
            r_s = inspect_garment_image(img_bytes, s_fn, api_key="", use_vision_hints=False)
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
        time.sleep(1.0)
        return orig_img_fn(*args, **kwargs)

    def _slow_url(*args, **kwargs):
        time.sleep(1.0)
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

    return "Gemini models/HttpOptions(10s), no-key fast fallback, endpoint timeout & screenshot cleanup OK"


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
