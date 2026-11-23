"""Stage 2 verification: AI Garment Inspector, drag-and-drop auto-fill UI, and contextual fabric learning.

Run:  .venv/bin/python scripts/verify_stage2.py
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
import threading
import time
import traceback
import warnings
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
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
from app.ai_inspector import (  # noqa: E402
    DEFAULT_GEMINI_MODEL,
    ENV_PATH,
    GEMINI_MODEL,
    GEMINI_MODEL_CACHE_TTL_SECONDS,
    VALID_INSPECTOR_CATEGORIES,
    discover_best_flash_model,
    inspect_garment_image,
    inspect_garment_url,
    normalize_inspector_category,
    reset_gemini_model_cache,
)
from app.config_loader import CONFIG_DIR, load_all_configs  # noqa: E402
from app.database import DEFAULT_DB_PATH, Product, WardrobeItem, init_db  # noqa: E402
from app.fit_engine import (  # noqa: E402
    learn_fit_note_preferences,
    parse_collar_size,
    parse_fit_notes,
    parse_plain_english_size,
    parse_waist_inseam,
)
from app.ingestor import ScrapedProduct, SourceBlocked  # noqa: E402
from app.main import app  # noqa: E402
from app.scoring_engine import (  # noqa: E402
    learn_contextual_fabric_affinities,
    parse_sensory_signals,
    score_product,
)
from app.vision_engine import DEFAULT_ANCHOR_DIR, DEFAULT_CACHE_PATH  # noqa: E402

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


class _FakeGeminiModels:
    def __init__(
        self,
        payload: dict,
        *,
        fail_with: Exception | None = None,
        fail_by_model: dict[str, Exception] | None = None,
        available_models: list | None = None,
    ):
        self.payload = payload
        self.fail_with = fail_with
        self.fail_by_model = fail_by_model or {}
        self.available_models = list(available_models) if available_models is not None else []
        self.calls: list[dict] = []
        self.list_calls: int = 0

    def generate_content(self, *, model, contents, config):
        self.calls.append({"model": model, "contents": contents, "config": config})
        if model in self.fail_by_model:
            raise self.fail_by_model[model]
        if self.fail_with is not None:
            raise self.fail_with
        return SimpleNamespace(text=json.dumps(self.payload), parsed=None)

    def list(self, **kwargs):
        del kwargs
        self.list_calls += 1
        return list(self.available_models)


class _FakeGeminiClient:
    def __init__(
        self,
        payload: dict,
        *,
        fail_with: Exception | None = None,
        fail_by_model: dict[str, Exception] | None = None,
        available_models: list | None = None,
    ):
        self.models = _FakeGeminiModels(
            payload,
            fail_with=fail_with,
            fail_by_model=fail_by_model,
            available_models=available_models,
        )


# ------------------------------------------------------------------ Check 1
@check("Gemini Flash self-healing discovery, .env override, structured extraction & privacy isolation")
def _():
    assert ENV_PATH == ROOT / ".env"
    assert DEFAULT_GEMINI_MODEL == "gemini-3.5-flash-lite"
    assert GEMINI_MODEL == "gemini-3.5-flash-lite"

    inspector_src = (ROOT / "app" / "ai_inspector.py").read_text(encoding="utf-8")
    assert "gemini-2." + "5-flash" not in inspector_src
    assert "gemini-2." + "0-flash" not in inspector_src

    cfg = load_all_configs()
    img_bytes = _png_bytes((24, 38, 72), (210, 210, 210))

    img_payload = {
        "title": "Autograph Extra-Fine Merino Half-Zip",
        "brand": "M&S",
        "sub_range": "Autograph",
        "category": "knitwear_top",
        "estimated_size": "M",
        "fabric_composition": "100% Extra-Fine Merino Wool",
        "description": "Lightweight fine-gauge merino knit with clean mock collar.",
        "title_confidence": 94,
        "brand_confidence": 96,
        "category_confidence": 95,
        "size_confidence": 62,
        "fabric_confidence": 88,
        "reasoning_notes": "Neck label visible; fine rib gauge indicates merino knitwear.",
    }

    orig_cache_path = ai_inspector.GEMINI_MODEL_CACHE_PATH
    orig_inspector_cache = ai_inspector.INSPECTOR_CACHE_PATH
    orig_vlm_auto = ai_inspector.LOCAL_VLM_AUTO_DOWNLOAD
    prev_model_env = os.environ.pop("GEMINI_MODEL", None)
    try:
        with tempfile.TemporaryDirectory() as td:
            temp_cache = Path(td) / ".gemini_model_cache.json"
            ai_inspector.GEMINI_MODEL_CACHE_PATH = temp_cache
            ai_inspector.INSPECTOR_CACHE_PATH = Path(td) / "inspector_cache.sqlite"
            ai_inspector.LOCAL_VLM_AUTO_DOWNLOAD = False
            ai_inspector.reset_gemini_cooldown()
            reset_gemini_model_cache(clear_disk=True)

            # 1) Default model ("gemini-3.5-flash-lite") succeeds without hitting models.list()
            fake_img_client = _FakeGeminiClient(img_payload)
            res_img = inspect_garment_image(
                img_bytes,
                "autograph_half_zip.png",
                api_key="fake-key",
                client=fake_img_client,
                auto_enrich=False,
                use_cache=False,
            )
            assert res_img.source == "gemini"
            assert res_img.model_used == "gemini-3.5-flash-lite"
            assert res_img.title == "Autograph Extra-Fine Merino Half-Zip"
            assert res_img.brand == "M&S" and res_img.sub_range == "Autograph"
            assert res_img.brand_display == "M&S Autograph"
            assert res_img.category == "knitwear_top"
            assert res_img.estimated_size == "M"
            assert res_img.fabric_confidence == 88
            assert res_img.size_confidence == 62
            assert "Extra-Fine Merino" in res_img.fabric_summary
            assert fake_img_client.models.calls[0]["model"] == "gemini-3.5-flash-lite"
            assert fake_img_client.models.list_calls == 0

            # 2) Optional GEMINI_MODEL override in .env / environment is honored
            os.environ["GEMINI_MODEL"] = "gemini-4.1-flash"
            ovr_client = _FakeGeminiClient(img_payload)
            res_ovr = inspect_garment_image(
                img_bytes,
                "autograph_half_zip.png",
                api_key="fake-key",
                client=ovr_client,
                auto_enrich=False,
                use_cache=False,
            )
            assert res_ovr.source == "gemini"
            assert res_ovr.model_used == "gemini-4.1-flash"
            assert [c["model"] for c in ovr_client.models.calls] == ["gemini-4.1-flash"]
            os.environ.pop("GEMINI_MODEL", None)

            # 3) 404 NOT_FOUND -> automatic client.models.list() discovery + single retry + 24h cache
            discovered_catalog = [
                SimpleNamespace(name="models/gemini-4.5-flash-embedding", supported_actions=["embedContent"]),
                SimpleNamespace(name="models/gemini-4.5-flash-native-audio-preview", supported_actions=["generateContent"]),
                SimpleNamespace(name="models/gemini-4.5-flash-preview-tts", supported_actions=["generateContent"]),
                SimpleNamespace(name="models/gemini-4.5-flash-live-001", supported_actions=["generateContent"]),
                SimpleNamespace(name="models/gemini-4.5-pro", supported_actions=["generateContent"]),
                SimpleNamespace(name="models/gemini-5.0-flash", supported_actions=["embedContent"]),
                SimpleNamespace(name="models/gemini-4.9-flash", supported_actions=["generateContent"], deprecated=True),
                SimpleNamespace(name="models/gemini-3.9-flash-lite", supported_actions=["generateContent"]),
                SimpleNamespace(name="models/gemini-3.9-flash", supported_actions=["generateContent"]),
                SimpleNamespace(name="models/gemini-3.5-flash", supported_actions=["generateContent"]),
            ]
            fb_client = _FakeGeminiClient(
                img_payload,
                fail_by_model={"gemini-3.5-flash-lite": RuntimeError("404 NOT_FOUND models/gemini-3.5-flash-lite")},
                available_models=discovered_catalog,
            )
            res_fb = inspect_garment_image(
                img_bytes,
                "autograph_half_zip.png",
                api_key="fake-key",
                client=fb_client,
                auto_enrich=False,
                use_cache=False,
            )
            assert res_fb.source == "gemini"
            assert res_fb.model_used == "gemini-3.9-flash"
            assert [c["model"] for c in fb_client.models.calls] == [
                "gemini-3.5-flash-lite",
                "gemini-3.9-flash",
            ]
            assert fb_client.models.list_calls == 1
            assert temp_cache.is_file()
            cache_payload = json.loads(temp_cache.read_text(encoding="utf-8"))
            assert cache_payload["model"] == "gemini-3.9-flash"

            # Subsequent call reuses in-memory cache without re-listing or hitting 404
            mem_client = _FakeGeminiClient(img_payload, available_models=discovered_catalog)
            res_mem = inspect_garment_image(
                img_bytes,
                "autograph_half_zip.png",
                api_key="fake-key",
                client=mem_client,
                auto_enrich=False,
                use_cache=False,
            )
            assert res_mem.model_used == "gemini-3.9-flash"
            assert [c["model"] for c in mem_client.models.calls] == ["gemini-3.9-flash"]
            assert mem_client.models.list_calls == 0

            # Clearing memory cache reloads from disk cache while within 24h TTL
            reset_gemini_model_cache(clear_disk=False)
            disk_client = _FakeGeminiClient(img_payload, available_models=discovered_catalog)
            res_disk = inspect_garment_image(
                img_bytes,
                "autograph_half_zip.png",
                api_key="fake-key",
                client=disk_client,
                auto_enrich=False,
                use_cache=False,
            )
            assert res_disk.model_used == "gemini-3.9-flash"
            assert [c["model"] for c in disk_client.models.calls] == ["gemini-3.9-flash"]
            assert disk_client.models.list_calls == 0

            # Expired disk cache (> 24h TTL) refreshes via models.list() and sorts semver (3.10 > 3.9, std > lite)
            temp_cache.write_text(
                json.dumps(
                    {
                        "model": "gemini-3.9-flash",
                        "cached_at": time.time() - GEMINI_MODEL_CACHE_TTL_SECONDS - 60,
                    }
                ),
                encoding="utf-8",
            )
            reset_gemini_model_cache(clear_disk=False)
            semver_client = _FakeGeminiClient(
                img_payload,
                available_models=[
                    SimpleNamespace(name="models/gemini-3.10-flash-lite", supported_actions=["generateContent"]),
                    SimpleNamespace(name="models/gemini-3.10-flash", supported_actions=["generateContent"]),
                    SimpleNamespace(name="models/gemini-3.9-flash", supported_actions=["generateContent"]),
                ],
            )
            best_semver = discover_best_flash_model(semver_client)
            assert best_semver == "gemini-3.10-flash"
            assert semver_client.models.list_calls == 1

            reset_gemini_model_cache(clear_disk=True)

            # Privacy check: zero personal profile stats may appear in Gemini prompt payloads
            forbidden_terms = [
                str(int(cfg.profile.user.height_cm)),
                str(int(cfg.profile.user.weight_kg)),
                "height_cm",
                "weight_kg",
                "waist_inches",
                "inseam_inches",
                "shoe_size_uk",
                "thick muscular thighs",
                "benchmark_garments",
            ]
            img_prompts_text = " ".join(
                str(part)
                for call in fake_img_client.models.calls
                for part in call["contents"]
                if isinstance(part, str)
            ).lower()
            for term in forbidden_terms:
                assert term.lower() not in img_prompts_text, f"Privacy leak in image prompt: {term}"

            # URL inspection with mocked Gemini + public scraped metadata
            url_payload = {
                "title": "Crew Clothing Heavy Pique Polo",
                "brand": "Crew Clothing",
                "sub_range": None,
                "category": "shirts",
                "estimated_size": "M",
                "fabric_composition": "100% Heavy Cotton Pique",
                "description": "Structured breathable cotton pique collar polo.",
                "title_confidence": 92,
                "brand_confidence": 96,
                "category_confidence": 90,
                "size_confidence": 45,
                "fabric_confidence": 84,
                "reasoning_notes": "Parsed from title and woven cotton pique fabric specification.",
            }
            fake_url_client = _FakeGeminiClient(url_payload)
            scraped = ScrapedProduct(
                title="Crew Clothing Mens Heavy Pique Polo - Navy",
                url="https://www.crewclothing.co.uk/p/navy-heavy-pique-polo",
                source_name="Crew Clothing",
                brand="Crew Clothing",
                image_url="https://www.crewclothing.co.uk/img/polo.jpg",
                current_price=45.0,
                rrp=55.0,
                fabric="100% Cotton Pique",
                sizes_available=["S", "M", "L"],
                category="polo",
                description="Classic navy heavy cotton pique polo shirt.",
            )
            res_url = inspect_garment_url(
                "https://www.crewclothing.co.uk/p/navy-heavy-pique-polo",
                api_key="fake-key",
                scraped=scraped,
                fetch_page=False,
                client=fake_url_client,
            )
            assert res_url.source == "gemini"
            assert res_url.category == "shirts"
            assert res_url.brand_display == "Crew Clothing"
            assert res_url.price == 45.0
            assert res_url.image_url == "https://www.crewclothing.co.uk/img/polo.jpg"

            url_prompts_text = " ".join(
                str(part)
                for call in fake_url_client.models.calls
                for part in call["contents"]
                if isinstance(part, str)
            ).lower()
            for term in forbidden_terms:
                assert term.lower() not in url_prompts_text, f"Privacy leak in URL prompt: {term}"
    finally:
        ai_inspector.reset_gemini_cooldown()
        reset_gemini_model_cache(clear_disk=False)
        ai_inspector.GEMINI_MODEL_CACHE_PATH = orig_cache_path
        ai_inspector.INSPECTOR_CACHE_PATH = orig_inspector_cache
        ai_inspector.LOCAL_VLM_AUTO_DOWNLOAD = orig_vlm_auto
        if prev_model_env is not None:
            os.environ["GEMINI_MODEL"] = prev_model_env
        else:
            os.environ.pop("GEMINI_MODEL", None)

    # Verify category normalizer covers all 10 categories cleanly
    for cat in VALID_INSPECTOR_CATEGORIES:
        assert normalize_inspector_category(cat) == cat
    assert normalize_inspector_category("sweatshirt_hoodie") == "hoodie_sweatshirt"
    assert normalize_inspector_category("polo") == "shirts"

    return "Gemini Flash self-healing discovery, .env override, structured image/URL parsing & privacy isolation OK"


# ------------------------------------------------------------------ Check 2
@check("Deterministic offline fallback (no GEMINI_API_KEY + Gemini failure)")
def _():
    img_bytes = _png_bytes((102, 32, 46), (225, 220, 210))
    prev_key = os.environ.pop("GEMINI_API_KEY", None)
    prev_model_env = os.environ.pop("GEMINI_MODEL", None)
    orig_cache_path = ai_inspector.GEMINI_MODEL_CACHE_PATH
    orig_inspector_cache = ai_inspector.INSPECTOR_CACHE_PATH
    orig_vlm_auto = ai_inspector.LOCAL_VLM_AUTO_DOWNLOAD
    try:
        with tempfile.TemporaryDirectory() as td:
            ai_inspector.GEMINI_MODEL_CACHE_PATH = Path(td) / ".gemini_model_cache.json"
            ai_inspector.INSPECTOR_CACHE_PATH = Path(td) / "inspector_cache.sqlite"
            ai_inspector.LOCAL_VLM_AUTO_DOWNLOAD = False
            ai_inspector.reset_gemini_cooldown()
            reset_gemini_model_cache(clear_disk=True)

            # 1) Descriptive filename + offline mode
            res_named = inspect_garment_image(
                img_bytes,
                "hollister_brushed_fleece_hoodie_m.png",
                api_key="",
                use_local_vlm=False,
            )
            assert res_named.source == "local_fallback"
            assert res_named.brand == "Hollister"
            assert res_named.category == "hoodie_sweatshirt"
            assert res_named.estimated_size == "M"
            assert "fleece" in res_named.fabric_summary.lower()
            assert 0 <= res_named.size_confidence <= 100
            assert "No GEMINI_API_KEY found in .env — used local classifier" in res_named.reasoning_notes

            # 2) Generic camera filename + size-less garments NEVER guess "32x30"
            res_generic = inspect_garment_image(
                img_bytes,
                "IMG_4821.png",
                api_key="",
                use_vision_hints=True,
                use_local_vlm=False,
            )
            assert res_generic.source == "local_fallback"
            assert res_generic.category in VALID_INSPECTOR_CATEGORIES
            assert res_generic.title and "IMG_4821" not in res_generic.title
            assert res_generic.estimated_size == ""
            assert res_generic.size_confidence == 0
            assert "FashionSigLIP" in res_generic.reasoning_notes

            for no_size_fn in ("mens_plaid_overshirt_jacket.png", "mens_blue_jeans.png"):
                res_no_sz = inspect_garment_image(
                    img_bytes,
                    no_size_fn,
                    api_key="",
                    use_vision_hints=True,
                    use_local_vlm=False,
                )
                assert res_no_sz.estimated_size == "", (no_size_fn, res_no_sz.estimated_size)
                assert res_no_sz.size_confidence == 0

            # 3) Gemini 404 runtime failure triggers discovery + single retry before local fallback
            failing_client = _FakeGeminiClient(
                {},
                fail_with=RuntimeError("404 model retired"),
                available_models=[
                    SimpleNamespace(name="models/gemini-3.9-flash", supported_actions=["generateContent"])
                ],
            )
            res_err = inspect_garment_image(
                img_bytes,
                "castore_woven_track_pants_l.png",
                api_key="fake-key",
                client=failing_client,
                use_local_vlm=False,
            )
            assert res_err.source == "local_fallback"
            assert [c["model"] for c in failing_client.models.calls] == [
                "gemini-3.5-flash-lite",
                "gemini-3.9-flash",
            ]
            assert failing_client.models.list_calls == 1
            assert "404 model retired" in res_err.reasoning_notes
            assert res_err.brand == "Castore"
            assert res_err.category == "track_pants"
            assert res_err.estimated_size == "L"

            # Transient 429 retries once against gemini-3.8-flash without calling models.list(), then sets 5-min cooldown
            reset_gemini_model_cache(clear_disk=True)
            ai_inspector.reset_gemini_cooldown()
            rate_limit_client = _FakeGeminiClient(
                {},
                fail_with=RuntimeError("429 RESOURCE_EXHAUSTED"),
            )
            res_429 = inspect_garment_image(
                img_bytes,
                "castore_woven_track_pants_l.png",
                api_key="fake-key",
                client=rate_limit_client,
                use_cache=False,
                use_local_vlm=False,
            )
            assert res_429.source == "local_fallback"
            assert [c["model"] for c in rate_limit_client.models.calls] == [
                "gemini-3.5-flash-lite",
                "gemini-3.8-flash",
            ]
            assert rate_limit_client.models.list_calls == 0
            assert "429 RESOURCE_EXHAUSTED" in res_429.reasoning_notes
            assert ai_inspector.is_gemini_in_cooldown()

            # Non-404, non-transient errors (e.g. 403) skip retries & models.list() and fall back immediately
            ai_inspector.reset_gemini_cooldown()
            reset_gemini_model_cache(clear_disk=True)
            perm_client = _FakeGeminiClient(
                {},
                fail_with=RuntimeError("403 PERMISSION_DENIED"),
            )
            res_403 = inspect_garment_image(
                img_bytes,
                "castore_woven_track_pants_l.png",
                api_key="fake-key",
                client=perm_client,
                use_cache=False,
                use_local_vlm=False,
            )
            assert res_403.source == "local_fallback"
            assert [c["model"] for c in perm_client.models.calls] == ["gemini-3.5-flash-lite"]
            assert perm_client.models.list_calls == 0
            assert "403 PERMISSION_DENIED" in res_403.reasoning_notes

            # 4) Offline URL fallback without network
            res_url = inspect_garment_url(
                "https://www.crewclothing.co.uk/mens-navy-merino-half-zip-jumper",
                api_key="",
                fetch_page=False,
            )
            assert res_url.source == "local_fallback"
            assert res_url.brand == "Crew Clothing"
            assert res_url.category == "knitwear_top"
            assert "merino" in res_url.fabric_summary.lower()
            assert "No GEMINI_API_KEY found in .env — used local classifier" in res_url.reasoning_notes
            assert res_url.estimated_size == ""
            assert res_url.size_confidence == 0

            # 5) Blocked domain raises SourceBlocked cleanly
            blocked_cfg = load_all_configs().sources.model_copy(
                update={"blocked_domains": ["spam-dropship.example"]}
            )
            try:
                inspect_garment_url(
                    "https://shop.spam-dropship.example/item",
                    sources_cfg=blocked_cfg,
                    fetch_page=False,
                )
                raise AssertionError("Expected SourceBlocked for blocked domain")
            except SourceBlocked:
                pass
    finally:
        ai_inspector.reset_gemini_cooldown()
        reset_gemini_model_cache(clear_disk=False)
        ai_inspector.GEMINI_MODEL_CACHE_PATH = orig_cache_path
        ai_inspector.INSPECTOR_CACHE_PATH = orig_inspector_cache
        ai_inspector.LOCAL_VLM_AUTO_DOWNLOAD = orig_vlm_auto
        if prev_model_env is not None:
            os.environ["GEMINI_MODEL"] = prev_model_env
        else:
            os.environ.pop("GEMINI_MODEL", None)
        if prev_key is not None:
            os.environ["GEMINI_API_KEY"] = prev_key

    return "Offline fallback (descriptive, generic FashionSigLIP, URL & Gemini error recovery) OK"


# ------------------------------------------------------------------ Check 3
@check("Safe startup ALTER TABLE migration adds fabric_summary & fit_notes")
def _():
    with tempfile.TemporaryDirectory() as td:
        legacy_db = Path(td) / "legacy_stage2.db"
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
                    product_id INTEGER,
                    created_at DATETIME
                )
                """
            )
            conn.exec_driver_sql(
                "INSERT INTO wardrobe_items (name, category, is_benchmark) VALUES ('Legacy Hoodie', 'hoodie_sweatshirt', 0)"
            )
        eng.dispose()

        migrated = init_db(legacy_db)
        try:
            cols = {c["name"] for c in inspect(migrated).get_columns("wardrobe_items")}
            assert "fabric_summary" in cols, f"Missing fabric_summary column: {cols}"
            assert "fit_notes" in cols, f"Missing fit_notes column: {cols}"

            with Session(migrated) as s:
                legacy_row = s.execute(
                    select(WardrobeItem).where(WardrobeItem.name == "Legacy Hoodie")
                ).scalar_one()
                assert legacy_row.fabric_summary is None
                assert legacy_row.fit_notes is None
                s.add(
                    WardrobeItem(
                        name="New Fleece Hoodie",
                        category="hoodie_sweatshirt",
                        fabric_summary="Brushed cotton-blend fleece",
                        fit_notes="Sleeves and shoulders feel roomy and comfortable",
                        rating=5,
                        user_notes="Very soft and plush",
                    )
                )
                s.commit()
                saved = s.execute(
                    select(WardrobeItem).where(WardrobeItem.name == "New Fleece Hoodie")
                ).scalar_one()
                assert saved.fabric_summary == "Brushed cotton-blend fleece"
                assert saved.fit_notes == "Sleeves and shoulders feel roomy and comfortable"
        finally:
            migrated.dispose()

    return "Legacy wardrobe_items migrated safely with fabric_summary & fit_notes columns"


# ------------------------------------------------------------------ Check 4
@check("Contextual note-to-fabric learning & cross-category isolation")
def _():
    # Verify negation-aware sensory parsing
    pol_pos, pos_hits, neg_hits = parse_sensory_signals("Not scratchy, never sweats, super soft and plush")
    assert pol_pos > 0.5 and not neg_hits, (pol_pos, pos_hits, neg_hits)

    pol_neg, pos_hits2, neg_hits2 = parse_sensory_signals("Very scratchy, stiff and makes me sweat")
    assert pol_neg < -0.5 and not pos_hits2, (pol_neg, pos_hits2, neg_hits2)

    cfg = load_all_configs()
    hoodie_loved = WardrobeItem(
        name="Hollister Plush Hoodie",
        category="hoodie_sweatshirt",
        fabric_summary="Brushed cotton-blend fleece",
        rating=5,
        user_notes="Very soft and luxurious brushed fleece feel",
    )
    acrylic_hated = WardrobeItem(
        name="Scratchy Acrylic Jumper",
        category="knitwear_top",
        fabric_summary="100% Acrylic knit",
        rating=1,
        user_notes="Scratchy and stiff, makes me sweat immediately",
    )

    fab_profile = learn_contextual_fabric_affinities([hoodie_loved, acrylic_hated])
    assert fab_profile.affinities.get(("loungewear", "soft_plush_fleece"), 0.0) > 0.7
    assert fab_profile.affinities.get(("knitwear", "synthetic_coarse"), 0.0) < -0.7
    assert ("active_bottoms", "soft_plush_fleece") not in fab_profile.affinities
    assert ("smart_bottoms", "soft_plush_fleece") not in fab_profile.affinities

    fleece_hoodie = Product(
        id=901,
        url="https://example.com/hoodie",
        source_name="Test Store",
        brand="Hollister",
        title="Relaxed Brushed Fleece Hoodie",
        category="hoodie_sweatshirt",
        fabric="Brushed cotton-blend fleece",
        current_price=32.0,
        rrp=55.0,
        sizes_available=["M"],
    )
    fleece_sweat_alias = Product(
        id=902,
        url="https://example.com/sweatshirt",
        source_name="Test Store",
        brand="Hollister",
        title="Cozy Brushed Fleece Sweatshirt",
        category="sweatshirt_hoodie",
        fabric="Brushed cotton-blend fleece",
        current_price=30.0,
        rrp=50.0,
        sizes_available=["M"],
    )
    fleece_track = Product(
        id=903,
        url="https://example.com/fleece-track",
        source_name="Test Store",
        brand="Castore",
        title="Heavy Fleece Track Pants",
        category="track_pants",
        fabric="Brushback fleece",
        current_price=30.0,
        rrp=50.0,
        sizes_available=["M"],
    )
    breathable_track = Product(
        id=904,
        url="https://example.com/woven-track",
        source_name="Test Store",
        brand="Castore",
        title="Woven Breathable Track Pants",
        category="track_pants",
        fabric="4-way stretch woven polyester",
        current_price=30.0,
        rrp=50.0,
        sizes_available=["M"],
    )
    breathable_trousers = Product(
        id=905,
        url="https://example.com/smart-trousers",
        source_name="Test Store",
        brand="M&S",
        title="Straight-Leg Breathable Smart Trousers",
        category="smart_trousers",
        fabric="Woven merino wool blend",
        current_price=45.0,
        rrp=65.0,
        sizes_available=["32"],
    )
    acrylic_knit = Product(
        id=906,
        url="https://example.com/acrylic-knit",
        source_name="Test Store",
        brand="Generic",
        title="Chunky Ribbed Knit",
        category="knitwear_top",
        fabric="100% Acrylic",
        current_price=20.0,
        rrp=40.0,
        sizes_available=["M"],
    )

    base_hoodie = score_product(fleece_hoodie, profile=cfg.profile, discounts_cfg=cfg.discounts, sources_cfg=cfg.sources, persist=False)
    learned_hoodie = score_product(fleece_hoodie, profile=cfg.profile, discounts_cfg=cfg.discounts, sources_cfg=cfg.sources, fabric_affinities=fab_profile, persist=False)
    learned_alias = score_product(fleece_sweat_alias, profile=cfg.profile, discounts_cfg=cfg.discounts, sources_cfg=cfg.sources, fabric_affinities=fab_profile, persist=False)

    assert learned_hoodie.subscores["fabric_affinity"] > 0
    assert learned_hoodie.goodness_score > base_hoodie.goodness_score
    assert "Matches Loved Fabric Feel (Loungewear)" in learned_hoodie.badges
    assert "Matches Loved Fabric Feel (Loungewear)" in learned_alias.badges

    # Cross-category isolation: track_pants & smart_trousers are completely unaffected by loungewear affinity
    s_fleece_track = score_product(fleece_track, profile=cfg.profile, discounts_cfg=cfg.discounts, sources_cfg=cfg.sources, fabric_affinities=fab_profile, persist=False)
    s_breath_track = score_product(breathable_track, profile=cfg.profile, discounts_cfg=cfg.discounts, sources_cfg=cfg.sources, fabric_affinities=fab_profile, persist=False)
    s_trousers = score_product(breathable_trousers, profile=cfg.profile, discounts_cfg=cfg.discounts, sources_cfg=cfg.sources, fabric_affinities=fab_profile, persist=False)

    assert s_fleece_track.subscores["fabric_affinity"] == 0.0
    assert s_breath_track.subscores["fabric_affinity"] == 0.0
    assert s_trousers.subscores["fabric_affinity"] == 0.0
    assert "Matches Loved Fabric Feel (Loungewear)" not in s_fleece_track.badges
    assert "Warm / Loungewear Only" in s_fleece_track.badges
    assert "Breathable / Sweat-Safe" in s_breath_track.badges
    assert s_breath_track.goodness_score > s_fleece_track.goodness_score

    # Negative sensory learning creates soft caution penalty without hard deletion
    s_acrylic = score_product(acrylic_knit, profile=cfg.profile, discounts_cfg=cfg.discounts, sources_cfg=cfg.sources, fabric_affinities=fab_profile, persist=False)
    assert s_acrylic.subscores["fabric_affinity"] < 0
    assert "Fabric Feel Caution (Knitwear)" in s_acrylic.badges

    return (
        f"Loungewear boost +{learned_hoodie.subscores['fabric_affinity']} G, "
        f"track_pants/trousers isolated (0.0), acrylic soft caution {s_acrylic.subscores['fabric_affinity']} G"
    )


# ------------------------------------------------------------------ Check 4b
@check("Plain-English size parsing & anatomical fit_notes cue learning")
def _():
    assert parse_waist_inseam("32W 30L") == (32.0, 30.0)
    assert parse_collar_size("16 inch collar") == 16.0
    assert parse_plain_english_size("XS", "outerwear")["display"] == "XS (Outerwear)"
    assert parse_plain_english_size("M", "knitwear_top")["display"] == "M (Knitwear/Top)"
    assert parse_plain_english_size("XXL")["display"] == "XXL (Top/Outerwear)"
    assert parse_plain_english_size("32x30", "smart_trousers")["display"] == '32" waist × 30" inseam'
    assert parse_plain_english_size("32W 30L", "smart_trousers")["display"] == '32" waist × 30" inseam'
    for col_txt, expected in (
        ('15.5"', '15.5" collar'),
        ('16"', '16" collar'),
        ('16.5"', '16.5" collar'),
        ("16 inch collar", '16" collar'),
    ):
        assert parse_plain_english_size(col_txt, "shirts")["display"] == expected
    assert parse_plain_english_size("UK 8.5", "footwear")["display"] == "UK 8.5 / EU 42"
    assert parse_plain_english_size("EU 42.5", "footwear")["display"] == "UK 9 / EU 42.5"
    assert parse_plain_english_size("UK 8.5 / EU 42.5", "footwear")["display"] == "UK 8.5 / EU 42.5"

    # Anatomical & construction fit_notes cue parsing
    cues_pos = parse_fit_notes("Sleeves and arms feel comfortable and roomy, stretchy cuffs")
    assert any(c.zone == "sleeve_arm" and c.polarity > 0 for c in cues_pos), cues_pos

    cues_neg = parse_fit_notes("Tight in the thighs, binds when sitting")
    assert any(c.zone == "thigh" and c.polarity < 0 for c in cues_neg), cues_neg

    cues_negated = parse_fit_notes("Shoulders are not restrictive")
    assert any(c.zone == "shoulder" and c.polarity > 0 for c in cues_negated), cues_negated

    cfg = load_all_configs()
    sleeve_item = WardrobeItem(
        name="Merino Quarter-Zip",
        category="knitwear_top",
        rating=5,
        fit_notes="Sleeves and arms feel comfortable and roomy, stretchy cuffs",
    )
    fit_prefs = learn_fit_note_preferences([sleeve_item])
    assert fit_prefs.importance.get(("upper", "sleeve_arm"), 0.0) > 0.3

    relaxed_top = Product(
        id=951,
        url="https://example.com/relaxed-overshirt",
        source_name="Test Store",
        brand="Crew Clothing",
        title="Relaxed Stretch Cotton Overshirt",
        category="shirts",
        fabric="98% Cotton 2% Elastane",
        current_price=40.0,
        rrp=65.0,
        sizes_available=["M"],
    )
    slim_top = Product(
        id=952,
        url="https://example.com/slim-shirt",
        source_name="Test Store",
        brand="Zara",
        title="Slim Fit Tailored Shirt",
        category="shirts",
        fabric="100% Cotton",
        current_price=35.0,
        rrp=45.0,
        sizes_available=["M"],
    )
    relaxed_trousers = Product(
        id=953,
        url="https://example.com/pleated-trousers",
        source_name="Test Store",
        brand="COS",
        title="Relaxed Pleated Trousers",
        category="smart_trousers",
        fabric="100% Wool",
        current_price=70.0,
        rrp=95.0,
        sizes_available=["32x30"],
    )

    base_relaxed = score_product(relaxed_top, profile=cfg.profile, discounts_cfg=cfg.discounts, sources_cfg=cfg.sources, persist=False)
    learned_relaxed = score_product(relaxed_top, profile=cfg.profile, discounts_cfg=cfg.discounts, sources_cfg=cfg.sources, fit_note_prefs=fit_prefs, persist=False)
    assert learned_relaxed.subscores["fit_notes_adj"] > 0
    assert "Matches Sleeve/Arm Comfort Note" in learned_relaxed.badges
    assert learned_relaxed.goodness_score > base_relaxed.goodness_score

    learned_slim = score_product(slim_top, profile=cfg.profile, discounts_cfg=cfg.discounts, sources_cfg=cfg.sources, fit_note_prefs=fit_prefs, persist=False)
    assert learned_slim.subscores["fit_notes_adj"] < 0
    assert "Check Sleeve/Arm Room (Fit Note)" in learned_slim.badges

    learned_trousers = score_product(relaxed_trousers, profile=cfg.profile, discounts_cfg=cfg.discounts, sources_cfg=cfg.sources, fit_note_prefs=fit_prefs, persist=False)
    assert learned_trousers.subscores["fit_notes_adj"] == 0.0
    assert not any("Sleeve/Arm" in b for b in learned_trousers.badges)

    return (
        f"Plain-English sizes OK, fit_notes relaxed +{learned_relaxed.subscores['fit_notes_adj']} G, "
        f"slim {learned_slim.subscores['fit_notes_adj']} G, lower-body isolated (0.0)"
    )


# ------------------------------------------------------------------ Check 5
@check("FastAPI endpoints (/api/inspect/*), drag-and-drop UI, confidence badges & E2E scoring")
def _():
    img_bytes = _png_bytes((24, 38, 72), (235, 230, 220))

    class _Handler(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            if self.path.endswith(".png"):
                self.send_response(200)
                self.send_header("Content-Type", "image/png")
                self.send_header("Content-Length", str(len(img_bytes)))
                self.end_headers()
                self.wfile.write(img_bytes)
                return
            html_doc = f"""<!doctype html>
            <html><head>
              <meta property="og:title" content="Hollister Relaxed Brushed Fleece Hoodie" />
              <meta property="og:image" content="http://127.0.0.1:{server.server_port}/hoodie.png" />
              <meta property="product:price:amount" content="38.00" />
              <meta property="product:brand" content="Hollister" />
            </head><body><p>Very soft brushed cotton-blend fleece pullover hoodie.</p></body></html>
            """.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html_doc)))
            self.end_headers()
            self.wfile.write(html_doc)

        def log_message(self, format, *args):  # noqa: A002
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    prev_key = os.environ.pop("GEMINI_API_KEY", None)
    prev_model_env = os.environ.pop("GEMINI_MODEL", None)
    orig_cache_path = ai_inspector.GEMINI_MODEL_CACHE_PATH
    orig_inspector_cache = ai_inspector.INSPECTOR_CACHE_PATH
    orig_vlm_auto = ai_inspector.LOCAL_VLM_AUTO_DOWNLOAD
    orig_vlm_cached_fn = ai_inspector._is_local_vlm_cached
    orig_structured_fn = ai_inspector._call_gemini_structured
    try:
        with tempfile.TemporaryDirectory() as td:
            ai_inspector.GEMINI_MODEL_CACHE_PATH = Path(td) / ".gemini_model_cache.json"
            ai_inspector.INSPECTOR_CACHE_PATH = Path(td) / "inspector_cache.sqlite"
            ai_inspector.LOCAL_VLM_AUTO_DOWNLOAD = False
            ai_inspector._is_local_vlm_cached = lambda *a, **kw: False  # type: ignore[assignment]
            ai_inspector.reset_local_vlm_cache()
            ai_inspector.reset_gemini_cooldown()
            reset_gemini_model_cache(clear_disk=True)
            paths = _copy_workspace_to_temp(Path(td))
            with _ScopedAppWorkspace(paths):
                with TestClient(app) as client:
                    # 1) Wardrobe & Wishlist pages include drag-and-drop UI + AI auto-fill controls
                    w_page = client.get("/wardrobe")
                    assert w_page.status_code == 200
                    assert 'data-dropzone="wardrobe"' in w_page.text
                    assert "/api/inspect/image" in w_page.text
                    assert "/api/inspect/url" in w_page.text
                    assert 'data-conf-badge="brand"' in w_page.text
                    assert 'name="fabric_summary"' in w_page.text
                    assert "please verify" in w_page.text
                    assert "data-size-preview" in w_page.text
                    assert 'name="fit_rating"' in w_page.text
                    assert "data-ai-fieldset" in w_page.text
                    assert "Inspecting garment with AI… please wait" in w_page.text
                    assert "Notes (Fit, Fabric, Styling &amp; Tastes)" in w_page.text
                    assert 'name="fit_notes"' not in w_page.text
                    assert 'name="use_as_visual_anchor"' not in w_page.text
                    assert "/toggle-anchor" not in w_page.text
                    assert "⚡ Cached" not in w_page.text
                    assert "☁️ Gemini Flash (Free Tier)" in w_page.text
                    assert "🖥️ Local M3 VLM (Qwen2.5-VL-3B)" in w_page.text
                    assert "🧭 Local FashionSigLIP" in w_page.text
                    size_input_m = re.search(r'<input[^>]*name="size_label"[^>]*>', w_page.text)
                    assert size_input_m is not None and 'value="M"' not in size_input_m.group(0)

                    wl_page = client.get("/wishlist")
                    assert wl_page.status_code == 200
                    assert 'data-dropzone="wishlist"' in wl_page.text
                    assert "data-inspect-url-btn" in wl_page.text
                    assert 'name="fabric"' in wl_page.text
                    assert 'name="size_hint"' in wl_page.text

                    # 2) POST /api/inspect/image offline fallback
                    r_off = client.post(
                        "/api/inspect/image",
                        files={"file": ("crew_clothing_merino_jumper_m.png", img_bytes, "image/png")},
                    )
                    assert r_off.status_code == 200, r_off.text
                    d_off = r_off.json()
                    assert d_off["source"] == "local_fallback"
                    assert d_off["brand"] == "Crew Clothing"
                    assert d_off["category"] == "knitwear_top"
                    assert d_off["estimated_size"] == "M"
                    assert 0 <= d_off["brand_confidence"] <= 100

                    # Invalid image -> 400
                    assert (
                        client.post(
                            "/api/inspect/image",
                            files={"file": ("empty.png", b"", "image/png")},
                        ).status_code
                        == 400
                    )

                    # 3) POST /api/inspect/image mocked pure Gemini Flash Vision JSON
                    os.environ["GEMINI_API_KEY"] = "test-mock-key"

                    def _mock_gemini_structured(
                        contents,
                        *,
                        api_key,
                        client=None,
                        preferred_model=None,
                        response_schema=None,
                    ):
                        del contents, api_key, client, preferred_model, response_schema
                        return (
                            {
                                "title": "Crew Clothing Pique Polo",
                                "brand": "Crew Clothing",
                                "sub_range": None,
                                "category": "shirts",
                                "estimated_size": "M",
                                "fabric_composition": "Heavy cotton pique",
                                "fabric_summary": "Heavy cotton pique",
                                "description": "Breathable heavyweight cotton pique knit.",
                                "title_confidence": 94,
                                "brand_confidence": 96,
                                "category_confidence": 92,
                                "size_confidence": 62,
                                "fabric_confidence": 84,
                                "reasoning_notes": "Embroidered crossed-oars crest and pique weave visible.",
                            },
                            "gemini-3.5-flash-lite",
                        )

                    ai_inspector._call_gemini_structured = _mock_gemini_structured
                    r_gem = client.post(
                        "/api/inspect/image",
                        files={"file": ("photo.png", img_bytes, "image/png")},
                    )
                    assert r_gem.status_code == 200, r_gem.text
                    d_gem = r_gem.json()
                    assert d_gem["source"] == "gemini"
                    assert d_gem["model_used"] == "gemini-3.5-flash-lite"
                    assert d_gem["engine_badge"] == "☁️ Gemini Flash (Free Tier)"
                    assert d_gem["grounded"] is False
                    assert d_gem["brand_display"] == "Crew Clothing"
                    assert d_gem["brand_confidence"] == 96
                    assert d_gem["size_confidence"] == 62
                    assert d_gem["fabric_confidence"] == 84
                    assert d_gem["size_guide"] is not None
                    assert "Crew Clothing Size M" in d_gem["size_guide"]["display_summary"]

                    # 4) POST /api/inspect/url (both offline & mocked Gemini, form & JSON, blocked/invalid)
                    os.environ.pop("GEMINI_API_KEY", None)
                    ai_inspector._call_gemini_structured = orig_structured_fn

                    local_url = f"http://127.0.0.1:{server.server_port}/hollister/relaxed-fleece-hoodie"
                    r_url_form = client.post("/api/inspect/url", data={"url": local_url})
                    assert r_url_form.status_code == 200, r_url_form.text
                    d_url = r_url_form.json()
                    assert d_url["brand"] == "Hollister"
                    assert d_url["category"] == "hoodie_sweatshirt"
                    assert d_url["price"] == 38.0
                    assert "fleece" in d_url["fabric_summary"].lower()

                    r_url_json = client.post("/api/inspect/url", json={"url": local_url})
                    assert r_url_json.status_code == 200
                    assert r_url_json.json()["title"] == d_url["title"]

                    assert client.post("/api/inspect/url", data={"url": "not-a-url"}).status_code == 400
                    assert (
                        client.post(
                            "/api/config/sources",
                            data={"blocked_domains": "spam-dropship.example"},
                        ).status_code
                        == 200
                    )
                    assert (
                        client.post(
                            "/api/inspect/url",
                            data={"url": "https://shop.spam-dropship.example/p/hoodie"},
                        ).status_code
                        == 422
                    )

                    # 5) End-to-end: Save 5★ hoodie_sweatshirt with fabric_summary, notes & fit_notes -> /deals badges!
                    up_resp = client.post(
                        "/api/wardrobe/upload",
                        data={
                            "name": "Hollister Brushed Fleece Hoodie",
                            "brand": "Hollister",
                            "category": "hoodie_sweatshirt",
                            "size_label": "M",
                            "fit_feedback": "ideal",
                            "fit_notes": "Sleeves and arms feel comfortable and roomy",
                            "rating": "5",
                            "fabric_summary": "Brushed cotton-blend fleece",
                            "notes": "Very soft and cozy brushed fleece",
                        },
                        files={"file": ("hollister_hoodie.png", img_bytes, "image/png")},
                    )
                    assert up_resp.status_code == 200, up_resp.text
                    assert "Brushed cotton-blend fleece" in up_resp.text
                    assert "Sleeves and arms feel comfortable and roomy" in up_resp.text
                    assert "Detach Photo" in up_resp.text

                    with Session(app.state.engine) as s:
                        uploaded_wi = s.execute(
                            select(WardrobeItem).where(WardrobeItem.name == "Hollister Brushed Fleece Hoodie")
                        ).scalar_one()
                        assert uploaded_wi.use_as_visual_anchor is True
                        assert uploaded_wi.fit_notes == "Sleeves and arms feel comfortable and roomy"
                        assert uploaded_wi.user_notes == "Very soft and cozy brushed fleece"
                        uploaded_id = uploaded_wi.id

                    notes_upd = client.post(
                        f"/api/wardrobe/{uploaded_id}/notes",
                        data={
                            "fit_notes": "Sleeves and arms feel comfortable and roomy; cuffs stretch easily",
                            "fabric_summary": "Brushed cotton-blend fleece",
                            "user_notes": "Ultra soft and cozy brushed fleece",
                        },
                    )
                    assert notes_upd.status_code == 200, notes_upd.text
                    with Session(app.state.engine) as s:
                        reloaded_wi = s.get(WardrobeItem, uploaded_id)
                        assert reloaded_wi is not None
                        assert (
                            reloaded_wi.fit_notes
                            == "Sleeves and arms feel comfortable and roomy; cuffs stretch easily"
                        )
                        assert reloaded_wi.user_notes == "Ultra soft and cozy brushed fleece"

                    # Add a fleece hoodie product via Wishlist URL (with fabric + size_hint) and check /deals badge
                    wl_add = client.post(
                        "/api/wishlist/add-url",
                        data={
                            "url": local_url,
                            "title": "Hollister Relaxed Brushed Fleece Hoodie",
                            "brand": "Hollister",
                            "price": "38.00",
                            "category": "hoodie_sweatshirt",
                            "fabric": "Brushed cotton-blend fleece",
                            "size_hint": "M",
                            "notes": "Auto-filled preview",
                        },
                    )
                    assert wl_add.status_code == 200, wl_add.text
                    assert "Matches Loved Fabric Feel (Loungewear)" in wl_add.text

                    deals_resp = client.get("/deals?q=Hollister&include_hidden=1")
                    assert deals_resp.status_code == 200
                    assert "Matches Loved Fabric Feel (Loungewear)" in deals_resp.text
                    assert "Fabric Feel Affinity" in deals_resp.text
                    assert "Matches Sleeve/Arm Comfort Note" in deals_resp.text
                    assert "Fit Notes Adj." in deals_resp.text

                    # Also verify Wishlist photo upload saves fabric & size_hint
                    wl_photo = client.post(
                        "/api/wishlist/add-photo",
                        data={
                            "title": "Crew Clothing Merino Crew",
                            "brand": "Crew Clothing",
                            "price": "60.00",
                            "category": "knitwear_top",
                            "fabric": "100% Extra-Fine Merino",
                            "size_hint": "M",
                        },
                        files={"file": ("merino_crew.png", img_bytes, "image/png")},
                    )
                    assert wl_photo.status_code == 200, wl_photo.text
                    with Session(app.state.engine) as s:
                        saved_p = s.execute(
                            select(Product).where(Product.title == "Crew Clothing Merino Crew")
                        ).scalar_one()
                        assert saved_p.fabric == "100% Extra-Fine Merino"
                        assert saved_p.sizes_available == ["M"]
    finally:
        ai_inspector.reset_gemini_cooldown()
        ai_inspector.reset_local_vlm_cache()
        reset_gemini_model_cache(clear_disk=False)
        ai_inspector.GEMINI_MODEL_CACHE_PATH = orig_cache_path
        ai_inspector.INSPECTOR_CACHE_PATH = orig_inspector_cache
        ai_inspector.LOCAL_VLM_AUTO_DOWNLOAD = orig_vlm_auto
        ai_inspector._is_local_vlm_cached = orig_vlm_cached_fn  # type: ignore[assignment]
        ai_inspector._call_gemini_structured = orig_structured_fn
        if prev_model_env is not None:
            os.environ["GEMINI_MODEL"] = prev_model_env
        else:
            os.environ.pop("GEMINI_MODEL", None)
        if prev_key is not None:
            os.environ["GEMINI_API_KEY"] = prev_key
        else:
            os.environ.pop("GEMINI_API_KEY", None)
        server.shutdown()
        server.server_close()

    return "Inspect API routes, drag-and-drop UI, confidence fields & E2E fabric learning badge OK"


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

    print("Stage 2 verification")
    print("====================")
    for name, ok, detail in results:
        print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  — {detail}" if ok and detail else ""))
        if not ok:
            print(detail)
    failed = sum(not ok for _, ok, _ in results)
    print(f"\n{len(results) - failed}/{len(results)} checks passed")
    sys.exit(1 if failed else 0)
