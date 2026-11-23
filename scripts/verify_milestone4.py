"""Milestone 4 verification: FastAPI + HTMX 5-tab UI, feedback, dupes, scout, config, .plist.

Run:  .venv/bin/python scripts/verify_milestone4.py
Exits non-zero on any failure.
"""

from __future__ import annotations

import logging
import plistlib
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import traceback
import warnings
from datetime import timedelta
from io import BytesIO
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402
from sqlalchemy import func, select  # noqa: E402
from sqlalchemy.orm import Session  # noqa: E402
import yaml  # noqa: E402

from app.config_loader import CONFIG_DIR, ProfileConfig, load_all_configs  # noqa: E402
from app.database import (  # noqa: E402
    DEFAULT_DB_PATH,
    LearnedWeights,
    PriceHistory,
    Product,
    UserFeedback,
    WardrobeItem,
    init_db,
    utcnow,
)
from app.main import app  # noqa: E402
from app.vision_engine import (  # noqa: E402
    DEFAULT_ANCHOR_DIR,
    DEFAULT_CACHE_PATH,
    bytes_to_embedding,
    cosine_similarity,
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
    draw.rectangle((48, 36, 208, 220), fill=bg, outline=accent, width=6)
    draw.rectangle((64, 108, 192, 134), fill=accent)
    buf = BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _copy_workspace_to_temp(td_path: Path) -> dict[str, Path]:
    db_path = td_path / "wardrobe.db"
    cache_path = td_path / "embedding_cache.sqlite"
    anchor_dir = td_path / "anchor_images"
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

    shutil.copytree(CONFIG_DIR, config_dir)

    # Add extra historical price points on the first product to verify multi-point SVG sparklines
    eng = init_db(db_path)
    with Session(eng) as s:
        first_p = s.scalars(select(Product).order_by(Product.id)).first()
        if first_p and first_p.current_price:
            now = utcnow()
            s.add_all(
                [
                    PriceHistory(
                        product_id=first_p.id,
                        price=round(float(first_p.current_price) * 1.25, 2),
                        rrp=first_p.rrp,
                        in_stock=True,
                        scraped_at=now - timedelta(days=40),
                    ),
                    PriceHistory(
                        product_id=first_p.id,
                        price=round(float(first_p.current_price) * 0.92, 2),
                        rrp=first_p.rrp,
                        in_stock=True,
                        scraped_at=now - timedelta(days=14),
                    ),
                ]
            )
            s.commit()
    eng.dispose()

    return {
        "db_path": db_path,
        "cache_path": cache_path,
        "anchor_dir": anchor_dir,
        "config_dir": config_dir,
    }


class _ScopedAppWorkspace:
    def __init__(self, paths: dict[str, Path]):
        self.paths = paths
        self.prev: dict[str, object] = {}

    def __enter__(self):
        for key in ("db_path", "cache_path", "anchor_dir", "config_dir", "engine"):
            self.prev[key] = getattr(app.state, key, None)
        app.state.db_path = self.paths["db_path"]
        app.state.cache_path = self.paths["cache_path"]
        app.state.anchor_dir = self.paths["anchor_dir"]
        app.state.config_dir = self.paths["config_dir"]
        app.state.engine = None
        return self.paths

    def __exit__(self, *exc):
        if getattr(app.state, "engine", None) is not None:
            app.state.engine.dispose()
        for key, val in self.prev.items():
            setattr(app.state, key, val)


# ------------------------------------------------------------------ Check 1
@check("All 5 tabs, filter buckets, sorts & Sync/Rescore return 200 OK")
def _():
    app.state.engine = None
    with TestClient(app) as client:
        for path, expected in [
            ("/", "Daily Deals Feed"),
            ("/deals", "Daily Deals Feed"),
            ("/wardrobe", "Deduced Fit Tolerances"),
            ("/wishlist", "My Wishlist"),
            ("/scout", "On-Demand Scout"),
            ("/profile", "Learned VfM Weights"),
        ]:
            r = client.get(path)
            assert r.status_code == 200, f"{path} returned {r.status_code}"
            assert expected in r.text, f"{path} missing {expected!r}"

        for bucket in ("all", "unicorns", "grails", "steals", "off_season"):
            for sort in ("vfm", "goodness", "deal", "price_asc"):
                r = client.get(
                    "/deals",
                    params={"bucket": bucket, "sort": sort, "partial": "grid"},
                    headers={"HX-Request": "true"},
                )
                assert r.status_code == 200, f"bucket={bucket}, sort={sort} -> {r.status_code}"

        # Anchor image static serving check
        anchor_files = [
            p for p in DEFAULT_ANCHOR_DIR.iterdir() if p.is_file() and p.name != ".gitkeep"
        ]
        assert anchor_files, "Expected benchmark anchor images"
        img_resp = client.get(f"/anchor-images/{anchor_files[0].name}")
        assert img_resp.status_code == 200
        assert img_resp.headers["content-type"].startswith("image/")
        assert client.get("/anchor-images/../../config/profile.yaml").status_code == 404

    return "5 tabs, 20 bucket/sort combinations, and anchor image serving returned 200 OK"


# ------------------------------------------------------------------ Check 2
@check("Sync & Rescore + HTMX feedback (Save, Owned, Pass reasons) update VfM weights")
def _():
    with tempfile.TemporaryDirectory() as td:
        paths = _copy_workspace_to_temp(Path(td))
        with _ScopedAppWorkspace(paths):
            with TestClient(app) as client:
                sync_resp = client.post("/api/sync", data={"scrape": "false"})
                assert sync_resp.status_code == 200
                assert "Sync &amp; Rescore complete" in sync_resp.text
                assert sync_resp.headers.get("HX-Trigger") == "dealsUpdated"

                eng = app.state.engine
                with Session(eng) as s:
                    pids = [p.id for p in s.scalars(select(Product).order_by(Product.id)).all()[:6]]
                    assert len(pids) >= 6
                    lw0 = s.execute(select(LearnedWeights).where(LearnedWeights.name == "default")).scalar_one()
                    initial_updates = lw0.n_updates
                    initial_fb_count = s.scalar(select(func.count()).select_from(UserFeedback)) or 0

                r_save = client.post(f"/api/feedback/{pids[0]}", data={"action": "save"})
                assert r_save.status_code == 200
                assert "Saved to Wishlist" in r_save.text

                r_owned = client.post(f"/api/feedback/{pids[1]}", data={"action": "owned"})
                assert r_owned.status_code == 200
                assert "Marked Owned in Wardrobe" in r_owned.text

                for idx, reason in enumerate(("fleece", "too_slim", "too_loud", "overpriced", "other")):
                    pid = pids[2 + (idx % 4)]
                    r_pass = client.post(
                        f"/api/feedback/{pid}",
                        data={"action": "pass", "reason": reason},
                    )
                    assert r_pass.status_code == 200
                    assert f"Passed ({reason})" in r_pass.text

                with Session(eng) as s:
                    lw = s.execute(select(LearnedWeights).where(LearnedWeights.name == "default")).scalar_one()
                    assert lw.n_updates == initial_updates + 7, lw.n_updates
                    assert abs((lw.w_goodness + lw.w_deal) - 1.0) < 1e-3
                    owned_item = s.execute(
                        select(WardrobeItem).where(WardrobeItem.product_id == pids[1])
                    ).scalar_one_or_none()
                    assert owned_item is not None
                    fb_count = s.scalar(select(func.count()).select_from(UserFeedback))
                    assert fb_count == initial_fb_count + 7

                # Wishlist SVG sparkline, 90-day low comparison, target price alert & removal
                w_resp = client.get("/wishlist")
                assert w_resp.status_code == 200
                assert "<svg" in w_resp.text and "<polyline" in w_resp.text
                assert "90d Low:" in w_resp.text

                t_resp = client.post(f"/api/wishlist/{pids[0]}/target", data={"target_price": "25.00"})
                assert t_resp.status_code == 200
                assert "25.00" in t_resp.text

                rm_resp = client.post(f"/api/wishlist/{pids[0]}/remove")
                assert rm_resp.status_code == 200

    return "Sync, Save, Owned, 5 Pass reasons, VfM update (n_updates=7), SVG sparkline & target alert OK"


# ------------------------------------------------------------------ Check 3
@check("Visual Dupe drawer, Wardrobe photo upload & Scout URL/Photo endpoints")
def _():
    with tempfile.TemporaryDirectory() as td:
        paths = _copy_workspace_to_temp(Path(td))
        with _ScopedAppWorkspace(paths):
            with TestClient(app) as client:
                eng = app.state.engine
                with Session(eng) as s:
                    target_p = s.scalars(
                        select(Product)
                        .where(Product.embedding.is_not(None), Product.current_price.is_not(None))
                        .order_by(Product.current_price.desc())
                    ).first()
                    assert target_p is not None

                dupe_resp = client.get(f"/api/dupes/{target_p.id}")
                assert dupe_resp.status_code == 200
                assert "Marqo-FashionSigLIP Visual Dupes" in dupe_resp.text

                # Wardrobe photo upload -> saved in anchor_dir, embedded, taste centroid updated
                photo_bytes = _png_bytes((24, 42, 78), (240, 238, 230))
                up_resp = client.post(
                    "/api/wardrobe/upload",
                    data={
                        "name": "Navy Reiss Merino Knit",
                        "brand": "Reiss",
                        "category": "knitwear_top",
                        "size_label": "M",
                        "fit_feedback": "ideal",
                    },
                    files={"file": ("navy_knit.png", photo_bytes, "image/png")},
                )
                assert up_resp.status_code == 200
                assert "Navy Reiss Merino Knit" in up_resp.text
                assert (paths["anchor_dir"] / "user_navy_reiss_merino_knit.png").is_file()

                # Scout URL: whitelisted Castore full-price item -> applies 15% student code
                scout_url_resp = client.post(
                    "/api/scout/url",
                    data={
                        "url": "https://castore.com/products/test-merino-quarter-zip",
                        "title": "Apex Merino Quarter-Zip",
                        "brand": "Castore",
                        "price": "100.00",
                        "rrp": "100.00",
                        "fabric": "100% Merino Wool",
                        "category": "knitwear_top",
                        "sizes": "M, L",
                        "save_to_db": "false",
                    },
                )
                assert scout_url_resp.status_code == 200
                assert "Whitelisted Store: Castore Steal of the Day" in scout_url_resp.text
                assert "£85.00" in scout_url_resp.text

                # Scout Photo: upload image -> G/D scoring + whitelisted visual dupes
                scout_photo_resp = client.post(
                    "/api/scout/photo",
                    data={
                        "title": "Navy Half-Zip Top",
                        "category": "knitwear_top",
                        "price": "120.00",
                        "max_price": "90.00",
                    },
                    files={"file": ("query.png", photo_bytes, "image/png")},
                )
                assert scout_photo_resp.status_code == 200
                assert "Cheaper Visual Alternatives Across Whitelisted Stores" in scout_photo_resp.text

                # Blocked domain detection via Scout URL
                blocked_src_resp = client.post(
                    "/api/config/sources",
                    data={"blocked_domains": "spam-dropship.example"},
                )
                assert blocked_src_resp.status_code == 200
                scout_blocked = client.post(
                    "/api/scout/url",
                    data={
                        "url": "https://shop.spam-dropship.example/p/hoodie",
                        "title": "Suspicious Hoodie",
                        "price": "25.00",
                    },
                )
                assert scout_blocked.status_code == 200
                assert "Blocked Domain" in scout_blocked.text

    return "Dupe drawer, Wardrobe anchor upload, Scout URL (student code & blocklist), and Scout Photo OK"


# ------------------------------------------------------------------ Check 4
@check("Profile & Rules YAML config validation & persistence endpoints")
def _():
    with tempfile.TemporaryDirectory() as td:
        paths = _copy_workspace_to_temp(Path(td))
        with _ScopedAppWorkspace(paths):
            with TestClient(app) as client:
                # 1) Profile quick field update + raw YAML update + invalid YAML 422 check
                r1 = client.post(
                    "/api/config/profile",
                    data={"name": "Alex", "height_cm": "172", "weight_kg": "71"},
                )
                assert r1.status_code == 200
                cfg_after = load_all_configs(paths["config_dir"])
                assert cfg_after.profile.user.name == "Alex"
                assert cfg_after.profile.user.height_cm == 172.0

                raw_profile = (paths["config_dir"] / "profile.yaml").read_text(encoding="utf-8")
                r1_yaml = client.post("/api/config/profile", data={"yaml_text": raw_profile})
                assert r1_yaml.status_code == 200

                r_bad = client.post("/api/config/profile", data={"yaml_text": "user: {height_cm: 999}"})
                assert r_bad.status_code == 422

                # 2) Sources update (blocklist + cross-gender) + raw YAML
                r2 = client.post(
                    "/api/config/sources",
                    data={
                        "cross_gender_enabled": "true",
                        "allowed_womens_categories": "footwear, outerwear",
                        "allowed_womens_sizes": "UK 8.5, EU 42.5, M",
                        "blocked_domains": "bad-retailer.example",
                    },
                )
                assert r2.status_code == 200
                cfg_src = load_all_configs(paths["config_dir"]).sources
                assert "bad-retailer.example" in cfg_src.blocked_domains

                raw_sources = (paths["config_dir"] / "sources.yaml").read_text(encoding="utf-8")
                assert client.post("/api/config/sources", data={"yaml_text": raw_sources}).status_code == 200

                # 3) Discounts update (add brand rule + portal toggle) + raw YAML
                r3 = client.post(
                    "/api/config/discounts",
                    data={
                        "add_brand": "Nike",
                        "add_discount_pct": "10",
                        "add_portal": "UNiDAYS",
                        "add_applies_to_sale": "true",
                    },
                )
                assert r3.status_code == 200
                nike_rule = load_all_configs(paths["config_dir"]).discounts.for_brand("Nike")
                assert nike_rule is not None and nike_rule.discount_pct == 10.0

                raw_disc = (paths["config_dir"] / "discounts.yaml").read_text(encoding="utf-8")
                assert client.post("/api/config/discounts", data={"yaml_text": raw_disc}).status_code == 200

    return "profile.yaml, sources.yaml, discounts.yaml form/YAML updates + 422 validation verified"


# ------------------------------------------------------------------ Check 5
@check("macOS launchd .plist validity & README.md documentation")
def _():
    plist_path = ROOT / "scripts" / "com.wardrobescout.app.plist"
    assert plist_path.is_file(), "Missing scripts/com.wardrobescout.app.plist"
    with plist_path.open("rb") as fh:
        plist = plistlib.load(fh)
    assert plist["Label"] == "com.wardrobescout.app"
    args = plist["ProgramArguments"]
    assert "uvicorn" in args[0] and "app.main:app" in args
    assert "127.0.0.1" in args and "8420" in args
    assert plist["RunAtLoad"] is True

    lint = subprocess.run(["plutil", "-lint", str(plist_path)], capture_output=True, text=True, check=False)
    assert lint.returncode == 0, f"plutil -lint failed: {lint.stdout} {lint.stderr}"

    readme_path = ROOT / "README.md"
    assert readme_path.is_file(), "Missing README.md"
    readme = readme_path.read_text(encoding="utf-8")
    for token in ("8420", "profile.yaml", "sources.yaml", "discounts.yaml", "launchctl", "anchor_images"):
        assert token in readme, f"README.md missing {token!r}"

    return "plistlib + plutil -lint OK; README.md covers setup, YAML configs & launchd"


# ------------------------------------------------------------------ Check 6
@check("Wardrobe CRUD, missing-image cleanup, detach, anchor toggle & delete")
def _():
    with tempfile.TemporaryDirectory() as td:
        paths = _copy_workspace_to_temp(Path(td))
        # Seed a non-visual benchmark garment inside the temp profile copy to verify fit-only anchor behavior
        temp_prof_path = paths["config_dir"] / "profile.yaml"
        temp_prof_data = yaml.safe_load(temp_prof_path.read_text(encoding="utf-8"))
        if not any(
            g["name"] == "Adidas Woven Mesh-Lined Tracksuit Bottoms"
            for g in temp_prof_data["benchmark_garments"]
        ):
            temp_prof_data["benchmark_garments"].append(
                {
                    "name": "Adidas Woven Mesh-Lined Tracksuit Bottoms",
                    "category": "track_pants",
                    "size_label": "M",
                    "fit_feedback": "ideal",
                    "visual_anchor": False,
                }
            )
            validated_prof = ProfileConfig.model_validate(temp_prof_data)
            temp_prof_path.write_text(
                yaml.safe_dump(validated_prof.model_dump(mode="json", exclude_none=True), sort_keys=False),
                encoding="utf-8",
            )
        with _ScopedAppWorkspace(paths):
            with TestClient(app) as client:
                eng = app.state.engine

                # 1) Uniqlo removed; Adidas has no photo & renders uniform No Photo · Fit Reference Only badge
                w_resp = client.get("/wardrobe")
                assert w_resp.status_code == 200
                assert "Uniqlo Pleated Wide-Tapered Trousers" not in w_resp.text
                assert "Adidas Woven Mesh-Lined Tracksuit Bottoms" in w_resp.text
                assert "No Photo · Fit Reference Only" in w_resp.text
                assert "Benchmark Anchor" not in w_resp.text
                assert "anchor_04_" not in w_resp.text
                assert "anchor_02_" not in w_resp.text
                assert 'name="use_as_visual_anchor"' not in w_resp.text
                assert "/toggle-anchor" not in w_resp.text

                with Session(eng) as s:
                    uniqlo_row = s.execute(
                        select(WardrobeItem).where(WardrobeItem.name == "Uniqlo Pleated Wide-Tapered Trousers")
                    ).scalar_one_or_none()
                    assert uniqlo_row is None, "Uniqlo benchmark should be removed"

                    adidas_row = s.execute(
                        select(WardrobeItem).where(WardrobeItem.name == "Adidas Woven Mesh-Lined Tracksuit Bottoms")
                    ).scalar_one_or_none()
                    assert adidas_row is not None
                    assert adidas_row.image_path is None
                    assert adidas_row.use_as_visual_anchor is False

                # 2) Missing image file on disk is cleared gracefully without regenerating placeholders
                canterbury_files = list(paths["anchor_dir"].glob("*canterbury*"))
                assert canterbury_files, "Expected copied Canterbury anchor file in temp dir"
                for f in canterbury_files:
                    f.unlink()

                w_missing = client.get("/wardrobe")
                assert w_missing.status_code == 200
                assert not list(paths["anchor_dir"].glob("*canterbury*")), "Placeholder should not regenerate"
                with Session(eng) as s:
                    cant_row = s.execute(
                        select(WardrobeItem).where(WardrobeItem.name == "Canterbury Stadium Track Pants")
                    ).scalar_one()
                    assert cant_row.image_path is None
                    assert cant_row.embedding is None
                    assert cant_row.use_as_visual_anchor is False

                # 3) Add owned item WITHOUT photo (optional photo + fit_feedback)
                add_no_photo = client.post(
                    "/api/wardrobe/upload",
                    data={
                        "name": "Charcoal Pleated Chinos",
                        "brand": "COS",
                        "category": "chinos",
                        "size_label": "32x30",
                        "fit_feedback": "ideal_thigh_room",
                        "notes": "Comfortable thigh room",
                    },
                )
                assert add_no_photo.status_code == 200
                assert "Charcoal Pleated Chinos" in add_no_photo.text
                assert "No Photo · Fit Reference Only" in add_no_photo.text

                with Session(eng) as s:
                    chinos = s.execute(
                        select(WardrobeItem).where(WardrobeItem.name == "Charcoal Pleated Chinos")
                    ).scalar_one()
                    assert chinos.image_path is None
                    assert chinos.use_as_visual_anchor is False
                    assert chinos.measurements is not None
                    assert chinos.measurements["thigh"]["hard_min"] == 24.0
                    assert chinos.measurements["thigh"]["max"] == 27.0
                    chinos_id = chinos.id

                    lw_before = s.execute(
                        select(LearnedWeights).where(LearnedWeights.name == "default")
                    ).scalar_one()
                    vec_before = bytes_to_embedding(lw_before.taste_embedding)
                    assert vec_before is not None

                # 4) Add owned item WITH distinct photo -> shifts taste centroid
                olive_bytes = _png_bytes((72, 92, 58), (235, 220, 140))
                add_photo = client.post(
                    "/api/wardrobe/upload",
                    data={
                        "name": "Olive Merino Jumper",
                        "brand": "Reiss",
                        "category": "knitwear_top",
                        "size_label": "L",
                        "fit_feedback": "slightly_loose",
                    },
                    files={"file": ("olive_jumper.png", olive_bytes, "image/png")},
                )
                assert add_photo.status_code == 200
                assert "Olive Merino Jumper" in add_photo.text
                olive_file = paths["anchor_dir"] / "user_olive_merino_jumper.png"
                assert olive_file.is_file()

                with Session(eng) as s:
                    olive_wi = s.execute(
                        select(WardrobeItem).where(WardrobeItem.name == "Olive Merino Jumper")
                    ).scalar_one()
                    assert olive_wi.use_as_visual_anchor is True
                    assert olive_wi.embedding is not None
                    olive_id = olive_wi.id
                    lw_with = s.execute(
                        select(LearnedWeights).where(LearnedWeights.name == "default")
                    ).scalar_one()
                    vec_with = bytes_to_embedding(lw_with.taste_embedding)
                    assert vec_with is not None
                    assert cosine_similarity(vec_before, vec_with) < 0.99999

                # 5) Automatic visual-anchor derivation via Love Rating (1★ excludes, >1★ includes; legacy toggle removed)
                assert client.post(f"/api/wardrobe/{olive_id}/toggle-anchor").status_code == 404
                rate_1 = client.post(f"/api/wardrobe/{olive_id}/rating", data={"rating": "1"})
                assert rate_1.status_code == 200
                assert "0.0× taste weight" in rate_1.text
                with Session(eng) as s:
                    olive_wi = s.get(WardrobeItem, olive_id)
                    assert olive_wi is not None
                    assert olive_wi.rating == 1
                    assert olive_wi.use_as_visual_anchor is False
                    lw_off = s.execute(
                        select(LearnedWeights).where(LearnedWeights.name == "default")
                    ).scalar_one()
                    vec_off = bytes_to_embedding(lw_off.taste_embedding)
                    assert vec_off is not None
                    assert cosine_similarity(vec_before, vec_off) > 0.9999

                rate_4 = client.post(f"/api/wardrobe/{olive_id}/rating", data={"rating": "4"})
                assert rate_4.status_code == 200
                with Session(eng) as s:
                    olive_wi = s.get(WardrobeItem, olive_id)
                    assert olive_wi is not None
                    assert olive_wi.rating == 4
                    assert olive_wi.use_as_visual_anchor is True
                    lw_on = s.execute(
                        select(LearnedWeights).where(LearnedWeights.name == "default")
                    ).scalar_one()
                    vec_on = bytes_to_embedding(lw_on.taste_embedding)
                    assert vec_on is not None
                    assert cosine_similarity(vec_before, vec_on) < 0.99999

                # 6) Detach Photo -> deletes file, clears image_path/embedding, keeps item, recomputes centroid
                det_resp = client.post(f"/api/wardrobe/{olive_id}/detach-image")
                assert det_resp.status_code == 200
                assert "Detached photo" in det_resp.text
                assert not olive_file.exists()
                with Session(eng) as s:
                    olive_wi = s.get(WardrobeItem, olive_id)
                    assert olive_wi is not None
                    assert olive_wi.image_path is None
                    assert olive_wi.embedding is None
                    assert olive_wi.use_as_visual_anchor is False
                    lw_det = s.execute(
                        select(LearnedWeights).where(LearnedWeights.name == "default")
                    ).scalar_one()
                    vec_det = bytes_to_embedding(lw_det.taste_embedding)
                    assert vec_det is not None
                    assert cosine_similarity(vec_before, vec_det) > 0.9999

                # 7) Add another photo item and test Delete (removes DB row + disk file + recomputes centroid)
                burgundy_bytes = _png_bytes((112, 28, 42), (242, 236, 224))
                add_del = client.post(
                    "/api/wardrobe/upload",
                    data={
                        "name": "Burgundy Cotton Polo",
                        "brand": "Sunspel",
                        "category": "polo",
                        "size_label": "M",
                        "fit_feedback": "slightly_tight",
                    },
                    files={"file": ("burgundy_polo.png", burgundy_bytes, "image/png")},
                )
                assert add_del.status_code == 200
                burgundy_file = paths["anchor_dir"] / "user_burgundy_cotton_polo.png"
                assert burgundy_file.is_file()
                with Session(eng) as s:
                    burg_wi = s.execute(
                        select(WardrobeItem).where(WardrobeItem.name == "Burgundy Cotton Polo")
                    ).scalar_one()
                    burg_id = burg_wi.id

                del_resp = client.post(f"/api/wardrobe/{burg_id}/delete")
                assert del_resp.status_code == 200
                assert "Removed &#39;Burgundy Cotton Polo&#39;" in del_resp.text
                assert f"/api/wardrobe/{burg_id}/delete" not in del_resp.text
                assert not burgundy_file.exists()
                with Session(eng) as s:
                    assert s.get(WardrobeItem, burg_id) is None

                del_chinos = client.post(f"/api/wardrobe/{chinos_id}/delete")
                assert del_chinos.status_code == 200
                with Session(eng) as s:
                    assert s.get(WardrobeItem, chinos_id) is None

    return "Wardrobe CRUD (optional photo, detach, anchor toggle, delete, missing-image cleanup) OK"


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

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

    print("Milestone 4 verification")
    print("========================")
    for name, ok, detail in results:
        print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  — {detail}" if ok and detail else ""))
        if not ok:
            print(detail)
    failed = sum(not ok for _, ok, _ in results)
    print(f"\n{len(results) - failed}/{len(results)} checks passed")
    sys.exit(1 if failed else 0)
