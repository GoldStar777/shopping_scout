"""Read-only diagnostic audit of the Wardrobe Scout pipeline and live SQLite DB.

Opens ``data/wardrobe.db`` strictly in read-only mode (``mode=ro``) without
triggering SQLAlchemy WAL pragmas or mutating any database, cache, or config.

Run:
    .venv/bin/python scripts/audit_pipeline.py
"""

from __future__ import annotations

import json
import sqlite3
import sys
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.config_loader import CONFIG_DIR, load_all_configs  # noqa: E402
from app.database import DEFAULT_DB_PATH, LearnedWeights, Product, WardrobeItem  # noqa: E402
from app.fit_engine import deduce_fit_profile, learn_fit_note_preferences  # noqa: E402
from app.ingestor import default_brand, source_default_gender  # noqa: E402
from app.scoring_engine import (  # noqa: E402
    learn_contextual_fabric_affinities,
    learn_styling_usage_preferences,
    score_product,
)
from app.vision_engine import DEFAULT_ANCHOR_DIR, DEFAULT_CACHE_PATH, bytes_to_embedding  # noqa: E402


def _parse_dt(raw: Any) -> Optional[datetime]:
    if raw is None:
        return None
    if isinstance(raw, datetime):
        return raw if raw.tzinfo else raw.replace(tzinfo=timezone.utc)
    s = str(raw).strip()
    if not s:
        return None
    s = s.replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(s)
        return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def _parse_json(raw: Any) -> Any:
    if raw is None or raw == "":
        return None
    if isinstance(raw, (dict, list)):
        return raw
    try:
        return json.loads(raw)
    except (ValueError, TypeError):
        return None


def _open_ro(path: Path) -> sqlite3.Connection:
    if not path.is_file():
        raise FileNotFoundError(f"Database not found at {path}")
    uri = f"file:{path.resolve()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def _is_empty_json_list(raw: Any) -> bool:
    parsed = _parse_json(raw)
    return not parsed


def main() -> None:
    cfg = load_all_configs(CONFIG_DIR)
    conn = _open_ro(DEFAULT_DB_PATH)

    try:
        print("=" * 80)
        print("WARDROBE SCOUT — LIVE PIPELINE READ-ONLY DIAGNOSTIC AUDIT")
        print("=" * 80)
        print(f"Database (mode=ro): {DEFAULT_DB_PATH}")
        print(f"Config dir:         {CONFIG_DIR}")
        print(f"Embedding cache:    {DEFAULT_CACHE_PATH} (exists={DEFAULT_CACHE_PATH.is_file()})")

        # ------------------------------------------------------------------
        # 0. LaunchAgents check
        # ------------------------------------------------------------------
        launch_dir = Path.home() / "Library" / "LaunchAgents"
        wardrobe_plists = sorted(launch_dir.glob("*wardrobe*")) if launch_dir.is_dir() else []
        print("\n[0] LaunchAgents")
        if wardrobe_plists:
            for pl in wardrobe_plists:
                print(f"  - {pl}")
        else:
            print("  - None found matching *wardrobe*")

        # ------------------------------------------------------------------
        # 1. Wardrobe items
        # ------------------------------------------------------------------
        wi_rows = conn.execute("SELECT * FROM wardrobe_items ORDER BY id").fetchall()
        wardrobe_objs: list[WardrobeItem] = []
        rating_counts: Counter[int] = Counter()
        cat_counts: Counter[str] = Counter()
        wi_with_img_col = 0
        wi_with_img_disk = 0
        wi_with_emb = 0
        wi_benchmarks = 0
        wi_visual_anchors = 0
        wi_with_size_guide = 0
        wi_with_notes = 0

        for r in wi_rows:
            wi = WardrobeItem(
                id=r["id"],
                name=r["name"],
                brand=r["brand"],
                category=r["category"],
                size_label=r["size_label"],
                fit_feedback=r["fit_feedback"],
                fit_rating=r["fit_rating"],
                colour=r["colour"],
                is_benchmark=bool(r["is_benchmark"]),
                use_as_visual_anchor=bool(r["use_as_visual_anchor"]),
                image_path=r["image_path"],
                embedding=r["embedding"],
                measurements=_parse_json(r["measurements"]),
                size_guide=_parse_json(r["size_guide"]),
                notes=r["notes"],
                rating=int(r["rating"]) if r["rating"] is not None else 4,
                user_notes=r["user_notes"],
                fabric_summary=r["fabric_summary"],
                fit_notes=r["fit_notes"],
                product_id=r["product_id"],
                created_at=_parse_dt(r["created_at"]),
            )
            wardrobe_objs.append(wi)
            rating_counts[wi.rating] += 1
            cat_counts[wi.category] += 1
            if wi.is_benchmark:
                wi_benchmarks += 1
            if wi.use_as_visual_anchor:
                wi_visual_anchors += 1
            if wi.embedding is not None:
                wi_with_emb += 1
            if wi.size_guide is not None:
                wi_with_size_guide += 1
            if (wi.user_notes or wi.notes or wi.fit_notes or "").strip():
                wi_with_notes += 1
            if wi.image_path:
                wi_with_img_col += 1
                p1 = Path(wi.image_path)
                if not p1.is_absolute():
                    p1 = ROOT / p1
                p2 = DEFAULT_ANCHOR_DIR / Path(wi.image_path).name
                if p1.is_file() or p2.is_file():
                    wi_with_img_disk += 1

        print("\n[1] Wardrobe Items Reality Check")
        print(f"  Total wardrobe_items:     {len(wardrobe_objs)}")
        print(f"  is_benchmark=True:        {wi_benchmarks}")
        print(f"  use_as_visual_anchor:     {wi_visual_anchors}")
        print(f"  With image_path (disk):   {wi_with_img_col} ({wi_with_img_disk} verified on disk)")
        print(f"  With embedding vector:    {wi_with_emb}")
        print(f"  With size_guide JSON:     {wi_with_size_guide}")
        print(f"  With notes/fit_notes:     {wi_with_notes}")
        print(f"  By Love Rating (1-5★):    {dict(sorted(rating_counts.items()))}")
        print(f"  By Category:              {dict(sorted(cat_counts.items()))}")

        # ------------------------------------------------------------------
        # 2. UserFeedback & Wishlist
        # ------------------------------------------------------------------
        fb_rows = conn.execute(
            "SELECT * FROM user_feedback ORDER BY created_at, id"
        ).fetchall()
        fb_grouped: Counter[tuple[str, str]] = Counter()
        saved_pids: set[int] = set()
        saved_with_target: set[int] = set()
        owned_pids: set[int] = set()
        passed_pids: set[int] = set()

        for r in fb_rows:
            act = str(r["action"])
            reason = (r["reason"] or "").strip()
            fb_grouped[(act, reason or "<none>")] += 1
            pid = int(r["product_id"])
            if act == "save":
                saved_pids.add(pid)
                if reason.startswith("target_price:"):
                    saved_with_target.add(pid)
            elif act == "owned":
                owned_pids.add(pid)
            elif act == "pass":
                passed_pids.add(pid)

        print("\n[2] UserFeedback & Wishlist Counts")
        print(f"  Total feedback rows:      {len(fb_rows)}")
        print(f"  Distinct saved (Wishlist):{len(saved_pids)} ({len(saved_with_target)} with target_price)")
        print(f"  Distinct owned (feedback):{len(owned_pids)}")
        print(f"  Distinct passed:          {len(passed_pids)}")
        print("  Grouped by (action, reason):")
        for (act, rsn), cnt in sorted(fb_grouped.items()):
            print(f"    - {act:<10} | {rsn:<28} : {cnt}")

        # ------------------------------------------------------------------
        # 3. LearnedWeights & Taste Centroid
        # ------------------------------------------------------------------
        lw_row = conn.execute(
            "SELECT * FROM learned_weights WHERE name = 'default'"
        ).fetchone()
        lw_obj: Optional[LearnedWeights] = None
        taste_centroid: Optional[np.ndarray] = None
        print("\n[3] LearnedWeights & Taste Centroid")
        if lw_row:
            lw_obj = LearnedWeights(
                id=lw_row["id"],
                name=lw_row["name"],
                w_goodness=float(lw_row["w_goodness"]),
                w_deal=float(lw_row["w_deal"]),
                bias=float(lw_row["bias"]),
                taste_embedding=lw_row["taste_embedding"],
                n_updates=int(lw_row["n_updates"]),
                updated_at=_parse_dt(lw_row["updated_at"]),
            )
            taste_centroid = bytes_to_embedding(lw_obj.taste_embedding)
            norm_val = float(np.linalg.norm(taste_centroid)) if taste_centroid is not None else 0.0
            dim_val = int(taste_centroid.size) if taste_centroid is not None else 0
            print(f"  w_goodness={lw_obj.w_goodness:.4f}, w_deal={lw_obj.w_deal:.4f}, bias={lw_obj.bias:.4f}, n_updates={lw_obj.n_updates}")
            print(f"  updated_at:      {lw_obj.updated_at}")
            print(f"  taste_embedding: present={taste_centroid is not None}, dim={dim_val}, l2_norm={norm_val:.6f}")
        else:
            print("  No 'default' row in learned_weights!")

        # ------------------------------------------------------------------
        # 4. Products by Source & Metadata Completeness
        # ------------------------------------------------------------------
        prod_rows = conn.execute("SELECT * FROM products ORDER BY id").fetchall()
        prod_by_source: dict[str, list[sqlite3.Row]] = defaultdict(list)
        product_objs: list[Product] = []
        for r in prod_rows:
            prod_by_source[r["source_name"]].append(r)
            product_objs.append(
                Product(
                    id=r["id"],
                    url=r["url"],
                    source_name=r["source_name"],
                    brand=r["brand"],
                    title=r["title"],
                    category=r["category"],
                    gender=r["gender"],
                    description=r["description"],
                    fabric=r["fabric"],
                    image_url=r["image_url"],
                    sizes_available=_parse_json(r["sizes_available"]),
                    current_price=r["current_price"],
                    rrp=r["rrp"],
                    currency=r["currency"],
                    in_stock=bool(r["in_stock"]),
                    tags=_parse_json(r["tags"]),
                    embedding=r["embedding"],
                    goodness_score=r["goodness_score"],
                    deal_score=r["deal_score"],
                    first_seen=_parse_dt(r["first_seen"]),
                    last_seen=_parse_dt(r["last_seen"]),
                )
            )

        print("\n[4] Configured Sources vs Live DB Products & Metadata Completeness")
        configured_names = [s.name for s in cfg.sources.whitelisted_sources]
        for s in cfg.sources.whitelisted_sources:
            rows = prod_by_source.get(s.name, [])
            in_stk = sum(1 for r in rows if r["in_stock"])
            oos = len(rows) - in_stk
            wishlist_cnt = sum(1 for r in rows if int(r["id"]) in saved_pids)
            batch_cnt = len(rows) - wishlist_cnt
            miss_fab = sum(1 for r in rows if not (r["fabric"] or "").strip())
            miss_sz = sum(1 for r in rows if _is_empty_json_list(r["sizes_available"]))
            no_disc = sum(
                1
                for r in rows
                if r["rrp"] is None or r["current_price"] is None or r["rrp"] <= r["current_price"]
            )
            miss_img = sum(1 for r in rows if not (r["image_url"] or "").strip())
            miss_emb = sum(1 for r in rows if r["embedding"] is None)
            miss_desc = sum(1 for r in rows if not (r["description"] or "").strip())
            firsts = [str(r["first_seen"])[:19] for r in rows if r["first_seen"]]
            lasts = [str(r["last_seen"])[:19] for r in rows if r["last_seen"]]
            print(
                f"  * {s.name} | type={s.type} | tier={s.tier} | enabled={s.enabled} "
                f"| default_brand={default_brand(s)} | default_gender={source_default_gender(s)}"
            )
            print(f"      URL: {s.url}")
            print(
                f"      Count={len(rows)} (batch_scraped={batch_cnt}, wishlist_saved={wishlist_cnt}, "
                f"in_stock={in_stk}, oos={oos}) | "
                f"miss_fabric={miss_fab}, empty_sizes={miss_sz}, no_rrp_disc={no_disc}, "
                f"miss_img={miss_img}, miss_emb={miss_emb}, miss_desc={miss_desc}"
            )
            if rows:
                print(f"      first_seen={min(firsts) if firsts else '—'} | last_seen={max(lasts) if lasts else '—'}")

        extra_sources = [k for k in sorted(prod_by_source) if k not in configured_names]
        if extra_sources:
            print("  Extra non-YAML sources in products table:")
            for src_name in extra_sources:
                rows = prod_by_source[src_name]
                in_stk = sum(1 for r in rows if r["in_stock"])
                miss_fab = sum(1 for r in rows if not (r["fabric"] or "").strip())
                miss_sz = sum(1 for r in rows if _is_empty_json_list(r["sizes_available"]))
                no_disc = sum(
                    1
                    for r in rows
                    if r["rrp"] is None or r["current_price"] is None or r["rrp"] <= r["current_price"]
                )
                miss_emb = sum(1 for r in rows if r["embedding"] is None)
                print(
                    f"  * {src_name}: Count={len(rows)} (in_stock={in_stk}) | "
                    f"miss_fabric={miss_fab}, empty_sizes={miss_sz}, no_rrp_disc={no_disc}, miss_emb={miss_emb}"
                )

        # ------------------------------------------------------------------
        # 5. PriceHistory Stats
        # ------------------------------------------------------------------
        ph_rows = conn.execute(
            "SELECT product_id, price, rrp, in_stock, scraped_at FROM price_history ORDER BY product_id, scraped_at, id"
        ).fetchall()
        ph_by_pid: dict[int, list[tuple[float, Optional[float], bool, Optional[datetime]]]] = defaultdict(list)
        all_ph_dts: list[datetime] = []
        now_utc = datetime.now(timezone.utc)
        cutoff_90d = now_utc - timedelta(days=90)
        lows_90d: dict[int, float] = {}

        for r in ph_rows:
            pid = int(r["product_id"])
            price = float(r["price"])
            rrp = float(r["rrp"]) if r["rrp"] is not None else None
            stk = bool(r["in_stock"])
            dt = _parse_dt(r["scraped_at"])
            ph_by_pid[pid].append((price, rrp, stk, dt))
            if dt is not None:
                all_ph_dts.append(dt)
                if dt >= cutoff_90d:
                    if pid not in lows_90d or price < lows_90d[pid]:
                        lows_90d[pid] = price

        multi_obs = sum(1 for lst in ph_by_pid.values() if len(lst) > 1)
        single_obs = sum(1 for lst in ph_by_pid.values() if len(lst) == 1)
        zero_obs = sum(1 for p in product_objs if p.id not in ph_by_pid)
        price_drops = 0
        price_rises = 0
        price_varied = 0
        for pid, lst in ph_by_pid.items():
            prices = [x[0] for x in lst]
            if min(prices) < max(prices) - 1e-6:
                price_varied += 1
            if prices[-1] < max(prices) - 1e-6:
                price_drops += 1
            if prices[-1] > min(prices) + 1e-6:
                price_rises += 1

        print("\n[5] PriceHistory Lifecycle & Snapshots")
        print(f"  Total price_history rows:    {len(ph_rows)}")
        print(f"  Products with >1 obs:        {multi_obs}")
        print(f"  Products with ==1 obs:       {single_obs}")
        print(f"  Products with 0 obs:         {zero_obs}")
        print(f"  Products with varied price:  {price_varied}")
        print(f"  Latest < max hist (drops):   {price_drops}")
        print(f"  Latest > min hist (rises):   {price_rises}")
        if all_ph_dts:
            print(f"  Oldest snapshot:             {min(all_ph_dts).isoformat()}")
            print(f"  Newest snapshot:             {max(all_ph_dts).isoformat()}")

        # ------------------------------------------------------------------
        # 6. Live In-Memory Scoring, Buckets & Top 10 Daily Deals
        # ------------------------------------------------------------------
        fit_profile = deduce_fit_profile(cfg.profile, wardrobe_items=wardrobe_objs)
        fabric_aff = learn_contextual_fabric_affinities(wardrobe_objs)
        fit_note_prefs = learn_fit_note_preferences(wardrobe_objs)
        styling_prefs = learn_styling_usage_preferences(wardrobe_objs)

        scored_entries: list[tuple[Product, Any]] = []
        bucket_overall: Counter[str] = Counter()
        bucket_by_source: dict[str, Counter[str]] = defaultdict(Counter)
        score_drift = 0

        for prod in product_objs:
            sp = score_product(
                prod,
                session=None,
                profile=cfg.profile,
                discounts_cfg=cfg.discounts,
                sources_cfg=cfg.sources,
                fit_profile=fit_profile,
                taste_centroid=taste_centroid,
                low_90d=lows_90d.get(prod.id),
                weights=lw_obj,
                fabric_affinities=fabric_aff,
                fit_note_prefs=fit_note_prefs,
                styling_prefs=styling_prefs,
                persist=False,
            )
            scored_entries.append((prod, sp))
            bucket_overall[sp.bucket] += 1
            bucket_by_source[prod.source_name][sp.bucket] += 1
            if (
                prod.goodness_score is None
                or prod.deal_score is None
                or abs(float(prod.goodness_score) - sp.goodness_score) > 0.11
                or abs(float(prod.deal_score) - sp.deal_score) > 0.11
            ):
                score_drift += 1

        print("\n[6] Bucket Distribution (Live Re-scored In-Memory)")
        print(f"  Total products scored: {len(scored_entries)} (DB persisted score drift count: {score_drift})")
        print(f"  Overall buckets:       {dict(bucket_overall)}")
        print("  Buckets by source:")
        for src_name in sorted(bucket_by_source):
            print(f"    - {src_name:<32} : {dict(bucket_by_source[src_name])}")

        print("\n[7] Active Learned Profiles Summary")
        print("  Deduced FitProfile targets:")
        for cat_k, tgt in sorted(fit_profile.targets.items()):
            meas_str = ", ".join(f"{k}={v.min:g}-{v.max:g}{v.unit}" for k, v in tgt.measurements.items())
            print(f"    - {cat_k:<16} sizes={tgt.recommended_sizes} | {meas_str} | conf={tgt.confidence:.2f} | src={tgt.extrapolated_from or 'direct'}")
        print(f"  Contextual Fabric Affinities: {fabric_aff.affinities}")
        print(f"  Contextual Fit-Note Importances: {fit_note_prefs.importance}")
        print(f"  Contextual Styling Affinities: {styling_prefs.affinities}")

        # Sort identically to /deals default (sort="vfm")
        scored_entries.sort(
            key=lambda pair: (
                -pair[1].vfm_utility,
                -pair[1].goodness_score,
                -pair[1].deal_score,
            )
        )

        print("\n[8] Top 10 Currently Ranked Daily Deals (sort=vfm)")
        for rank, (prod, sp) in enumerate(scored_entries[:10], start=1):
            pb = sp.price_breakdown
            obs_cnt = len(ph_by_pid.get(prod.id, []))
            gaps: list[str] = []
            if not (prod.fabric or "").strip():
                gaps.append("missing fabric (relies on title/desc keywords only)")
            if not prod.sizes_available:
                gaps.append("empty sizes_available (fit_sub misses size check, stays near 55)")
            if prod.embedding is None:
                gaps.append("missing embedding (visual_sub defaulted to 50.0)")
            if obs_cnt == 0:
                gaps.append("0 PriceHistory rows (low_sub defaulted to 75/50)")
            elif obs_cnt == 1:
                gaps.append("only 1 PriceHistory obs (historical_low auto-inflated to 100.0)")
            if not pb.is_on_sale and not pb.student_code_applied:
                gaps.append("no RRP discount & no student promo (rrp_discount=0, promo=0)")
            if not (prod.description or "").strip():
                gaps.append("missing description")

            print("-" * 80)
            print(
                f"#{rank} [ID {prod.id}] {sp.title}\n"
                f"   Source: {sp.source_name} | Brand: {sp.brand or '—'} | Category: {sp.category or '—'} | In Stock: {prod.in_stock}\n"
                f"   Price: £{pb.sticker_price:.2f} sticker -> £{pb.effective_price:.2f} effective "
                f"(RRP £{pb.rrp:.2f}, RRP disc {pb.rrp_discount_pct:.1f}%, Total disc {pb.total_discount_pct:.1f}%"
                f"{f', Student -{pb.student_discount_pct:.0f}% ({pb.student_portal})' if pb.student_code_applied else ''})\n"
                f"   90d Low: {f'£{sp.low_90d:.2f}' if sp.low_90d is not None else 'None'} ({obs_cnt} PriceHistory obs)\n"
                f"   Scores: G={sp.goodness_score:.1f} | D={sp.deal_score:.1f} | VfM={sp.vfm_utility:.1f} | Bucket={sp.bucket}\n"
                f"   Visual Cosine: {sp.visual_similarity if sp.visual_similarity is not None else 'None'} (visual_sub={sp.subscores['visual']})\n"
                f"   G Subscores: visual={sp.subscores['visual']}, style={sp.subscores['style']}, "
                f"fabric={sp.subscores['fabric']}, fit={sp.subscores['fit']}, "
                f"brand_aff={sp.subscores['brand_affinity']:+.1f}, fab_aff={sp.subscores['fabric_affinity']:+.1f}, "
                f"fit_notes={sp.subscores['fit_notes_adj']:+.1f}, style_notes={sp.subscores['styling_notes_adj']:+.1f}\n"
                f"   D Subscores: rrp_disc={sp.subscores['rrp_discount']}, hist_low={sp.subscores['historical_low']}, "
                f"student_promo={sp.subscores['student_promo']}, fabric_val={sp.subscores['fabric_value']}\n"
                f"   Badges: {sp.badges}\n"
                f"   Sizes: {prod.sizes_available or []} | Fabric: {prod.fabric or '—'}\n"
                f"   Metadata Gaps / Score Notes: {gaps if gaps else ['None']}"
            )
    finally:
        conn.close()


if __name__ == "__main__":
    main()
