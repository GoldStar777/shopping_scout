"""Automated daily morning scrape, image embedding, and scoring entrypoint.

Run manually:
    .venv/bin/python scripts/daily_scrape.py

Scheduled automatically via ~/Library/LaunchAgents/com.wardrobescout.scraper.plist.
All data remains 100% local (AGENT_RULES.md §3).
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
from pathlib import Path
from typing import Any, Optional, Sequence

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sqlalchemy.orm import Session  # noqa: E402

from app.config_loader import CONFIG_DIR, load_all_configs  # noqa: E402
from app.database import DEFAULT_DB_PATH, init_db  # noqa: E402
from app.ingestor import run_ingestion  # noqa: E402
from app.scoring_engine import score_all_products, update_rocchio_taste_vector  # noqa: E402
from app.vision_engine import (  # noqa: E402
    DEFAULT_ANCHOR_DIR,
    DEFAULT_CACHE_PATH,
    embed_anchor_images,
    sync_benchmark_wardrobe,
)

DEFAULT_MAX_SHOPIFY_PAGES = 2
DEFAULT_MAX_PRODUCTS_PER_SOURCE = 150
DEFAULT_DETAIL_FABRIC_LIMIT = 25

log = logging.getLogger("wardrobescout.daily_scrape")


def _configure_logging() -> None:
    """Route INFO logs to stdout and WARNING/ERROR logs to stderr for launchd logs."""
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")

    stdout_handler = logging.StreamHandler(sys.stdout)
    stdout_handler.setLevel(logging.INFO)
    stdout_handler.addFilter(lambda rec: rec.levelno < logging.WARNING)
    stdout_handler.setFormatter(formatter)

    stderr_handler = logging.StreamHandler(sys.stderr)
    stderr_handler.setLevel(logging.WARNING)
    stderr_handler.setFormatter(formatter)

    root = logging.getLogger()
    root.handlers.clear()
    root.setLevel(logging.INFO)
    root.addHandler(stdout_handler)
    root.addHandler(stderr_handler)


async def run_daily_scrape(
    *,
    db_path: Path = DEFAULT_DB_PATH,
    config_dir: Path = CONFIG_DIR,
    anchor_dir: Path = DEFAULT_ANCHOR_DIR,
    cache_path: Path = DEFAULT_CACHE_PATH,
    max_shopify_pages: int = DEFAULT_MAX_SHOPIFY_PAGES,
    max_products_per_source: int = DEFAULT_MAX_PRODUCTS_PER_SOURCE,
    detail_fabric_limit: int = DEFAULT_DETAIL_FABRIC_LIMIT,
    sources: Optional[Sequence[str]] = None,
    skip_scrape: bool = False,
) -> dict[str, Any]:
    """Run ingestion, anchor/product Marqo-FashionSigLIP embedding, centroid update, and rescore."""
    cfg = load_all_configs(config_dir)
    engine = init_db(db_path)

    ingest_results = []
    try:
        if not skip_scrape:
            log.info(
                "Starting daily scrape (max_shopify_pages=%d, max_products_per_source=%d, detail_fabric_limit=%d)",
                max_shopify_pages,
                max_products_per_source,
                detail_fabric_limit,
            )
            ingest_results = await run_ingestion(
                names=sources,
                sources_cfg=cfg.sources,
                engine=engine,
                max_shopify_pages=max_shopify_pages,
                max_products_per_source=max_products_per_source,
                detail_fabric_limit=detail_fabric_limit,
            )
            for res in ingest_results:
                msg_suffix = f" ({res.message})" if res.message else ""
                log.info(
                    "Source %-28s status=%s method=%s scraped=%d saved=%d created=%d updated=%d "
                    "price_rows=%d reconciled_oos=%d truncated=%s%s",
                    res.source_name,
                    res.status,
                    res.method or "-",
                    res.scraped,
                    res.saved,
                    res.created,
                    res.updated,
                    res.price_rows,
                    res.reconciled_oos,
                    res.truncated,
                    msg_suffix,
                )
        else:
            log.info("Skipping live scrape (--skip-scrape); proceeding to embedding & rescoring.")

        with Session(engine) as session:
            sync_benchmark_wardrobe(session, profile=cfg.profile, anchor_dir=anchor_dir)
            embed_anchor_images(
                session,
                anchor_dir=anchor_dir,
                profile=cfg.profile,
                cache_path=cache_path,
            )
            update_rocchio_taste_vector(
                session,
                anchor_dir=anchor_dir,
                cache_path=cache_path,
                profile=cfg.profile,
            )
            scored = score_all_products(
                session,
                embed_missing=True,
                anchor_dir=anchor_dir,
                cache_path=cache_path,
            )
            session.commit()

        buckets = {
            "Unicorn": sum(1 for sp in scored if sp.bucket == "Unicorn"),
            "Grail": sum(1 for sp in scored if sp.bucket == "Grail"),
            "Steal": sum(1 for sp in scored if sp.bucket == "Steal"),
            "Standard": sum(1 for sp in scored if sp.bucket == "Standard"),
        }
        ok_count = sum(1 for r in ingest_results if r.status == "ok")
        total_saved = sum(r.saved for r in ingest_results)
        total_price_rows = sum(r.price_rows for r in ingest_results)
        total_reconciled_oos = sum(r.reconciled_oos for r in ingest_results)
        log.info(
            "Daily run complete: sources_ok=%d/%d saved=%d price_rows=%d reconciled_oos=%d "
            "scored=%d buckets=%s",
            ok_count,
            len(ingest_results),
            total_saved,
            total_price_rows,
            total_reconciled_oos,
            len(scored),
            buckets,
        )
        return {
            "ingest_results": ingest_results,
            "sources_ok": ok_count,
            "sources_total": len(ingest_results),
            "saved": total_saved,
            "price_rows": total_price_rows,
            "reconciled_oos": total_reconciled_oos,
            "total_scored": len(scored),
            "buckets": buckets,
        }
    finally:
        engine.dispose()


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Wardrobe Scout daily morning scrape & rescore.")
    parser.add_argument("--max-shopify-pages", type=int, default=DEFAULT_MAX_SHOPIFY_PAGES)
    parser.add_argument("--max-products-per-source", type=int, default=DEFAULT_MAX_PRODUCTS_PER_SOURCE)
    parser.add_argument("--detail-fabric-limit", type=int, default=DEFAULT_DETAIL_FABRIC_LIMIT)
    parser.add_argument("--sources", nargs="*", default=None, help="Optional subset of source names")
    parser.add_argument("--skip-scrape", action="store_true", help="Only embed missing images and rescore")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    _configure_logging()
    args = _parse_args(argv)
    try:
        asyncio.run(
            run_daily_scrape(
                max_shopify_pages=args.max_shopify_pages,
                max_products_per_source=args.max_products_per_source,
                detail_fabric_limit=args.detail_fabric_limit,
                sources=args.sources,
                skip_scrape=args.skip_scrape,
            )
        )
        return 0
    except Exception:
        log.exception("Daily scrape failed")
        return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
