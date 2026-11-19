"""Local visual taste & similarity engine powered by ``Marqo/marqo-fashionSigLIP``.

All inference and embedding caching stays 100% local (AGENT_RULES.md §3):
- Auto-selects Apple Silicon ``mps`` when available, otherwise ``cuda`` or ``cpu``.
- Caches image/text embeddings in a local SQLite cache (``data/embedding_cache.sqlite``)
  as well as on ``WardrobeItem.embedding`` / ``Product.embedding`` so images are
  never re-encoded unnecessarily.
- Embeds anchor wardrobe images from ``data/anchor_images/`` and computes the user's
  positive taste centroid.
- Supports on-demand product image downloading & embedding with graceful fallback
  (returns ``None`` on network/decode failures).
- Provides ``find_visual_dupes`` to discover cheaper visual lookalikes across
  whitelisted stores.
"""

from __future__ import annotations

import hashlib
import logging
import os
import re
import sqlite3
import threading
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any, Optional, Sequence
from urllib.parse import unquote, urlparse

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def _enable_offline_if_cached() -> None:
    """Use cached HuggingFace snapshot offline when model weights already exist locally."""
    snapshots = (
        Path.home()
        / ".cache"
        / "huggingface"
        / "hub"
        / "models--Marqo--marqo-fashionSigLIP"
        / "snapshots"
    )
    if snapshots.is_dir() and any(snapshots.glob("*/open_clip_model.safetensors")):
        os.environ.setdefault("HF_HUB_OFFLINE", "1")


_enable_offline_if_cached()

import httpx
import numpy as np
import torch
from PIL import Image, ImageDraw, UnidentifiedImageError
from sqlalchemy import select
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from app.config_loader import (
    DiscountsConfig,
    ProfileConfig,
    SourcesConfig,
    load_discounts,
    load_profile,
    load_sources,
)
from app.database import (
    FeedbackAction,
    LearnedWeights,
    Product,
    UserFeedback,
    WardrobeItem,
    init_db,
    utcnow,
)
from app.fit_engine import deduce_fit_profile, fit_feedback_to_rating
from app.ingestor import USER_AGENT, is_blocked_domain

log = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ANCHOR_DIR = PROJECT_ROOT / "data" / "anchor_images"
DEFAULT_CACHE_PATH = PROJECT_ROOT / "data" / "embedding_cache.sqlite"

MODEL_ID = "hf-hub:Marqo/marqo-fashionSigLIP"
EMBEDDING_DIM = 768
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
RATING_WEIGHTS: dict[int, float] = {
    5: 1.5,
    4: 1.0,
    3: 0.5,
    2: 0.15,
    1: 0.0,
}
WISHLIST_TASTE_WEIGHT: float = 0.85


def rating_to_weight(rating: Optional[int]) -> float:
    """Map a 1–5 wardrobe love rating to its visual centroid weight."""
    if rating is None:
        return 1.0
    clamped = max(1, min(5, int(rating)))
    return RATING_WEIGHTS[clamped]


# ---------------------------------------------------------------------------
# Device & vector math helpers
# ---------------------------------------------------------------------------
def get_device(preferred: Optional[str] = None) -> str:
    """Return ``mps`` on Apple Silicon if available, else ``cuda`` or ``cpu``."""
    if preferred:
        pref = preferred.lower().strip()
        if pref == "mps" and torch.backends.mps.is_available() and torch.backends.mps.is_built():
            return "mps"
        if pref == "cuda" and torch.cuda.is_available():
            return "cuda"
        if pref == "cpu":
            return "cpu"
    if torch.backends.mps.is_available() and torch.backends.mps.is_built():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def l2_normalize(vec: np.ndarray) -> np.ndarray:
    """Return a 1D L2-normalized ``float32`` vector (zero-safe)."""
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(arr))
    if norm > 1e-12:
        arr = arr / norm
    return arr.astype(np.float32, copy=False)


def embedding_to_bytes(vec: np.ndarray) -> bytes:
    """Serialize a 1D vector into normalized ``float32`` bytes."""
    return l2_normalize(vec).tobytes()


def bytes_to_embedding(blob: Optional[bytes]) -> Optional[np.ndarray]:
    """Deserialize ``float32`` bytes back into a 1D numpy vector."""
    if not blob:
        return None
    arr = np.frombuffer(blob, dtype=np.float32).copy()
    if arr.size == 0:
        return None
    return arr


def cosine_similarity(vec_a: Optional[np.ndarray], vec_b: Optional[np.ndarray]) -> float:
    """Compute cosine similarity in ``[-1.0, 1.0]`` between two vectors."""
    if vec_a is None or vec_b is None:
        return 0.0
    a = np.asarray(vec_a, dtype=np.float32).reshape(-1)
    b = np.asarray(vec_b, dtype=np.float32).reshape(-1)
    if a.size == 0 or b.size == 0 or a.size != b.size:
        return 0.0
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    return float(np.clip(float(np.dot(a, b)) / (na * nb), -1.0, 1.0))


def _slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def _file_cache_key(path: Path) -> str:
    h = hashlib.sha256(path.read_bytes()).hexdigest()
    return f"file:{h}"


def _url_cache_key(url: str) -> str:
    return f"url:{url.strip()}"


def _text_cache_key(text: str) -> str:
    h = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return f"text:{h}"


# ---------------------------------------------------------------------------
# Local SQLite embedding cache
# ---------------------------------------------------------------------------
class EmbeddingCache:
    """Lightweight local SQLite cache preventing duplicate image/text encodings."""

    def __init__(self, db_path: Path | str = DEFAULT_CACHE_PATH):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.execute("PRAGMA journal_mode=WAL")
        return conn

    def _init_schema(self) -> None:
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS embedding_cache (
                        cache_key TEXT PRIMARY KEY,
                        model_id TEXT NOT NULL,
                        dim INTEGER NOT NULL,
                        embedding BLOB NOT NULL,
                        updated_at TEXT NOT NULL
                    )
                    """
                )
                conn.commit()
            finally:
                conn.close()

    def get(self, cache_key: str, *, model_id: str = MODEL_ID) -> Optional[np.ndarray]:
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute(
                    "SELECT embedding FROM embedding_cache WHERE cache_key = ? AND model_id = ?",
                    (cache_key, model_id),
                ).fetchone()
            finally:
                conn.close()
        return bytes_to_embedding(row[0]) if row else None

    def get_many(self, cache_keys: Sequence[str], *, model_id: str = MODEL_ID) -> dict[str, np.ndarray]:
        keys = [k for k in dict.fromkeys(cache_keys) if k]
        if not keys:
            return {}
        out: dict[str, np.ndarray] = {}
        with self._lock:
            conn = self._connect()
            try:
                for start in range(0, len(keys), 500):
                    chunk = keys[start : start + 500]
                    placeholders = ",".join("?" for _ in chunk)
                    rows = conn.execute(
                        f"SELECT cache_key, embedding FROM embedding_cache "
                        f"WHERE model_id = ? AND cache_key IN ({placeholders})",
                        [model_id, *chunk],
                    ).fetchall()
                    for k, blob in rows:
                        vec = bytes_to_embedding(blob)
                        if vec is not None:
                            out[k] = vec
            finally:
                conn.close()
        return out

    def set(self, cache_key: str, vec: np.ndarray, *, model_id: str = MODEL_ID) -> None:
        self.set_many([(cache_key, vec)], model_id=model_id)

    def set_many(
        self, items: Sequence[tuple[str, np.ndarray]], *, model_id: str = MODEL_ID
    ) -> None:
        if not items:
            return
        now = utcnow().isoformat()
        rows = [
            (key, model_id, int(l2_normalize(vec).size), embedding_to_bytes(vec), now)
            for key, vec in items
        ]
        with self._lock:
            conn = self._connect()
            try:
                conn.executemany(
                    """
                    INSERT INTO embedding_cache (cache_key, model_id, dim, embedding, updated_at)
                    VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(cache_key) DO UPDATE SET
                        model_id = excluded.model_id,
                        dim = excluded.dim,
                        embedding = excluded.embedding,
                        updated_at = excluded.updated_at
                    """,
                    rows,
                )
                conn.commit()
            finally:
                conn.close()

    def count(self) -> int:
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute("SELECT COUNT(*) FROM embedding_cache").fetchone()
            finally:
                conn.close()
        return int(row[0]) if row else 0


# ---------------------------------------------------------------------------
# Marqo-FashionSigLIP lazy model wrapper
# ---------------------------------------------------------------------------
class FashionSigLIPEngine:
    """Lazy-loading wrapper around ``Marqo/marqo-fashionSigLIP`` via ``open_clip``."""

    def __init__(
        self,
        model_id: str = MODEL_ID,
        preferred_device: Optional[str] = None,
    ):
        self.model_id = model_id
        self.device = get_device(preferred_device)
        self._model = None
        self._preprocess = None
        self._tokenizer = None
        self._lock = threading.Lock()
        self.encode_calls = 0

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        with self._lock:
            if self._model is not None:
                return
            _enable_offline_if_cached()
            import open_clip

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model, _, preprocess = open_clip.create_model_and_transforms(self.model_id)
            model = model.to(self.device)
            model.eval()
            self._model = model
            self._preprocess = preprocess
            log.info("Loaded %s on device=%s", self.model_id, self.device)

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def encode_pil_images(
        self, images: Sequence[Image.Image], batch_size: int = 16
    ) -> list[np.ndarray]:
        """Encode PIL images into L2-normalized ``float32`` embeddings."""
        if not images:
            return []
        self._ensure_loaded()
        assert self._model is not None and self._preprocess is not None

        out: list[np.ndarray] = []
        with self._lock:
            for start in range(0, len(images), batch_size):
                chunk = images[start : start + batch_size]
                tensors = torch.stack([self._preprocess(img.convert("RGB")) for img in chunk])
                try:
                    with torch.no_grad():
                        feats = self._model.encode_image(tensors.to(self.device))
                        feats = feats / feats.norm(dim=-1, keepdim=True).clamp(min=1e-12)
                        arr = feats.detach().cpu().numpy().astype(np.float32, copy=False)
                except RuntimeError as exc:
                    if self.device != "mps":
                        raise
                    log.warning("MPS inference error (%s); falling back to CPU", exc)
                    self.device = "cpu"
                    self._model = self._model.to("cpu")
                    with torch.no_grad():
                        feats = self._model.encode_image(tensors.to("cpu"))
                        feats = feats / feats.norm(dim=-1, keepdim=True).clamp(min=1e-12)
                        arr = feats.detach().cpu().numpy().astype(np.float32, copy=False)
                self.encode_calls += len(chunk)
                for row in arr:
                    out.append(l2_normalize(row))
        return out

    def encode_pil_image(self, image: Image.Image) -> np.ndarray:
        return self.encode_pil_images([image])[0]

    def encode_texts(self, texts: Sequence[str], batch_size: int = 16) -> list[np.ndarray]:
        """Encode text descriptions into L2-normalized ``float32`` embeddings."""
        if not texts:
            return []
        self._ensure_loaded()
        assert self._model is not None

        if self._tokenizer is None:
            try:
                import open_clip

                self._tokenizer = open_clip.get_tokenizer(self.model_id)
            except ImportError:
                self._tokenizer = False  # mark unavailable without transformers

        if self._tokenizer is False:
            # Render deterministic text cards when optional HF transformers tokenizer isn't installed.
            cards: list[Image.Image] = []
            for txt in texts:
                im = Image.new("RGB", (224, 224), (242, 244, 248))
                draw = ImageDraw.Draw(im)
                draw.text((12, 96), str(txt)[:160], fill=(24, 28, 36))
                cards.append(im)
            return self.encode_pil_images(cards, batch_size=batch_size)

        out: list[np.ndarray] = []
        with self._lock:
            for start in range(0, len(texts), batch_size):
                chunk = list(texts[start : start + batch_size])
                tokens = self._tokenizer(chunk)
                try:
                    with torch.no_grad():
                        feats = self._model.encode_text(tokens.to(self.device))
                        feats = feats / feats.norm(dim=-1, keepdim=True).clamp(min=1e-12)
                        arr = feats.detach().cpu().numpy().astype(np.float32, copy=False)
                except RuntimeError as exc:
                    if self.device != "mps":
                        raise
                    log.warning("MPS text inference error (%s); falling back to CPU", exc)
                    self.device = "cpu"
                    self._model = self._model.to("cpu")
                    with torch.no_grad():
                        feats = self._model.encode_text(tokens.to("cpu"))
                        feats = feats / feats.norm(dim=-1, keepdim=True).clamp(min=1e-12)
                        arr = feats.detach().cpu().numpy().astype(np.float32, copy=False)
                self.encode_calls += len(chunk)
                for row in arr:
                    out.append(l2_normalize(row))
        return out


_DEFAULT_ENGINE: Optional[FashionSigLIPEngine] = None


def get_vision_engine() -> FashionSigLIPEngine:
    """Return the process-wide lazy ``FashionSigLIPEngine`` singleton."""
    global _DEFAULT_ENGINE
    if _DEFAULT_ENGINE is None:
        _DEFAULT_ENGINE = FashionSigLIPEngine()
    return _DEFAULT_ENGINE


# ---------------------------------------------------------------------------
# Anchor garment visual seeding & embedding
# ---------------------------------------------------------------------------
def ensure_anchor_images(
    anchor_dir: Path = DEFAULT_ANCHOR_DIR,
    profile: Optional[ProfileConfig] = None,
) -> list[Path]:
    """Return sorted existing image paths in ``anchor_dir`` without synthesizing fakes."""
    del profile
    anchor_dir = Path(anchor_dir)
    anchor_dir.mkdir(parents=True, exist_ok=True)
    return sorted(
        p for p in anchor_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def _resolve_anchor_path(image_path: str, anchor_dir: Path = DEFAULT_ANCHOR_DIR) -> Path:
    p = Path(image_path)
    if p.is_absolute():
        return p
    return Path(anchor_dir) / p.name


def _rel_anchor_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(PROJECT_ROOT.resolve()))
    except ValueError:
        return str(path.resolve())


def _match_anchor_image(name: str, files: list[Path]) -> Optional[Path]:
    slug = _slugify(name)
    for f in files:
        f_slug = _slugify(f.stem)
        if slug in f_slug or f_slug in slug:
            return f
    tokens = [t for t in slug.split("_") if len(t) > 2]
    best: Optional[Path] = None
    best_score = 0
    for f in files:
        f_slug = _slugify(f.stem)
        score = sum(1 for t in tokens if t in f_slug)
        if score > best_score:
            best_score = score
            best = f
    return best if best_score >= 2 else None


def sync_benchmark_wardrobe(
    session: Session,
    profile: Optional[ProfileConfig] = None,
    anchor_dir: Path = DEFAULT_ANCHOR_DIR,
) -> list[WardrobeItem]:
    """Sync ``profile.yaml`` benchmark garments & ``anchor_images/`` into ``wardrobe_items``."""
    prof = profile or load_profile()
    fit_profile = deduce_fit_profile(prof)
    files = ensure_anchor_images(anchor_dir, prof)
    benchmark_names = {bm.name for bm in prof.benchmark_garments}

    # Remove stale benchmark rows that were removed from profile.yaml.
    for existing_bm in session.scalars(
        select(WardrobeItem).where(WardrobeItem.is_benchmark.is_(True))
    ).all():
        if existing_bm.name not in benchmark_names:
            session.delete(existing_bm)
    session.flush()

    used_files: set[Path] = set()
    # Gracefully clear missing image_path references across all existing wardrobe rows.
    for existing_row in session.scalars(select(WardrobeItem)).all():
        if existing_row.image_path:
            resolved = _resolve_anchor_path(existing_row.image_path, anchor_dir)
            if resolved.is_file():
                used_files.add(resolved.resolve())
            else:
                existing_row.image_path = None
                if existing_row.product_id is None:
                    existing_row.embedding = None
                existing_row.use_as_visual_anchor = False

    items: list[WardrobeItem] = []

    for bm in prof.benchmark_garments:
        row = session.execute(
            select(WardrobeItem).where(WardrobeItem.name == bm.name)
        ).scalar_one_or_none()
        matched_img = _match_anchor_image(bm.name, files)
        if matched_img is not None:
            used_files.add(matched_img.resolve())
        allow_visual = bool(getattr(bm, "visual_anchor", True))
        attach_img = (
            matched_img
            if (matched_img is not None and matched_img.is_file() and allow_visual)
            else None
        )
        cat_target = fit_profile.targets.get(bm.category)
        meas_dict = (
            {
                k: {"min": r.min, "max": r.max, "unit": r.unit, "hard_min": r.hard_min}
                for k, r in cat_target.measurements.items()
            }
            if cat_target
            else None
        )
        if row is None:
            img_rel = _rel_anchor_path(attach_img) if attach_img is not None else None
            row = WardrobeItem(
                name=bm.name,
                category=bm.category,
                size_label=bm.size_label,
                fit_feedback=bm.fit_feedback,
                fit_rating=fit_feedback_to_rating(bm.fit_feedback),
                is_benchmark=True,
                use_as_visual_anchor=bool(allow_visual and img_rel is not None),
                image_path=img_rel,
                measurements=meas_dict,
            )
            session.add(row)
        else:
            row.category = bm.category
            row.size_label = bm.size_label
            row.fit_feedback = bm.fit_feedback
            row.fit_rating = fit_feedback_to_rating(bm.fit_feedback)
            row.is_benchmark = True
            if not allow_visual:
                row.use_as_visual_anchor = False
            elif attach_img is not None and not row.image_path:
                row.image_path = _rel_anchor_path(attach_img)
                row.use_as_visual_anchor = True
            if row.image_path is None and row.product_id is None:
                row.use_as_visual_anchor = False
                row.embedding = None
            if meas_dict:
                row.measurements = meas_dict
        items.append(row)

    # Register any user-supplied images in anchor_images/ not tied to an existing item.
    for f in files:
        if f.resolve() in used_files:
            continue
        rel = _rel_anchor_path(f)
        existing = session.execute(
            select(WardrobeItem).where(WardrobeItem.image_path == rel)
        ).scalar_one_or_none()
        if existing is None:
            existing = WardrobeItem(
                name=f.stem.replace("_", " ").title(),
                category="other",
                is_benchmark=False,
                use_as_visual_anchor=True,
                image_path=rel,
            )
            session.add(existing)
        items.append(existing)

    session.flush()
    return items


def is_effective_visual_anchor(
    item: WardrobeItem,
    *,
    anchor_dir: Path = DEFAULT_ANCHOR_DIR,
) -> bool:
    """Visual taste eligibility derived uniformly from having a photo/vector and ``rating > 1``."""
    rating = int(item.rating if item.rating is not None else 4)
    if rating <= 1:
        return False
    has_disk_img = bool(
        item.image_path and _resolve_anchor_path(item.image_path, anchor_dir).is_file()
    )
    has_embedded_vec = bool(
        item.embedding is not None and (item.image_path is None or has_disk_img)
    )
    return has_disk_img or has_embedded_vec


def embed_anchor_images(
    session: Session,
    anchor_dir: Path = DEFAULT_ANCHOR_DIR,
    profile: Optional[ProfileConfig] = None,
    *,
    force: bool = False,
    cache_path: Path = DEFAULT_CACHE_PATH,
    engine: Optional[FashionSigLIPEngine] = None,
) -> dict[str, np.ndarray]:
    """Embed all wardrobe images on disk, caching locally and deriving anchor eligibility from ``rating > 1``."""
    cache = EmbeddingCache(cache_path)
    vis = engine or get_vision_engine()
    sync_benchmark_wardrobe(session, profile=profile, anchor_dir=anchor_dir)
    all_items = session.scalars(select(WardrobeItem).order_by(WardrobeItem.id)).all()

    out: dict[str, np.ndarray] = {}
    to_encode: list[tuple[WardrobeItem, Path, str, Image.Image]] = []

    for item in all_items:
        if not item.image_path:
            item.use_as_visual_anchor = is_effective_visual_anchor(item, anchor_dir=anchor_dir)
            continue
        img_path = _resolve_anchor_path(item.image_path, anchor_dir)
        if not img_path.is_file():
            item.image_path = None
            if item.product_id is None:
                item.embedding = None
            item.use_as_visual_anchor = False
            continue

        item.use_as_visual_anchor = int(item.rating if item.rating is not None else 4) > 1
        fkey = _file_cache_key(img_path)
        if not force:
            cached = cache.get(fkey, model_id=vis.model_id)
            if cached is not None:
                item.embedding = embedding_to_bytes(cached)
                if item.use_as_visual_anchor:
                    out[item.name] = cached
                continue

        try:
            with Image.open(img_path) as raw_img:
                pil_img = raw_img.convert("RGB")
            to_encode.append((item, img_path, fkey, pil_img))
        except (OSError, UnidentifiedImageError) as exc:
            log.warning("Skipping unreadable anchor image %s: %s", img_path, exc)

    if to_encode:
        vecs = vis.encode_pil_images([t[3] for t in to_encode])
        cache_batch: list[tuple[str, np.ndarray]] = []
        for (item, _path, fkey, _img), vec in zip(to_encode, vecs):
            item.embedding = embedding_to_bytes(vec)
            if item.use_as_visual_anchor:
                out[item.name] = vec
            cache_batch.append((fkey, vec))
        cache.set_many(cache_batch, model_id=vis.model_id)

    session.flush()
    return out


# ---------------------------------------------------------------------------
# Product image download & on-demand embedding
# ---------------------------------------------------------------------------
def _resolve_local_image_path(url_or_path: str) -> Path:
    stripped = url_or_path.strip()
    if stripped.startswith("/wishlist-images/"):
        return PROJECT_ROOT / "data" / "wishlist_images" / Path(stripped).name
    parsed = urlparse(stripped)
    if parsed.scheme == "file":
        return Path(unquote(parsed.path))
    return Path(stripped)


def _load_image_from_local(url_or_path: str) -> Optional[Image.Image]:
    path = _resolve_local_image_path(url_or_path)
    if not path.is_file():
        return None
    try:
        with Image.open(path) as im:
            return im.convert("RGB")
    except (OSError, UnidentifiedImageError):
        return None


def _download_pil_image(
    image_url: str,
    client: httpx.Client,
    timeout: float = 10.0,
) -> Optional[Image.Image]:
    if not image_url:
        return None
    parsed = urlparse(image_url)
    if parsed.scheme in ("", "file"):
        return _load_image_from_local(image_url)
    if parsed.scheme not in ("http", "https"):
        return None
    try:
        resp = client.get(image_url, timeout=timeout)
        if resp.status_code >= 400 or not resp.content:
            return None
        with Image.open(BytesIO(resp.content)) as im:
            return im.convert("RGB")
    except (httpx.HTTPError, OSError, UnidentifiedImageError, ValueError) as exc:
        log.debug("Failed to load image %s: %s", image_url, exc)
        return None


def embed_image_url(
    image_url: Optional[str],
    *,
    client: Optional[httpx.Client] = None,
    force: bool = False,
    cache_path: Path = DEFAULT_CACHE_PATH,
    timeout: float = 10.0,
    engine: Optional[FashionSigLIPEngine] = None,
) -> Optional[np.ndarray]:
    """Download/load an image URL or local path and embed it with graceful fallback."""
    if not image_url or not isinstance(image_url, str):
        return None
    url = image_url.strip()
    if not url:
        return None

    vis = engine or get_vision_engine()
    cache = EmbeddingCache(cache_path)

    parsed = urlparse(url)
    if parsed.scheme in ("", "file"):
        local_path = _resolve_local_image_path(url)
        if not local_path.is_file():
            return None
        ckey = _file_cache_key(local_path)
    else:
        ckey = _url_cache_key(url)

    if not force:
        cached = cache.get(ckey, model_id=vis.model_id)
        if cached is not None:
            return cached

    own_client = client is None and parsed.scheme in ("http", "https")
    http_client = client or (
        httpx.Client(
            headers={"User-Agent": USER_AGENT},
            timeout=timeout,
            follow_redirects=True,
        )
        if own_client
        else None
    )
    try:
        if parsed.scheme in ("", "file"):
            pil_img = _load_image_from_local(url)
        else:
            assert http_client is not None
            pil_img = _download_pil_image(url, http_client, timeout=timeout)
    finally:
        if own_client and http_client is not None:
            http_client.close()

    if pil_img is None:
        return None

    vec = vis.encode_pil_image(pil_img)
    cache.set(ckey, vec, model_id=vis.model_id)
    return vec


def embed_product(
    product: Product,
    session: Optional[Session] = None,
    *,
    force: bool = False,
    cache_path: Path = DEFAULT_CACHE_PATH,
    engine: Optional[FashionSigLIPEngine] = None,
) -> Optional[np.ndarray]:
    """Return a product's embedding, computing and persisting it on demand if missing."""
    if not force and product.embedding:
        vec = bytes_to_embedding(product.embedding)
        if vec is not None:
            return vec

    vec = embed_image_url(
        product.image_url,
        force=force,
        cache_path=cache_path,
        engine=engine,
    )
    if vec is not None:
        product.embedding = embedding_to_bytes(vec)
        if session is not None:
            session.flush()
    return vec


def embed_products_batch(
    products: Sequence[Product],
    session: Optional[Session] = None,
    *,
    force: bool = False,
    cache_path: Path = DEFAULT_CACHE_PATH,
    max_workers: int = 8,
    batch_size: int = 16,
    timeout: float = 10.0,
    engine: Optional[FashionSigLIPEngine] = None,
) -> dict[int, Optional[np.ndarray]]:
    """Embed a batch of products concurrently, using SQLite caches to skip known images."""
    vis = engine or get_vision_engine()
    cache = EmbeddingCache(cache_path)
    out: dict[int, Optional[np.ndarray]] = {}
    need_cache_lookup: list[tuple[Product, str]] = []

    for p in products:
        if not force and p.embedding:
            vec = bytes_to_embedding(p.embedding)
            if vec is not None:
                out[p.id] = vec
                continue
        if not p.image_url or not p.image_url.strip():
            out[p.id] = None
            continue
        url = p.image_url.strip()
        parsed = urlparse(url)
        if parsed.scheme in ("", "file"):
            lp = _resolve_local_image_path(url)
            if not lp.is_file():
                out[p.id] = None
                continue
            ckey = _file_cache_key(lp)
        else:
            ckey = _url_cache_key(url)
        need_cache_lookup.append((p, ckey))

    if not need_cache_lookup:
        return out

    cached_map = (
        cache.get_many([k for _, k in need_cache_lookup], model_id=vis.model_id)
        if not force
        else {}
    )

    to_fetch: list[tuple[Product, str]] = []
    for p, ckey in need_cache_lookup:
        if ckey in cached_map:
            vec = cached_map[ckey]
            p.embedding = embedding_to_bytes(vec)
            out[p.id] = vec
        else:
            to_fetch.append((p, ckey))

    if to_fetch:
        fetched: list[tuple[Product, str, Image.Image]] = []
        with httpx.Client(
            headers={"User-Agent": USER_AGENT},
            timeout=timeout,
            follow_redirects=True,
        ) as client:
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                fut_map = {
                    pool.submit(_download_pil_image, p.image_url or "", client, timeout): (p, ckey)
                    for p, ckey in to_fetch
                }
                for fut in as_completed(fut_map):
                    p, ckey = fut_map[fut]
                    try:
                        im = fut.result()
                    except Exception:
                        im = None
                    if im is None:
                        out[p.id] = None
                    else:
                        fetched.append((p, ckey, im))

        if fetched:
            vecs = vis.encode_pil_images([im for _, _, im in fetched], batch_size=batch_size)
            cache_items: list[tuple[str, np.ndarray]] = []
            for (p, ckey, _), vec in zip(fetched, vecs):
                p.embedding = embedding_to_bytes(vec)
                out[p.id] = vec
                cache_items.append((ckey, vec))
            cache.set_many(cache_items, model_id=vis.model_id)

    if session is not None:
        session.flush()
    return out


# ---------------------------------------------------------------------------
# Taste centroid & visual cosine similarity
# ---------------------------------------------------------------------------
def compute_weighted_anchor_vectors(
    session: Session,
    *,
    anchor_dir: Path = DEFAULT_ANCHOR_DIR,
    cache_path: Path = DEFAULT_CACHE_PATH,
    profile: Optional[ProfileConfig] = None,
    engine: Optional[FashionSigLIPEngine] = None,
) -> list[tuple[np.ndarray, float]]:
    """Return ``[(normalized_vec, weight), ...]`` for wardrobe items with photo/vec and ``rating > 1``."""
    anchor_vecs = embed_anchor_images(
        session, anchor_dir=anchor_dir, profile=profile, cache_path=cache_path, engine=engine
    )
    wardrobe_rows = session.scalars(
        select(WardrobeItem).order_by(WardrobeItem.id)
    ).all()

    vectors: list[tuple[np.ndarray, float]] = []
    for wi in wardrobe_rows:
        if not is_effective_visual_anchor(wi, anchor_dir=anchor_dir):
            continue
        weight = rating_to_weight(wi.rating)
        if weight <= 0.0:
            continue
        vec = bytes_to_embedding(wi.embedding) if wi.embedding else None
        if vec is None:
            vec = anchor_vecs.get(wi.name)
        if vec is not None:
            vectors.append((l2_normalize(vec), weight))
    return vectors


def compute_weighted_wishlist_vectors(
    session: Session,
    *,
    weight: float = WISHLIST_TASTE_WEIGHT,
) -> list[tuple[np.ndarray, float]]:
    """Return ``[(normalized_vec, weight), ...]`` for distinct saved Wishlist products."""
    if weight <= 0.0:
        return []
    saved_products = session.scalars(
        select(Product)
        .where(
            Product.embedding.is_not(None),
            Product.id.in_(
                select(UserFeedback.product_id).where(
                    UserFeedback.action == FeedbackAction.SAVE
                )
            ),
        )
        .order_by(Product.id)
    ).all()
    vectors: list[tuple[np.ndarray, float]] = []
    seen_ids: set[int] = set()
    for prod in saved_products:
        if prod.id in seen_ids:
            continue
        seen_ids.add(prod.id)
        vec = bytes_to_embedding(prod.embedding)
        if vec is not None:
            vectors.append((l2_normalize(vec), float(weight)))
    return vectors


def get_positive_taste_centroid(
    session: Session,
    *,
    recompute: bool = False,
    anchor_dir: Path = DEFAULT_ANCHOR_DIR,
    cache_path: Path = DEFAULT_CACHE_PATH,
    profile: Optional[ProfileConfig] = None,
    engine: Optional[FashionSigLIPEngine] = None,
) -> np.ndarray:
    """Return the user's L2-normalized positive taste centroid from Wardrobe + Wishlist."""
    lw = session.execute(select(LearnedWeights).where(LearnedWeights.name == "default")).scalar_one_or_none()
    if lw is None:
        lw = LearnedWeights(name="default")
        session.add(lw)
        session.flush()

    if not recompute and lw.taste_embedding:
        vec = bytes_to_embedding(lw.taste_embedding)
        if vec is not None:
            return vec

    vectors: list[tuple[np.ndarray, float]] = compute_weighted_anchor_vectors(
        session,
        anchor_dir=anchor_dir,
        cache_path=cache_path,
        profile=profile,
        engine=engine,
    )
    vectors.extend(compute_weighted_wishlist_vectors(session, weight=WISHLIST_TASTE_WEIGHT))

    # Include any OWNED feedback products not already represented in wardrobe_items
    wardrobe_product_ids = {
        pid
        for pid in session.scalars(
            select(WardrobeItem.product_id).where(WardrobeItem.product_id.is_not(None))
        ).all()
        if pid is not None
    }
    owned_products = session.scalars(
        select(Product)
        .where(
            Product.embedding.is_not(None),
            Product.id.in_(
                select(UserFeedback.product_id).where(
                    UserFeedback.action == FeedbackAction.OWNED
                )
            ),
        )
        .order_by(Product.id)
    ).all()
    seen_owned: set[int] = set()
    for prod in owned_products:
        if prod.id in wardrobe_product_ids or prod.id in seen_owned:
            continue
        seen_owned.add(prod.id)
        vec = bytes_to_embedding(prod.embedding)
        if vec is not None:
            vectors.append((l2_normalize(vec), 1.5))

    centroid: Optional[np.ndarray] = None
    if vectors:
        acc = np.zeros_like(vectors[0][0], dtype=np.float32)
        for v, w in vectors:
            acc += float(w) * l2_normalize(v)
        if float(np.linalg.norm(acc)) > 1e-12:
            centroid = l2_normalize(acc)

    if centroid is None:
        vis = engine or get_vision_engine()
        prof = profile or load_profile()
        prompt = (
            " ".join(prof.style_preferences.archetypes)
            + " "
            + " ".join(prof.style_preferences.preferred_details)
        ).strip() or "structured smart-casual menswear"
        centroid = vis.encode_texts([prompt])[0]

    lw.taste_embedding = embedding_to_bytes(centroid)
    session.flush()
    return centroid


def compute_visual_similarity(
    product_or_vec: Product | np.ndarray | bytes | None,
    taste_centroid: Optional[np.ndarray],
) -> Optional[float]:
    """Compute cosine similarity between a product/vector and the taste centroid."""
    if taste_centroid is None or product_or_vec is None:
        return None
    if isinstance(product_or_vec, Product):
        vec = bytes_to_embedding(product_or_vec.embedding)
    elif isinstance(product_or_vec, (bytes, bytearray, memoryview)):
        vec = bytes_to_embedding(bytes(product_or_vec))
    else:
        vec = np.asarray(product_or_vec, dtype=np.float32)
    if vec is None or vec.size == 0:
        return None
    return cosine_similarity(vec, taste_centroid)


# ---------------------------------------------------------------------------
# Visual dupe finder
# ---------------------------------------------------------------------------
@dataclass
class VisualDupe:
    product_id: int
    title: str
    brand: Optional[str]
    source_name: str
    url: str
    image_url: Optional[str]
    category: Optional[str]
    sticker_price: float
    effective_price: float
    similarity: float
    similarity_pct: float
    savings_vs_target: float
    product: Optional[Product] = None

    def __getitem__(self, key: str) -> Any:
        return getattr(self, key)

    def get(self, key: str, default: Any = None) -> Any:
        return getattr(self, key, default)


def _compute_candidate_effective_price(
    product: Product,
    discounts_cfg: DiscountsConfig,
) -> float:
    from app.scoring_engine import calculate_effective_price

    sticker = float(product.current_price or 0.0)
    if sticker <= 0.0:
        return 0.0
    pb = calculate_effective_price(
        sticker_price=sticker,
        rrp=product.rrp,
        brand=product.brand,
        source_name=product.source_name,
        discounts_cfg=discounts_cfg,
    )
    return pb.effective_price


def find_visual_dupes(
    target_product_id: int,
    max_price: Optional[float] = None,
    top_k: int = 5,
    *,
    session: Optional[Session] = None,
    engine: Optional[Engine] = None,
    sources_cfg: Optional[SourcesConfig] = None,
    discounts_cfg: Optional[DiscountsConfig] = None,
    cache_path: Path = DEFAULT_CACHE_PATH,
    vision_engine: Optional[FashionSigLIPEngine] = None,
) -> list[VisualDupe]:
    """Find up to ``top_k`` visually similar cheaper alternatives across whitelisted stores."""
    if top_k <= 0:
        return []

    own_session = session is None
    if own_session:
        db_engine = engine or init_db()
        s = Session(db_engine)
    else:
        s = session

    try:
        target = s.get(Product, target_product_id)
        if target is None:
            raise ValueError(f"Product id={target_product_id} not found")

        src_cfg = sources_cfg or load_sources()
        disc_cfg = discounts_cfg or load_discounts()

        target_vec = embed_product(
            target, session=s, cache_path=cache_path, engine=vision_engine
        )
        if target_vec is None:
            return []

        target_eff = _compute_candidate_effective_price(target, disc_cfg)
        target_sticker = float(target.current_price or 0.0)
        budget = float(max_price) if max_price is not None else (target_eff or target_sticker)
        if budget <= 0:
            return []

        whitelisted_names = {src.name.lower() for src in src_cfg.whitelisted_sources}
        candidates = s.scalars(
            select(Product).where(
                Product.id != target_product_id,
                Product.in_stock.is_(True),
                Product.current_price.is_not(None),
            )
        ).all()

        filtered: list[tuple[Product, float, float]] = []
        for cand in candidates:
            if is_blocked_domain(cand.url, src_cfg.blocked_domains):
                continue
            if whitelisted_names and cand.source_name.lower() not in whitelisted_names:
                continue
            sticker = float(cand.current_price or 0.0)
            if sticker <= 0:
                continue
            eff = _compute_candidate_effective_price(cand, disc_cfg)
            if eff <= budget + 1e-9 or sticker <= budget + 1e-9:
                filtered.append((cand, sticker, eff))

        if not filtered:
            return []

        emb_map = embed_products_batch(
            [c[0] for c in filtered],
            session=s,
            cache_path=cache_path,
            engine=vision_engine,
        )

        dupes: list[VisualDupe] = []
        ref_price = target_eff if target_eff > 0 else target_sticker
        for cand, sticker, eff in filtered:
            cvec = emb_map.get(cand.id)
            if cvec is None:
                continue
            sim = cosine_similarity(target_vec, cvec)
            dupes.append(
                VisualDupe(
                    product_id=cand.id,
                    title=cand.title,
                    brand=cand.brand,
                    source_name=cand.source_name,
                    url=cand.url,
                    image_url=cand.image_url,
                    category=cand.category,
                    sticker_price=round(sticker, 2),
                    effective_price=round(eff, 2),
                    similarity=round(sim, 4),
                    similarity_pct=round(max(0.0, sim) * 100.0, 1),
                    savings_vs_target=round(max(0.0, ref_price - eff), 2),
                    product=cand,
                )
            )

        dupes.sort(key=lambda d: (-d.similarity, d.effective_price, d.product_id))
        if own_session:
            s.commit()
        return dupes[:top_k]
    finally:
        if own_session:
            s.close()
