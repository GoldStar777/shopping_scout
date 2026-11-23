"""SQLAlchemy models + local SQLite session setup (``data/wardrobe.db``).

The database never leaves the machine (see AGENT_RULES.md §3).
"""

from __future__ import annotations

import enum
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator, Optional

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Enum,
    Float,
    ForeignKey,
    Index,
    Integer,
    LargeBinary,
    String,
    Text,
    create_engine,
    event,
    inspect,
    text,
)
from sqlalchemy.engine import Engine
from sqlalchemy.orm import (
    DeclarativeBase,
    Mapped,
    Session,
    mapped_column,
    relationship,
    sessionmaker,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "wardrobe.db"


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class FeedbackAction(str, enum.Enum):
    SAVE = "save"
    OWNED = "owned"
    PASS = "pass"
    FIND_DUPE = "find_dupe"


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
class WardrobeItem(Base):
    """A garment the user owns (benchmarks from profile.yaml or marked 'Owned')."""

    __tablename__ = "wardrobe_items"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    brand: Mapped[Optional[str]] = mapped_column(String(120))
    category: Mapped[str] = mapped_column(String(50), nullable=False, index=True)
    size_label: Mapped[Optional[str]] = mapped_column(String(50))
    fit_feedback: Mapped[Optional[str]] = mapped_column(String(50))
    fit_rating: Mapped[Optional[int]] = mapped_column(Integer)
    colour: Mapped[Optional[str]] = mapped_column(String(50))
    is_benchmark: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    use_as_visual_anchor: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    image_path: Mapped[Optional[str]] = mapped_column(String(500))  # under data/anchor_images/
    embedding: Mapped[Optional[bytes]] = mapped_column(LargeBinary)  # float32 vector bytes
    measurements: Mapped[Optional[dict]] = mapped_column(JSON)  # deduced/measured inches
    size_guide: Mapped[Optional[dict]] = mapped_column(JSON)
    notes: Mapped[Optional[str]] = mapped_column(Text)
    rating: Mapped[int] = mapped_column(Integer, default=4, nullable=False)
    user_notes: Mapped[Optional[str]] = mapped_column(Text)
    fabric_summary: Mapped[Optional[str]] = mapped_column(Text)
    fit_notes: Mapped[Optional[str]] = mapped_column(Text)
    product_id: Mapped[Optional[int]] = mapped_column(
        ForeignKey("products.id", ondelete="SET NULL")
    )
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    product: Mapped[Optional["Product"]] = relationship(back_populates="wardrobe_items")

    def __repr__(self) -> str:
        return f"<WardrobeItem {self.id} {self.name!r} {self.size_label}>"


class Product(Base):
    """A scraped retail listing."""

    __tablename__ = "products"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    url: Mapped[str] = mapped_column(String(1000), unique=True, nullable=False)
    source_name: Mapped[str] = mapped_column(String(120), nullable=False, index=True)
    brand: Mapped[Optional[str]] = mapped_column(String(120), index=True)
    title: Mapped[str] = mapped_column(String(500), nullable=False)
    category: Mapped[Optional[str]] = mapped_column(String(50), index=True)
    gender: Mapped[Optional[str]] = mapped_column(String(20))  # mens / womens / unisex
    description: Mapped[Optional[str]] = mapped_column(Text)
    fabric: Mapped[Optional[str]] = mapped_column(String(500))
    image_url: Mapped[Optional[str]] = mapped_column(String(1000))
    sizes_available: Mapped[Optional[list]] = mapped_column(JSON)
    current_price: Mapped[Optional[float]] = mapped_column(Float)
    rrp: Mapped[Optional[float]] = mapped_column(Float)
    currency: Mapped[str] = mapped_column(String(3), default="GBP", nullable=False)
    in_stock: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    tags: Mapped[Optional[list]] = mapped_column(JSON)  # soft context badges, never hard bans
    embedding: Mapped[Optional[bytes]] = mapped_column(LargeBinary)
    goodness_score: Mapped[Optional[float]] = mapped_column(Float)
    deal_score: Mapped[Optional[float]] = mapped_column(Float)
    first_seen: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    last_seen: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow
    )

    price_history: Mapped[list["PriceHistory"]] = relationship(
        back_populates="product", cascade="all, delete-orphan", order_by="PriceHistory.scraped_at"
    )
    feedback: Mapped[list["UserFeedback"]] = relationship(
        back_populates="product", cascade="all, delete-orphan"
    )
    wardrobe_items: Mapped[list[WardrobeItem]] = relationship(back_populates="product")

    def __repr__(self) -> str:
        return f"<Product {self.id} {self.title!r} £{self.current_price}>"


class PriceHistory(Base):
    """One row per observed price — powers true 90-day lows."""

    __tablename__ = "price_history"
    __table_args__ = (Index("ix_price_history_product_time", "product_id", "scraped_at"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    product_id: Mapped[int] = mapped_column(
        ForeignKey("products.id", ondelete="CASCADE"), nullable=False
    )
    price: Mapped[float] = mapped_column(Float, nullable=False)
    rrp: Mapped[Optional[float]] = mapped_column(Float)
    in_stock: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    scraped_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    product: Mapped[Product] = relationship(back_populates="price_history")


class UserFeedback(Base):
    """Save / Owned / Pass(+reason) / Find-dupe clicks for the VfM learner."""

    __tablename__ = "user_feedback"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    product_id: Mapped[int] = mapped_column(
        ForeignKey("products.id", ondelete="CASCADE"), nullable=False, index=True
    )
    action: Mapped[FeedbackAction] = mapped_column(
        Enum(FeedbackAction, values_callable=lambda e: [m.value for m in e]), nullable=False
    )
    reason: Mapped[Optional[str]] = mapped_column(String(255))
    goodness_at_time: Mapped[Optional[float]] = mapped_column(Float)
    deal_at_time: Mapped[Optional[float]] = mapped_column(Float)
    price_at_time: Mapped[Optional[float]] = mapped_column(Float)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    product: Mapped[Product] = relationship(back_populates="feedback")


class LearnedWeights(Base):
    """Personal (G, D) trade-off weights + Rocchio taste vector."""

    __tablename__ = "learned_weights"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(50), unique=True, nullable=False, default="default")
    w_goodness: Mapped[float] = mapped_column(Float, default=0.5, nullable=False)
    w_deal: Mapped[float] = mapped_column(Float, default=0.5, nullable=False)
    bias: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    taste_embedding: Mapped[Optional[bytes]] = mapped_column(LargeBinary)
    n_updates: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, onupdate=utcnow
    )


class LearnedPreferenceRule(Base):
    """Persistent user-learned preference rules extracted from Pass & Teach feedback."""

    __tablename__ = "learned_preference_rules"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    rule_type: Mapped[str] = mapped_column(String(40), nullable=False, index=True)
    target_value: Mapped[str] = mapped_column(String(200), nullable=False, index=True)
    source_text: Mapped[Optional[str]] = mapped_column(Text)
    weight: Mapped[float] = mapped_column(Float, nullable=False, default=-12.0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    def __repr__(self) -> str:
        return (
            f"<LearnedPreferenceRule {self.id} {self.rule_type}={self.target_value!r} "
            f"weight={self.weight:+.1f}>"
        )


# ---------------------------------------------------------------------------
# Engine / session helpers
# ---------------------------------------------------------------------------
@event.listens_for(Engine, "connect")
def _sqlite_pragmas(dbapi_conn, _record) -> None:
    # Enforce FK constraints + WAL for safe concurrent reads from the web app.
    if dbapi_conn.__class__.__module__.startswith("sqlite3"):
        cur = dbapi_conn.cursor()
        cur.execute("PRAGMA foreign_keys=ON")
        cur.execute("PRAGMA journal_mode=WAL")
        cur.close()


def get_engine(db_path: Path | str | None = None, echo: bool = False) -> Engine:
    path = Path(db_path) if db_path else DEFAULT_DB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    return create_engine(f"sqlite:///{path}", echo=echo, future=True)


def _ensure_wardrobe_columns(engine: Engine) -> None:
    cols = {c["name"] for c in inspect(engine).get_columns("wardrobe_items")}
    statements: list[str] = []
    if "use_as_visual_anchor" not in cols:
        statements.append(
            "ALTER TABLE wardrobe_items "
            "ADD COLUMN use_as_visual_anchor BOOLEAN NOT NULL DEFAULT 1"
        )
    if "rating" not in cols:
        statements.append(
            "ALTER TABLE wardrobe_items "
            "ADD COLUMN rating INTEGER NOT NULL DEFAULT 4"
        )
    if "user_notes" not in cols:
        statements.append(
            "ALTER TABLE wardrobe_items "
            "ADD COLUMN user_notes TEXT"
        )
    if "fabric_summary" not in cols:
        statements.append(
            "ALTER TABLE wardrobe_items "
            "ADD COLUMN fabric_summary TEXT"
        )
    if "fit_notes" not in cols:
        statements.append(
            "ALTER TABLE wardrobe_items "
            "ADD COLUMN fit_notes TEXT"
        )
    if "fit_rating" not in cols:
        statements.append(
            "ALTER TABLE wardrobe_items "
            "ADD COLUMN fit_rating INTEGER"
        )
    if "size_guide" not in cols:
        statements.append(
            "ALTER TABLE wardrobe_items "
            "ADD COLUMN size_guide JSON"
        )
    if statements:
        with engine.begin() as conn:
            for stmt in statements:
                conn.execute(text(stmt))


def init_db(db_path: Path | str | None = None) -> Engine:
    """Create all tables (idempotent) and seed a default LearnedWeights row."""
    engine = get_engine(db_path)
    Base.metadata.create_all(engine)
    _ensure_wardrobe_columns(engine)
    with Session(engine) as s:
        if s.query(LearnedWeights).filter_by(name="default").first() is None:
            s.add(LearnedWeights(name="default"))
            s.commit()
    return engine


def get_sessionmaker(engine: Engine) -> sessionmaker[Session]:
    return sessionmaker(bind=engine, expire_on_commit=False)


def session_scope(engine: Engine) -> Iterator[Session]:
    """Generator usable as a FastAPI dependency or via ``contextlib.contextmanager``."""
    s = get_sessionmaker(engine)()
    try:
        yield s
        s.commit()
    except Exception:
        s.rollback()
        raise
    finally:
        s.close()
