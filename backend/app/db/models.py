import uuid
import datetime as dt
from sqlalchemy import (
    String, Text, DateTime, ForeignKey, UniqueConstraint, Float, Integer, JSON, func
)
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship
from pgvector.sqlalchemy import Vector

EMBED_DIM = 1536


class Base(DeclarativeBase):
    pass


def uuid_pk():
    return mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)


class User(Base):
    __tablename__ = "users"
    id: Mapped[uuid.UUID] = uuid_pk()
    google_sub: Mapped[str] = mapped_column(String, unique=True, index=True)
    email: Mapped[str] = mapped_column(String, unique=True, index=True)
    name: Mapped[str] = mapped_column(String, nullable=True)
    created_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    persona: Mapped["InvestorPersona"] = relationship(back_populates="user", uselist=False)
    follows: Mapped[list["UserFollow"]] = relationship(back_populates="user")


class InvestorPersona(Base):
    """
    Learned investor persona. Updated both explicitly (chat: 'I'm conservative...')
    and implicitly is NOT done here -- persona only updates from user-stated facts;
    stock-level sentiment lives on Stock, not persona, to keep concerns separated.
    """
    __tablename__ = "investor_personas"
    id: Mapped[uuid.UUID] = uuid_pk()
    user_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), unique=True)
    persona_summary: Mapped[str] = mapped_column(Text, default="")
    # structured rules extracted from chat, e.g. {"avoid_high_debt": true, "style": "dividend"}
    rules: Mapped[dict] = mapped_column(JSON, default=dict)
    embedding: Mapped[list[float] | None] = mapped_column(Vector(EMBED_DIM), nullable=True)
    updated_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now())

    user: Mapped["User"] = relationship(back_populates="persona")


class Stock(Base):
    __tablename__ = "stocks"
    id: Mapped[uuid.UUID] = uuid_pk()
    ticker: Mapped[str] = mapped_column(String, unique=True, index=True)  # e.g. RELIANCE
    name: Mapped[str] = mapped_column(String)
    nse_id: Mapped[str] = mapped_column(String, nullable=True)
    bse_id: Mapped[str] = mapped_column(String, nullable=True)
    screener_slug: Mapped[str] = mapped_column(String, nullable=True)

    # rolling, incrementally-updated sentiment -- NOT recomputed from scratch each query.
    rolling_sentiment_score: Mapped[float] = mapped_column(Float, default=0.0)
    rolling_sentiment_n: Mapped[int] = mapped_column(Integer, default=0)  # count feeding the running mean
    rolling_debt_flag: Mapped[bool] = mapped_column(default=False)
    last_ingested_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), nullable=True)


class UserFollow(Base):
    __tablename__ = "user_follows"
    id: Mapped[uuid.UUID] = uuid_pk()
    user_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"))
    stock_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("stocks.id", ondelete="CASCADE"))
    created_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    user: Mapped["User"] = relationship(back_populates="follows")
    __table_args__ = (UniqueConstraint("user_id", "stock_id", name="uq_user_stock_follow"),)


class Fundamental(Base):
    """One row per (stock, as_of_date, source) -- re-ingesting the same snapshot is a no-op."""
    __tablename__ = "fundamentals"
    id: Mapped[uuid.UUID] = uuid_pk()
    stock_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("stocks.id", ondelete="CASCADE"))
    as_of_date: Mapped[dt.date] = mapped_column()
    source: Mapped[str] = mapped_column(String, default="screener.in")
    data: Mapped[dict] = mapped_column(JSON)  # pe, pb, debt_to_equity, roe, market_cap_inr, etc.
    created_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    __table_args__ = (UniqueConstraint("stock_id", "as_of_date", "source", name="uq_fundamental_snapshot"),)


class NewsArticle(Base):
    """
    content_hash = sha256(url or title+published_at). Unique constraint makes
    re-ingestion idempotent at the DB level regardless of ingestion-job races.
    """
    __tablename__ = "news_articles"
    id: Mapped[uuid.UUID] = uuid_pk()
    url: Mapped[str] = mapped_column(String, unique=True, index=True)
    content_hash: Mapped[str] = mapped_column(String, unique=True, index=True)
    source: Mapped[str] = mapped_column(String)
    title: Mapped[str] = mapped_column(Text)
    raw_text: Mapped[str] = mapped_column(Text)
    published_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), nullable=True)
    ingested_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class ArticleChunk(Base):
    __tablename__ = "article_chunks"
    id: Mapped[uuid.UUID] = uuid_pk()
    article_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("news_articles.id", ondelete="CASCADE"))
    chunk_index: Mapped[int] = mapped_column(Integer)
    text: Mapped[str] = mapped_column(Text)
    embedding: Mapped[list[float]] = mapped_column(Vector(EMBED_DIM))

    __table_args__ = (UniqueConstraint("article_id", "chunk_index", name="uq_article_chunk"),)


class ArticleStockTag(Base):
    """LLM-extracted per-stock tag for an article: sentiment/impact/event/debt signal."""
    __tablename__ = "article_stock_tags"
    id: Mapped[uuid.UUID] = uuid_pk()
    article_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("news_articles.id", ondelete="CASCADE"))
    stock_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("stocks.id", ondelete="CASCADE"))
    sentiment: Mapped[str] = mapped_column(String)  # positive | negative | neutral
    impact: Mapped[str] = mapped_column(String, nullable=True)  # low | medium | high
    event_tags: Mapped[list] = mapped_column(JSON, default=list)  # ["rising_debt", "earnings_beat", ...]
    rising_debt_flag: Mapped[bool] = mapped_column(default=False)

    __table_args__ = (UniqueConstraint("article_id", "stock_id", name="uq_article_stock_tag"),)


class ChatMessage(Base):
    __tablename__ = "chat_messages"
    id: Mapped[uuid.UUID] = uuid_pk()
    user_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"))
    role: Mapped[str] = mapped_column(String)  # user | assistant
    content: Mapped[str] = mapped_column(Text)
    citations: Mapped[list] = mapped_column(JSON, default=list)
    created_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
