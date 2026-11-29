"""Database access layer (SQLAlchemy Core). MySQL in production, SQLite locally."""

from sqlalchemy import (Column, DateTime, Enum, Float, ForeignKey, Index, Integer, MetaData,
                        String, Table, UniqueConstraint, create_engine, delete, func, insert,
                        select)
from sqlalchemy.exc import IntegrityError

metadata = MetaData()

users = Table(
    "users", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("username", String(64), nullable=False, unique=True),
    Column("email", String(255), unique=True),
    Column("password_hash", String(255), nullable=False),
    Column("created_at", DateTime, server_default=func.now()),
)

favourites = Table(
    "favourites", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("user_id", Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False),
    Column("ticker", String(16), nullable=False),
    Column("added_at", DateTime, server_default=func.now()),
    UniqueConstraint("user_id", "ticker", name="uniq_user_ticker"),
)

predictions = Table(
    "predictions", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("ticker", String(16), nullable=False),
    Column("predicted_at", DateTime, server_default=func.now()),
    Column("probability", Float, nullable=False),
    Column("direction", Enum("UP", "DOWN", name="direction"), nullable=False),
    Column("recommendation", String(16)),
    Column("model", String(64)),
    Index("idx_ticker_time", "ticker", "predicted_at"),
)


class Database:
    def __init__(self, url: str):
        kwargs = {"pool_pre_ping": True}
        if url.startswith("sqlite"):
            kwargs["connect_args"] = {"check_same_thread": False}
        self.engine = create_engine(url, **kwargs)

    def create_all(self):
        metadata.create_all(self.engine)

    # ---------------------------------------------------------------- users
    def create_user(self, username: str, email: str | None, password_hash: str) -> int | None:
        """Returns the new user id, or None if the username/email is taken."""
        try:
            with self.engine.begin() as conn:
                res = conn.execute(insert(users).values(
                    username=username, email=email or None, password_hash=password_hash))
                return int(res.inserted_primary_key[0])
        except IntegrityError:
            return None

    def get_user_by_username(self, username: str):
        with self.engine.connect() as conn:
            row = conn.execute(select(users).where(users.c.username == username)).mappings().first()
            return dict(row) if row else None

    def get_user(self, user_id: int):
        with self.engine.connect() as conn:
            row = conn.execute(select(users.c.id, users.c.username, users.c.email)
                               .where(users.c.id == user_id)).mappings().first()
            return dict(row) if row else None

    # ----------------------------------------------------------- favourites
    def list_favourites(self, user_id: int) -> list[str]:
        with self.engine.connect() as conn:
            rows = conn.execute(select(favourites.c.ticker).where(favourites.c.user_id == user_id)
                                .order_by(favourites.c.added_at, favourites.c.id))
            return [r[0] for r in rows]

    def add_favourite(self, user_id: int, ticker: str) -> bool:
        try:
            with self.engine.begin() as conn:
                conn.execute(insert(favourites).values(user_id=user_id, ticker=ticker))
            return True
        except IntegrityError:
            return False  # already in the watchlist

    def remove_favourite(self, user_id: int, ticker: str) -> bool:
        with self.engine.begin() as conn:
            res = conn.execute(delete(favourites).where(
                (favourites.c.user_id == user_id) & (favourites.c.ticker == ticker)))
            return res.rowcount > 0

    # ---------------------------------------------------------- predictions
    def log_prediction(self, p: dict):
        with self.engine.begin() as conn:
            conn.execute(insert(predictions).values(
                ticker=p["ticker"], probability=p["probability_up"], direction=p["direction"],
                recommendation=p["recommendation"], model=p["model"]))

    def prediction_history(self, ticker: str, limit: int = 30) -> list[dict]:
        with self.engine.connect() as conn:
            rows = conn.execute(select(predictions).where(predictions.c.ticker == ticker)
                                .order_by(predictions.c.predicted_at.desc(), predictions.c.id.desc())
                                .limit(limit)).mappings().all()
        out = []
        for r in rows:
            d = dict(r)
            d["predicted_at"] = d["predicted_at"].isoformat() if d["predicted_at"] else None
            out.append(d)
        return out
