import warnings
from sqlalchemy.exc import SAWarning
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession, async_sessionmaker
from app.core.settings import get_settings

# Suppress the harmless "Session's state has been changed on a non-active
# transaction" warning emitted during startup when the engine is first
# touched outside an explicit transaction boundary.
warnings.filterwarnings(
    "ignore",
    message="Session's state has been changed on a non-active transaction",
    category=SAWarning,
)

# -------------------------
# Engine
# -------------------------
engine = create_async_engine(
    get_settings().DATABASE_URL,
    echo=get_settings().DEBUG,
    pool_size=20,
    max_overflow=10,
    pool_pre_ping=True,
    pool_recycle=300,
    pool_timeout=30,
)

# -------------------------
# Session Factory
# -------------------------
SessionLocal = async_sessionmaker(
    bind=engine,
    class_=AsyncSession,
    expire_on_commit=False
)

# -------------------------
# Dependency (FastAPI)
# -------------------------
async def get_db():
    async with SessionLocal() as session:
        yield session