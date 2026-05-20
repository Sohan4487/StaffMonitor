# ============================================================
# db.py — Database Connection & Setup
# Handles creating tables and providing DB sessions
# ============================================================

import os
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, Session
from contextlib import contextmanager
from dotenv import load_dotenv
from models import Base, AdminUser, Camera
from passlib.context import CryptContext

load_dotenv()

# ── Engine Setup ─────────────────────────────────────────────
DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./staff_monitor.db")

# SQLite needs check_same_thread=False for multi-threaded use
connect_args = {"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {}

engine = create_engine(
    DATABASE_URL,
    connect_args=connect_args,
    echo=False,   # Set True to see all SQL queries in terminal (debug mode)
)

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")


# ── Session Helper ───────────────────────────────────────────

@contextmanager
def get_db() -> Session:
    """
    Use this anywhere you need a database session:

        with get_db() as db:
            persons = db.query(Person).all()
    """
    db = SessionLocal()
    try:
        yield db
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def get_db_fastapi():
    """Dependency injection version for FastAPI routes."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


# ── Initialisation ───────────────────────────────────────────

def init_db():
    """
    Create all tables if they don't exist.
    Also seeds the default admin user and first camera.
    Run once on startup.
    """
    print("📦 Initialising database...")
    Base.metadata.create_all(bind=engine)

    with get_db() as db:
        # Create default admin if none exists
        if not db.query(AdminUser).first():
            admin = AdminUser(
                username="admin",
                email="admin@monitor.local",
                hashed_password=pwd_context.hash("admin123"),
                is_superadmin=True,
            )
            db.add(admin)
            print("✅ Default admin created — username: admin | password: admin123")
            print("   ⚠️  Please change the password after first login!")

        # Register default camera if none exists
        if not db.query(Camera).first():
            cam = Camera(
                camera_id="CAM-01",
                name="Main Camera",
                location="Office / Classroom",
                source=os.getenv("CAMERA_SOURCE", "0"),
                is_active=True,
            )
            db.add(cam)
            print("✅ Default camera registered as CAM-01")

    print("✅ Database ready!")


if __name__ == "__main__":
    init_db()
