# ============================================================
# models.py — Database Table Definitions (v2)
# Every table in the app is defined here using SQLAlchemy ORM
# ============================================================

from sqlalchemy import (
    Column, Integer, String, Float, DateTime, Boolean,
    Text, ForeignKey, Enum, LargeBinary
)
from sqlalchemy.orm import relationship, declarative_base
from datetime import datetime
import enum

Base = declarative_base()


# ── Enums ────────────────────────────────────────────────────

class ActivityStatus(str, enum.Enum):
    WORKING    = "working"       # Focused on desk/screen
    PHONE      = "phone"         # Using phone
    SLEEPING   = "sleeping"      # Head down / sleeping
    EATING     = "eating"        # Eating (hand near mouth)
    DRINKING   = "drinking"      # Drinking (wrist raised near face)
    DISTRACTED = "distracted"    # Talking, laughing, stretching, looking away
    IDLE       = "idle"          # Present but not active
    ABSENT     = "absent"        # Not in frame


class ProfileStatus(str, enum.Enum):
    AUTO      = "auto"           # Created by camera, name not filled yet
    CONFIRMED = "confirmed"      # Admin has confirmed and named this person


# ── Tables ───────────────────────────────────────────────────

class Person(Base):
    """
    One row per unique person detected by the camera.
    Created automatically when a new face is first seen.
    Admin updates name/role/photo later.
    """
    __tablename__ = "persons"

    id              = Column(Integer, primary_key=True, index=True)
    uid             = Column(String(12), unique=True, index=True)   # e.g. "STF-0042"
    name            = Column(String(100), nullable=True)            # Filled by admin later
    role            = Column(String(100), nullable=True)
    department      = Column(String(100), nullable=True)
    profile_picture = Column(String(255), nullable=True)            # Path to best photo
    face_encoding   = Column(Text, nullable=False)                  # 128-float JSON array
    status          = Column(Enum(ProfileStatus), default=ProfileStatus.AUTO)
    is_active       = Column(Boolean, default=True)
    first_seen      = Column(DateTime, default=datetime.utcnow)
    last_seen       = Column(DateTime, default=datetime.utcnow)

    # Relationships
    activity_logs   = relationship("ActivityLog", back_populates="person", cascade="all, delete")
    daily_summaries = relationship("DailySummary", back_populates="person", cascade="all, delete")
    alerts          = relationship("Alert", back_populates="person", cascade="all, delete")

    def __repr__(self):
        return f"<Person uid={self.uid} name={self.name or 'Unknown'}>"


class ActivityLog(Base):
    """
    Raw event log — every time a person's status changes, one row is added.
    """
    __tablename__ = "activity_logs"

    id               = Column(Integer, primary_key=True, index=True)
    person_id        = Column(Integer, ForeignKey("persons.id"), nullable=False)
    camera_id        = Column(String(50), default="CAM-01")
    status           = Column(Enum(ActivityStatus), nullable=False)
    started_at       = Column(DateTime, nullable=False, default=datetime.utcnow)
    ended_at         = Column(DateTime, nullable=True)
    duration_seconds = Column(Float, nullable=True)
    confidence       = Column(Float, default=1.0)
    snapshot_path    = Column(String(255), nullable=True)

    person = relationship("Person", back_populates="activity_logs")

    def close(self, ended_at: datetime):
        self.ended_at = ended_at
        self.duration_seconds = (ended_at - self.started_at).total_seconds()


class DailySummary(Base):
    """Aggregated per-person per-day summary. Written by APScheduler job."""
    __tablename__ = "daily_summaries"

    id                    = Column(Integer, primary_key=True, index=True)
    person_id             = Column(Integer, ForeignKey("persons.id"), nullable=False)
    date                  = Column(String(10), nullable=False)   # "YYYY-MM-DD"
    working_seconds       = Column(Float, default=0)
    phone_seconds         = Column(Float, default=0)
    sleeping_seconds      = Column(Float, default=0)
    eating_seconds        = Column(Float, default=0)
    drinking_seconds      = Column(Float, default=0)
    distracted_seconds    = Column(Float, default=0)
    idle_seconds          = Column(Float, default=0)
    absent_seconds        = Column(Float, default=0)
    first_seen_time       = Column(String(8), nullable=True)
    last_seen_time        = Column(String(8), nullable=True)
    total_present_seconds = Column(Float, default=0)
    distraction_count     = Column(Integer, default=0)

    person = relationship("Person", back_populates="daily_summaries")

    @property
    def working_hours(self): return round(self.working_seconds / 3600, 2)

    @property
    def phone_hours(self): return round(self.phone_seconds / 3600, 2)

    @property
    def sleeping_hours(self): return round(self.sleeping_seconds / 3600, 2)

    @property
    def eating_hours(self): return round(self.eating_seconds / 3600, 2)

    @property
    def drinking_hours(self): return round(self.drinking_seconds / 3600, 2)

    @property
    def distracted_hours(self): return round(self.distracted_seconds / 3600, 2)

    @property
    def productivity_percent(self):
        total = (
            self.working_seconds + self.phone_seconds + self.sleeping_seconds
            + self.idle_seconds + self.eating_seconds + self.drinking_seconds
            + self.distracted_seconds
        )
        return round((self.working_seconds / total * 100) if total > 0 else 0, 1)


class Alert(Base):
    """Alerts triggered when someone is distracted beyond the threshold."""
    __tablename__ = "alerts"

    id           = Column(Integer, primary_key=True, index=True)
    person_id    = Column(Integer, ForeignKey("persons.id"), nullable=False)
    alert_type   = Column(String(50), nullable=False)
    message      = Column(Text, nullable=False)
    triggered_at = Column(DateTime, default=datetime.utcnow)
    is_read      = Column(Boolean, default=False)
    camera_id    = Column(String(50), default="CAM-01")

    person = relationship("Person", back_populates="alerts")


class Camera(Base):
    """Registered cameras in the system."""
    __tablename__ = "cameras"

    id        = Column(Integer, primary_key=True, index=True)
    camera_id = Column(String(50), unique=True, nullable=False)
    name      = Column(String(100), nullable=False)
    location  = Column(String(200), nullable=True)
    source    = Column(String(255), nullable=False)
    is_active = Column(Boolean, default=True)
    added_at  = Column(DateTime, default=datetime.utcnow)


class AdminUser(Base):
    """Admin users who can log into the dashboard."""
    __tablename__ = "admin_users"

    id              = Column(Integer, primary_key=True, index=True)
    username        = Column(String(50), unique=True, nullable=False)
    email           = Column(String(100), unique=True, nullable=False)
    hashed_password = Column(String(255), nullable=False)
    is_superadmin   = Column(Boolean, default=False)
    created_at      = Column(DateTime, default=datetime.utcnow)
    last_login      = Column(DateTime, nullable=True)