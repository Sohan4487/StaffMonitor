# ============================================================
# routes.py — All FastAPI REST API Endpoints (v2)
#
# New in v2:
#   - DELETE /api/persons/{uid}     — delete a person
#   - PUT /api/auth/password        — change admin password
#   - Analytics includes eating/drinking/stretching
#   - Photo upload saves correctly and reloads face cache
#   - /live/persons uses thread-safe get_live_persons()
# ============================================================

import os, io, json, time
from datetime import datetime, date, timedelta
from typing import List, Optional
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, UploadFile, File, Form
from fastapi.responses import StreamingResponse, FileResponse
from fastapi.security import OAuth2PasswordBearer, OAuth2PasswordRequestForm
from sqlalchemy.orm import Session
from sqlalchemy import func, and_
from pydantic import BaseModel
from jose import JWTError, jwt
from passlib.context import CryptContext

from db import get_db_fastapi
from models import Person, ActivityLog, DailySummary, Alert, AdminUser, ActivityStatus, ProfileStatus
from monitor import get_monitor

router     = APIRouter()
pwd_ctx    = CryptContext(schemes=["bcrypt"], deprecated="auto")
oauth2     = OAuth2PasswordBearer(tokenUrl="/api/auth/login")
SECRET_KEY = os.getenv("SECRET_KEY", "change-me-please")
ALGORITHM  = "HS256"


# ══════════════════════════════════════════════════════════════
# AUTH
# ══════════════════════════════════════════════════════════════

class Token(BaseModel):
    access_token: str
    token_type: str

class PasswordChange(BaseModel):
    current_password: str
    new_password: str

def create_token(username: str) -> str:
    from datetime import timezone
    expire = datetime.now(timezone.utc) + timedelta(hours=8)
    return jwt.encode({"sub": username, "exp": expire}, SECRET_KEY, algorithm=ALGORITHM)

def get_current_user(token: str = Depends(oauth2), db: Session = Depends(get_db_fastapi)):
    try:
        payload  = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        username = payload.get("sub")
    except JWTError:
        raise HTTPException(status_code=401, detail="Invalid token")
    user = db.query(AdminUser).filter(AdminUser.username == username).first()
    if not user:
        raise HTTPException(status_code=401, detail="User not found")
    return user

@router.post("/auth/login", response_model=Token)
def login(form: OAuth2PasswordRequestForm = Depends(), db: Session = Depends(get_db_fastapi)):
    user = db.query(AdminUser).filter(AdminUser.username == form.username).first()
    if not user or not pwd_ctx.verify(form.password, user.hashed_password):
        raise HTTPException(status_code=400, detail="Wrong username or password")
    user.last_login = datetime.utcnow()
    db.commit()
    return Token(access_token=create_token(user.username), token_type="bearer")

@router.put("/auth/password")
def change_password(
    data: PasswordChange,
    db: Session = Depends(get_db_fastapi),
    current_user: AdminUser = Depends(get_current_user)
):
    if not pwd_ctx.verify(data.current_password, current_user.hashed_password):
        raise HTTPException(status_code=400, detail="Current password is incorrect")
    if len(data.new_password) < 8:
        raise HTTPException(status_code=400, detail="New password must be at least 8 characters")
    current_user.hashed_password = pwd_ctx.hash(data.new_password)
    db.commit()
    return {"message": "Password updated successfully"}


# ══════════════════════════════════════════════════════════════
# LIVE MONITORING
# ══════════════════════════════════════════════════════════════

@router.get("/stream/{camera_id}")
def video_stream(camera_id: str):
    """MJPEG stream for the dashboard."""
    monitor = get_monitor()

    def generate():
        while True:
            frame = monitor.get_latest_frame()
            if frame:
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" + frame + b"\r\n"
                )
            time.sleep(0.05)

    return StreamingResponse(
        generate(),
        media_type="multipart/x-mixed-replace; boundary=frame"
    )

@router.get("/live/stats")
def live_stats(_: AdminUser = Depends(get_current_user)):
    return get_monitor().stats

@router.get("/live/persons")
def live_persons(db: Session = Depends(get_db_fastapi), _: AdminUser = Depends(get_current_user)):
    monitor      = get_monitor()
    live_states  = monitor.get_live_persons()  # Thread-safe snapshot
    result = []
    for state in live_states:
        uid    = state["uid"]
        person = db.query(Person).filter(Person.uid == uid).first()
        if not person:
            continue
        result.append({
            "uid":          uid,
            "name":         person.name or f"Unknown — {uid}",
            "status":       state["status"],
            "status_since": state["status_since"],
            "profile_pic":  person.profile_picture,
            "needs_review": False,
        })
    return result


# ══════════════════════════════════════════════════════════════
# PERSON MANAGEMENT
# ══════════════════════════════════════════════════════════════

class PersonUpdate(BaseModel):
    name:       Optional[str] = None
    role:       Optional[str] = None
    department: Optional[str] = None

@router.get("/persons")
def list_persons(db: Session = Depends(get_db_fastapi), _: AdminUser = Depends(get_current_user)):
    persons = db.query(Person).order_by(Person.first_seen.desc()).all()
    return [
        {
            "uid":        p.uid,
            "name":       p.name,
            "role":       p.role,
            "department": p.department,
            "status":     p.status.value,
            "profile_pic": p.profile_picture,
            "first_seen": p.first_seen.isoformat(),
            "last_seen":  p.last_seen.isoformat(),
        }
        for p in persons
    ]

@router.get("/persons/{uid}")
def get_person(uid: str, db: Session = Depends(get_db_fastapi), _: AdminUser = Depends(get_current_user)):
    person = db.query(Person).filter(Person.uid == uid).first()
    if not person:
        raise HTTPException(404, "Person not found")
    return {
        "uid":        person.uid,
        "name":       person.name,
        "role":       person.role,
        "department": person.department,
        "status":     person.status.value,
        "profile_pic": person.profile_picture,
        "first_seen": person.first_seen.isoformat(),
        "last_seen":  person.last_seen.isoformat(),
    }

@router.put("/persons/{uid}")
def update_person(
    uid: str,
    data: PersonUpdate,
    db: Session = Depends(get_db_fastapi),
    _: AdminUser = Depends(get_current_user)
):
    person = db.query(Person).filter(Person.uid == uid).first()
    if not person:
        raise HTTPException(404, "Person not found")
    if data.name is not None:
        person.name   = data.name
        person.status = ProfileStatus.CONFIRMED
    if data.role is not None:       person.role       = data.role
    if data.department is not None: person.department = data.department
    db.commit()
    get_monitor().face_engine.reload_cache()
    return {"message": "Updated", "uid": uid}

@router.delete("/persons/{uid}")
def delete_person(
    uid: str,
    _: AdminUser = Depends(get_current_user)
):
    """
    Permanently delete a person and all their activity records.
    Also removes their profile photo from disk.
    """
    monitor = get_monitor()
    try:
        monitor.face_engine.delete_person(uid)
    except Exception as e:
        raise HTTPException(500, f"Delete failed: {e}")
    return {"message": f"Person {uid} deleted successfully"}

@router.post("/persons/{uid}/photo")
async def update_photo(
    uid: str,
    file: UploadFile = File(...),
    db: Session = Depends(get_db_fastapi),
    _: AdminUser = Depends(get_current_user)
):
    """Admin uploads a better profile photo."""
    person = db.query(Person).filter(Person.uid == uid).first()
    if not person:
        raise HTTPException(404, "Person not found")

    # Validate file type
    if not file.content_type.startswith("image/"):
        raise HTTPException(400, "File must be an image")

    photo_dir = Path("data/faces")
    photo_dir.mkdir(parents=True, exist_ok=True)
    filename  = photo_dir / f"{uid}_admin.jpg"

    contents = await file.read()
    with open(str(filename), "wb") as f:
        f.write(contents)

    # Update DB and face engine (prevent auto-overwrite of admin photo)
    get_monitor().face_engine.update_profile_photo(uid, str(filename))
    db.commit()
    return {"message": "Photo updated", "path": str(filename)}

@router.post("/persons/merge")
def merge_persons(
    uid_keep: str,
    uid_delete: str,
    _: AdminUser = Depends(get_current_user)
):
    get_monitor().face_engine.merge_profiles(uid_keep, uid_delete)
    return {"message": f"Merged {uid_delete} into {uid_keep}"}


# ══════════════════════════════════════════════════════════════
# ANALYTICS
# ══════════════════════════════════════════════════════════════

@router.get("/analytics/daily")
def daily_analytics(
    date_str: Optional[str] = None,
    db: Session = Depends(get_db_fastapi),
    _: AdminUser = Depends(get_current_user)
):
    target_date = date_str or date.today().isoformat()
    persons = db.query(Person).filter(Person.is_active == True).all()
    result  = []

    for person in persons:
        logs = db.query(ActivityLog).filter(
            ActivityLog.person_id == person.id,
            func.date(ActivityLog.started_at) == target_date,
            ActivityLog.ended_at != None,
        ).all()

        totals = {s: 0.0 for s in ActivityStatus}
        for log in logs:
            totals[log.status] += log.duration_seconds or 0

        total = sum(totals.values())
        if total == 0:
            continue

        # Count distraction events
        distraction_count = sum(
            1 for log in logs
            if log.status in (
                ActivityStatus.PHONE, ActivityStatus.SLEEPING,
                ActivityStatus.EATING, ActivityStatus.DRINKING,
                ActivityStatus.DISTRACTED
            )
        )

        result.append({
            "uid":               person.uid,
            "name":              person.name or f"Unknown — {person.uid}",
            "date":              target_date,
            "working_hours":     round(totals[ActivityStatus.WORKING]    / 3600, 2),
            "phone_hours":       round(totals[ActivityStatus.PHONE]      / 3600, 2),
            "sleeping_hours":    round(totals[ActivityStatus.SLEEPING]   / 3600, 2),
            "eating_hours":      round(totals[ActivityStatus.EATING]     / 3600, 2),
            "drinking_hours":    round(totals[ActivityStatus.DRINKING]   / 3600, 2),
            "distracted_hours": round(totals[ActivityStatus.DISTRACTED] / 3600, 2),
            "idle_hours":        round(totals[ActivityStatus.IDLE]       / 3600, 2),
            "productivity_pct":  round(totals[ActivityStatus.WORKING] / total * 100, 1),
            "distraction_count": distraction_count,
            "total_hours":       round(total / 3600, 2),
        })

    return result

@router.get("/analytics/person/{uid}/range")
def person_date_range(
    uid: str,
    start: str,
    end: str,
    db: Session = Depends(get_db_fastapi),
    _: AdminUser = Depends(get_current_user)
):
    person = db.query(Person).filter(Person.uid == uid).first()
    if not person:
        raise HTTPException(404, "Person not found")

    results = []
    start_d = datetime.strptime(start, "%Y-%m-%d").date()
    end_d   = datetime.strptime(end,   "%Y-%m-%d").date()
    current = start_d

    while current <= end_d:
        date_str = current.isoformat()
        logs = db.query(ActivityLog).filter(
            ActivityLog.person_id == person.id,
            func.date(ActivityLog.started_at) == date_str,
            ActivityLog.ended_at != None,
        ).all()
        totals = {s: 0.0 for s in ActivityStatus}
        for log in logs:
            totals[log.status] += log.duration_seconds or 0
        total = sum(totals.values())
        results.append({
            "date":             date_str,
            "working_hours":    round(totals[ActivityStatus.WORKING]  / 3600, 2),
            "distracted_hours": round(
                (totals[ActivityStatus.PHONE] + totals[ActivityStatus.SLEEPING]
                 + totals[ActivityStatus.EATING] + totals[ActivityStatus.DRINKING])
                / 3600, 2
            ),
            "idle_hours":       round(totals[ActivityStatus.IDLE]     / 3600, 2),
            "productivity_pct": round(
                totals[ActivityStatus.WORKING] / total * 100, 1
            ) if total > 0 else 0,
        })
        current += timedelta(days=1)

    return results

@router.get("/analytics/person/{uid}/activity_log")
def person_activity_log(
    uid: str,
    date_str: Optional[str] = None,
    db: Session = Depends(get_db_fastapi),
    _: AdminUser = Depends(get_current_user)
):
    """Return raw activity log entries for one person on a given date."""
    person = db.query(Person).filter(Person.uid == uid).first()
    if not person:
        raise HTTPException(404, "Person not found")

    target_date = date_str or date.today().isoformat()
    logs = db.query(ActivityLog).filter(
        ActivityLog.person_id == person.id,
        func.date(ActivityLog.started_at) == target_date,
    ).order_by(ActivityLog.started_at).all()

    return [
        {
            "id":               log.id,
            "status":           log.status.value,
            "started_at":       log.started_at.isoformat(),
            "ended_at":         log.ended_at.isoformat() if log.ended_at else None,
            "duration_seconds": log.duration_seconds,
            "confidence":       log.confidence,
        }
        for log in logs
    ]


# ══════════════════════════════════════════════════════════════
# ALERTS
# ══════════════════════════════════════════════════════════════

@router.get("/alerts")
def list_alerts(
    unread_only: bool = False,
    db: Session = Depends(get_db_fastapi),
    _: AdminUser = Depends(get_current_user)
):
    query = db.query(Alert)
    if unread_only:
        query = query.filter(Alert.is_read == False)
    alerts = query.order_by(Alert.triggered_at.desc()).limit(100).all()
    return [
        {
            "id":           a.id,
            "person_uid":   a.person.uid if a.person else None,
            "person_name":  a.person.name if a.person else None,
            "alert_type":   a.alert_type,
            "message":      a.message,
            "triggered_at": a.triggered_at.isoformat(),
            "is_read":      a.is_read,
        }
        for a in alerts
    ]

@router.post("/alerts/{alert_id}/read")
def mark_alert_read(
    alert_id: int,
    db: Session = Depends(get_db_fastapi),
    _: AdminUser = Depends(get_current_user)
):
    alert = db.query(Alert).filter(Alert.id == alert_id).first()
    if not alert:
        raise HTTPException(404, "Alert not found")
    alert.is_read = True
    db.commit()
    return {"message": "Marked as read"}