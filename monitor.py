# ============================================================
# monitor.py — Main Camera Monitor Loop (v2)
#
# Key improvements:
#   - Closes all open activity logs on shutdown (fixes lost sessions)
#   - Passes uid to ActivityEngine for per-person pose caching
#   - Tracks all 8 statuses including eating, drinking, stretching
#   - get_live_persons() is thread-safe (uses lock)
#   - Lower buffer size on camera reduces lag
# ============================================================

import cv2
import time
import threading
import logging
import os
from datetime import datetime
from typing import Dict, Optional
from dataclasses import dataclass, field

from db import get_db
from models import ActivityLog, ActivityStatus, Alert, Person
from face_engine import FaceEngine, DetectedFace
from activity_engine import ActivityEngine

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

# ── Config ───────────────────────────────────────────────────
CAMERA_FPS             = int(os.getenv("CAMERA_FPS", "10"))
DISTRACTION_ALERT_SECS = int(os.getenv("DISTRACTION_ALERT_SECONDS", "120"))

# Statuses that count as "distracted" for alerts
DISTRACTED_STATUSES = {
    ActivityStatus.PHONE,
    ActivityStatus.SLEEPING,
    ActivityStatus.EATING,
    ActivityStatus.DISTRACTED,
    ActivityStatus.DRINKING,
}


# ── Per-person Tracking State ─────────────────────────────────

@dataclass
class PersonState:
    uid:             str
    current_status:  ActivityStatus = ActivityStatus.IDLE
    status_since:    datetime = field(default_factory=datetime.utcnow)
    current_log_id:  Optional[int] = None
    last_alert_time: Optional[datetime] = None
    frames_missed:   int = 0


# ── Monitor ───────────────────────────────────────────────────

class CameraMonitor:

    def __init__(self, camera_source: str = "0", camera_id: str = "CAM-01"):
        self.camera_source   = int(camera_source) if camera_source.isdigit() else camera_source
        self.camera_id       = camera_id
        self.face_engine     = FaceEngine()
        self.activity_engine = ActivityEngine()

        self._running      = False
        self._thread       = None
        self._lock         = threading.Lock()
        self._latest_frame = None
        self._person_states: Dict[str, PersonState] = {}

        self.stats = {
            "total_seen_today":     0,
            "currently_working":    0,
            "currently_distracted": 0,
            "currently_idle":       0,
            "frame_count":          0,
            "fps":                  0,
        }

    # ── Public API ───────────────────────────────────────────

    def start(self):
        if self._running:
            return
        self._running = True
        self._thread  = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()
        logger.info(f"🎥 Camera monitor started — source: {self.camera_source}")

    def stop(self):
        """Graceful stop: close all open activity logs before exiting."""
        logger.info("🛑 Stopping camera monitor...")
        self._running = False

        # Close all open logs so analytics don't lose the last session
        now = datetime.utcnow()
        for uid in list(self._person_states.keys()):
            try:
                self._close_log(uid, now)
            except Exception as e:
                logger.warning(f"Could not close log for {uid}: {e}")

        if self._thread:
            self._thread.join(timeout=5)
        logger.info("✅ Camera monitor stopped cleanly")

    def get_latest_frame(self) -> Optional[bytes]:
        with self._lock:
            if self._latest_frame is None:
                return None
            _, buffer = cv2.imencode(
                ".jpg", self._latest_frame,
                [cv2.IMWRITE_JPEG_QUALITY, 75]  # 75 = good balance of quality vs lag
            )
            return buffer.tobytes()

    def get_live_persons(self) -> list:
        """Thread-safe snapshot of current person states for the API."""
        with self._lock:
            return [
                {
                    "uid":           uid,
                    "status":        state.current_status.value,
                    "status_since":  state.status_since.isoformat(),
                    "frames_missed": state.frames_missed,
                }
                for uid, state in self._person_states.items()
            ]

    # ── Main Loop ────────────────────────────────────────────

    def _run_loop(self):
        cap = cv2.VideoCapture(self.camera_source)
        if not cap.isOpened():
            logger.error(f"❌ Cannot open camera: {self.camera_source}")
            self._running = False
            return

        cap.set(cv2.CAP_PROP_FRAME_WIDTH,  int(os.getenv("FRAME_WIDTH",  "1280")))
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(os.getenv("FRAME_HEIGHT", "720")))
        # Buffer of 1 = always grab the most recent frame, reduces lag
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        frame_interval = 1.0 / CAMERA_FPS
        last_fps_time  = time.time()
        fps_count      = 0

        while self._running:
            loop_start = time.time()

            ret, frame = cap.read()
            if not ret:
                logger.warning("⚠️ Frame read failed, retrying...")
                time.sleep(0.3)
                continue

            detected_faces = self.face_engine.process_frame(frame)
            seen_uids = set()

            for face in detected_faces:
                seen_uids.add(face.uid)
                # Pass uid so ActivityEngine caches pose results per person
                status, conf, frame = self.activity_engine.classify(
                    frame, face.bbox, uid=face.uid
                )
                frame = self.activity_engine.annotate_frame(
                    frame, face.bbox, status, face.name, conf
                )
                self._update_person_state(face, status, conf)

            for uid in list(self._person_states.keys()):
                if uid not in seen_uids:
                    self._handle_absence(uid)

            self._update_stats()

            with self._lock:
                self._latest_frame = frame.copy()

            fps_count += 1
            if time.time() - last_fps_time >= 1.0:
                self.stats["fps"] = fps_count
                fps_count = 0
                last_fps_time = time.time()

            elapsed    = time.time() - loop_start
            sleep_time = frame_interval - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)

        cap.release()

    # ── State Management ─────────────────────────────────────

    def _update_person_state(self, face: DetectedFace, status: ActivityStatus, conf: float):
        uid = face.uid
        now = datetime.utcnow()

        if uid not in self._person_states:
            self._person_states[uid] = PersonState(uid=uid)
            self.stats["total_seen_today"] += 1
            self._open_log(uid, status, conf)
            logger.info(f"👤 {face.name} ({uid}) entered frame")
            return

        state = self._person_states[uid]
        state.frames_missed = 0

        if state.current_status != status:
            self._close_log(uid, now)
            self._open_log(uid, status, conf)
            state.current_status = status
            state.status_since   = now

        self._check_alert(uid, status, now)

    def _handle_absence(self, uid: str):
        state = self._person_states[uid]
        state.frames_missed += 1
        absent_threshold = CAMERA_FPS * 5

        if state.frames_missed >= absent_threshold:
            if state.current_status != ActivityStatus.ABSENT:
                self._close_log(uid, datetime.utcnow())
                self._open_log(uid, ActivityStatus.ABSENT, 1.0)
                state.current_status = ActivityStatus.ABSENT

    def _open_log(self, uid: str, status: ActivityStatus, conf: float):
        with get_db() as db:
            person = db.query(Person).filter(Person.uid == uid).first()
            if not person:
                return
            log = ActivityLog(
                person_id  = person.id,
                camera_id  = self.camera_id,
                status     = status,
                started_at = datetime.utcnow(),
                confidence = conf,
            )
            db.add(log)
            db.flush()
            if uid in self._person_states:
                self._person_states[uid].current_log_id = log.id

    def _close_log(self, uid: str, ended_at: datetime):
        state = self._person_states.get(uid)
        if not state or not state.current_log_id:
            return
        with get_db() as db:
            log = db.query(ActivityLog).filter(
                ActivityLog.id == state.current_log_id
            ).first()
            if log and not log.ended_at:
                log.close(ended_at)
        state.current_log_id = None

    def _check_alert(self, uid: str, status: ActivityStatus, now: datetime):
        if status not in DISTRACTED_STATUSES:
            return

        state    = self._person_states[uid]
        duration = (now - state.status_since).total_seconds()

        if duration < DISTRACTION_ALERT_SECS:
            return

        if state.last_alert_time and (
            now - state.last_alert_time
        ).total_seconds() < DISTRACTION_ALERT_SECS:
            return

        state.last_alert_time = now
        with get_db() as db:
            person = db.query(Person).filter(Person.uid == uid).first()
            if not person:
                return
            alert = Alert(
                person_id  = person.id,
                camera_id  = self.camera_id,
                alert_type = status.value,
                message    = (
                    f"{person.name or uid} has been {status.value} "
                    f"for {int(duration // 60)} minutes."
                ),
            )
            db.add(alert)
            logger.warning(f"🚨 Alert: {alert.message}")

    def _update_stats(self):
        working = distracted = idle = 0
        absent_threshold = CAMERA_FPS * 5
        for uid, state in self._person_states.items():
            if state.frames_missed > absent_threshold:
                continue
            if state.current_status == ActivityStatus.WORKING:
                working += 1
            elif state.current_status in DISTRACTED_STATUSES:
                distracted += 1
            else:
                idle += 1
        self.stats.update({
            "currently_working":    working,
            "currently_distracted": distracted,
            "currently_idle":       idle,
        })
        self.stats["frame_count"] += 1


# ── Singleton ─────────────────────────────────────────────────

monitor_instance: Optional[CameraMonitor] = None

def get_monitor() -> CameraMonitor:
    global monitor_instance
    if monitor_instance is None:
        source = os.getenv("CAMERA_SOURCE", "0")
        monitor_instance = CameraMonitor(camera_source=str(source))
        monitor_instance.start()
    return monitor_instance


if __name__ == "__main__":
    monitor = get_monitor()
    logger.info("Monitor running. Press Ctrl+C to stop.")
    try:
        while True:
            time.sleep(5)
            logger.info(f"Stats: {monitor.stats}")
    except KeyboardInterrupt:
        monitor.stop()