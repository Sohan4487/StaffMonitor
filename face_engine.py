# ============================================================
# face_engine.py — Face Detection, Encoding & Identity Matching (v2)
#
# Key improvements:
#   - Smart profile picture selection: only saves high-quality frames
#     (sharpness via Laplacian + frontal face score) — fixes blurry photo bug
#   - update_encoding() is now wired in on every confirmed match
#   - update_profile_photo() locks photo after admin upload (never auto-overwrite)
#   - delete_person() properly removes from cache + DB + disk
#   - merge_profiles() fixed to avoid subquery pattern
# ============================================================

import cv2
import face_recognition
import numpy as np
import json
import os
import logging
from datetime import datetime
from pathlib import Path
from typing import List, Tuple, Optional, Dict
from dataclasses import dataclass, field

from db import get_db
from models import Person, ProfileStatus

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ── Config ───────────────────────────────────────────────────
FACE_MATCH_THRESHOLD = float(os.getenv("FACE_MATCH_THRESHOLD", "0.55"))
FACES_DIR            = Path("data/faces")
FACES_DIR.mkdir(parents=True, exist_ok=True)

# Minimum Laplacian variance to consider a frame "sharp enough"
SHARPNESS_THRESHOLD = float(os.getenv("FACE_SHARPNESS_THRESHOLD", "80.0"))


# ── Data Classes ─────────────────────────────────────────────

@dataclass
class DetectedFace:
    uid:             str
    name:            str
    is_new:          bool
    confidence:      float
    bbox:            Tuple[int, int, int, int]
    encoding:        np.ndarray
    profile_picture: Optional[str] = None
    needs_review:    bool = False


# ── Face Engine ───────────────────────────────────────────────

class FaceEngine:
    """
    Manages all face recognition operations.
    In-memory cache: { uid: np.ndarray(128,) }
    DB is source of truth; cache is rebuilt on startup.
    """

    def __init__(self):
        self._known_encodings: Dict[str, np.ndarray] = {}
        self._uid_counter = 0
        # Track per-person best sharpness score for smart photo selection
        self._best_sharpness: Dict[str, float] = {}
        # If admin uploaded a photo, never auto-overwrite it
        self._admin_photo_lock: set = set()
        self._load_known_faces()
        logger.info(f"FaceEngine ready — {len(self._known_encodings)} known faces loaded")

    # ── Private ──────────────────────────────────────────────

    def _load_known_faces(self):
        with get_db() as db:
            persons = db.query(Person).filter(Person.is_active == True).all()
            for p in persons:
                try:
                    encoding = np.array(json.loads(p.face_encoding))
                    self._known_encodings[p.uid] = encoding
                    num = int(p.uid.split("-")[1])
                    self._uid_counter = max(self._uid_counter, num)
                except Exception as e:
                    logger.warning(f"Could not load encoding for {p.uid}: {e}")

    def _generate_uid(self) -> str:
        self._uid_counter += 1
        return f"STF-{self._uid_counter:04d}"

    def _sharpness_score(self, img: np.ndarray) -> float:
        """
        Laplacian variance — higher = sharper image.
        Blurry face images score below SHARPNESS_THRESHOLD.
        """
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        return float(cv2.Laplacian(gray, cv2.CV_64F).var())

    def _frontal_score(self, bbox: Tuple, frame_w: int) -> float:
        """
        Penalise faces near the frame edge (likely at an angle).
        Returns 0.0–1.0 where 1.0 = perfectly centred.
        """
        top, right, bottom, left = bbox
        face_cx = (left + right) / 2
        return 1.0 - abs(face_cx / frame_w - 0.5) * 2

    def _save_face_photo(
        self,
        frame: np.ndarray,
        bbox: Tuple,
        uid: str,
        force: bool = False
    ) -> Optional[str]:
        """
        Crop and save face photo ONLY if it's sharper than the current best.
        Adds 30% padding for a nicer profile crop.
        Returns saved path or None if skipped.
        """
        # Never overwrite admin-uploaded photos
        if uid in self._admin_photo_lock:
            return None

        top, right, bottom, left = bbox
        h, w = frame.shape[:2]
        pad_y = int((bottom - top) * 0.3)
        pad_x = int((right - left) * 0.3)
        top    = max(0, top - pad_y)
        bottom = min(h, bottom + pad_y)
        left   = max(0, left - pad_x)
        right  = min(w, right + pad_x)

        face_img = frame[top:bottom, left:right]
        if face_img.size == 0:
            return None

        sharpness = self._sharpness_score(face_img)

        if not force:
            # Skip blurry frames
            if sharpness < SHARPNESS_THRESHOLD:
                return None
            # Only replace if meaningfully sharper (>10% improvement)
            current_best = self._best_sharpness.get(uid, 0.0)
            if sharpness < current_best * 1.1:
                return None

        self._best_sharpness[uid] = sharpness
        filename = FACES_DIR / f"{uid}_profile.jpg"
        cv2.imwrite(str(filename), face_img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        logger.debug(f"📸 Saved profile photo for {uid} (sharpness={sharpness:.1f})")
        return str(filename)

    def _find_best_match(
        self, encoding: np.ndarray
    ) -> Tuple[Optional[str], float, bool]:
        if not self._known_encodings:
            return None, 0.0, False

        uids      = list(self._known_encodings.keys())
        encodings = list(self._known_encodings.values())
        distances = face_recognition.face_distance(encodings, encoding)
        best_idx  = int(np.argmin(distances))
        best_dist = float(distances[best_idx])
        confidence = max(0.0, 1.0 - best_dist)

        if best_dist < FACE_MATCH_THRESHOLD:
            return uids[best_idx], confidence, False   # Confident match
        elif best_dist < FACE_MATCH_THRESHOLD + 0.15:
            return uids[best_idx], confidence, True    # Ambiguous — needs review
        else:
            return None, confidence, False             # New person

    def _create_new_person(
        self, encoding: np.ndarray, frame: np.ndarray, bbox: Tuple
    ) -> Person:
        uid   = self._generate_uid()
        # Force-save first photo regardless of sharpness (first capture)
        photo = self._save_face_photo(frame, bbox, uid, force=True)

        with get_db() as db:
            person = Person(
                uid             = uid,
                face_encoding   = json.dumps(encoding.tolist()),
                profile_picture = photo,
                status          = ProfileStatus.AUTO,
                first_seen      = datetime.utcnow(),
                last_seen       = datetime.utcnow(),
            )
            db.add(person)
            db.flush()
            saved_uid   = person.uid
            saved_photo = person.profile_picture

        self._known_encodings[uid] = encoding
        logger.info(f"🆕 New person created: {uid}")
        from types import SimpleNamespace
        return SimpleNamespace(uid=saved_uid, profile_picture=saved_photo)

    def _update_last_seen(self, uid: str):
        with get_db() as db:
            person = db.query(Person).filter(Person.uid == uid).first()
            if person:
                person.last_seen = datetime.utcnow()

    # ── Public API ───────────────────────────────────────────

    def process_frame(self, frame: np.ndarray) -> List[DetectedFace]:
        """
        Main entry point. Pass in a BGR frame.
        Returns list of DetectedFace for every face found.
        """
        # Resize to 1/2 (better accuracy than 1/4, still fast)
        small_frame = cv2.resize(frame, (0, 0), fx=0.5, fy=0.5)
        rgb_small   = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

        locations = face_recognition.face_locations(rgb_small, model="hog")
        if not locations:
            return []

        encodings = face_recognition.face_encodings(rgb_small, locations)
        results: List[DetectedFace] = []

        for enc, loc in zip(encodings, locations):
            # Scale coords back to full frame
            top, right, bottom, left = [coord * 2 for coord in loc]
            bbox = (top, right, bottom, left)

            uid, confidence, needs_review = self._find_best_match(enc)

            if uid is not None:
                # Known person — improve encoding and try to save better photo
                self.update_encoding(uid, enc)
                saved = self._save_face_photo(frame, bbox, uid, force=False)
                if saved:
                    with get_db() as db:
                        person = db.query(Person).filter(Person.uid == uid).first()
                        if person:
                            person.profile_picture = saved
                self._update_last_seen(uid)
                with get_db() as db:
                    person = db.query(Person).filter(Person.uid == uid).first()
                    name  = person.name or f"Unknown — {uid}"
                    photo = person.profile_picture
                detected = DetectedFace(
                    uid=uid, name=name, is_new=False,
                    confidence=confidence, bbox=bbox, encoding=enc,
                    profile_picture=photo, needs_review=needs_review
                )
            else:
                # New person
                person = self._create_new_person(enc, frame, bbox)
                detected = DetectedFace(
                    uid=person.uid,
                    name=f"Unknown — {person.uid}",
                    is_new=True, confidence=0.0, bbox=bbox, encoding=enc,
                    profile_picture=person.profile_picture, needs_review=False
                )

            results.append(detected)

        return results

    def update_encoding(self, uid: str, new_encoding: np.ndarray):
        """
        Gradually improve face model over time.
        Uses an 85/15 weighted running average.
        """
        if uid in self._known_encodings:
            self._known_encodings[uid] = (
                self._known_encodings[uid] * 0.85 + new_encoding * 0.15
            )
            with get_db() as db:
                person = db.query(Person).filter(Person.uid == uid).first()
                if person:
                    person.face_encoding = json.dumps(
                        self._known_encodings[uid].tolist()
                    )

    def update_profile_photo(self, uid: str, photo_path: str):
        """
        Called when admin manually uploads a photo.
        Locks the photo so auto-capture never overwrites it.
        """
        self._admin_photo_lock.add(uid)
        self._best_sharpness[uid] = float('inf')
        with get_db() as db:
            person = db.query(Person).filter(Person.uid == uid).first()
            if person:
                person.profile_picture = photo_path

    def delete_person(self, uid: str):
        """
        Hard-delete a person and all related records.
        Also removes the profile photo file from disk.
        """
        with get_db() as db:
            person = db.query(Person).filter(Person.uid == uid).first()
            if not person:
                return
            # Delete photo file from disk
            if person.profile_picture:
                try:
                    Path(person.profile_picture).unlink(missing_ok=True)
                except Exception:
                    pass
            db.delete(person)

        self._known_encodings.pop(uid, None)
        self._best_sharpness.pop(uid, None)
        self._admin_photo_lock.discard(uid)
        logger.info(f"🗑️  Deleted person: {uid}")

    def merge_profiles(self, uid_keep: str, uid_delete: str):
        """Merge two profiles that are actually the same person."""
        from models import ActivityLog
        with get_db() as db:
            person_keep   = db.query(Person).filter(Person.uid == uid_keep).first()
            person_delete = db.query(Person).filter(Person.uid == uid_delete).first()
            if not person_keep or not person_delete:
                logger.warning(f"Merge failed: one or both UIDs not found")
                return

            # Move all activity logs to the keeper
            db.query(ActivityLog).filter(
                ActivityLog.person_id == person_delete.id
            ).update({"person_id": person_keep.id})

            db.delete(person_delete)

        self._known_encodings.pop(uid_delete, None)
        self._best_sharpness.pop(uid_delete, None)
        self._admin_photo_lock.discard(uid_delete)
        logger.info(f"✅ Merged {uid_delete} → {uid_keep}")

    def reload_cache(self):
        self._known_encodings.clear()
        self._load_known_faces()
        logger.info(f"🔄 Cache reloaded — {len(self._known_encodings)} faces")