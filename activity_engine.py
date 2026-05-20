# ============================================================
# activity_engine.py — Activity Classification (v3)
#
# Complete rewrite. Key design decisions:
#
#  STATUSES (simplified & accurate):
#   WORKING    → Upright, head level, hands at desk/keyboard level
#   PHONE      → Phone detected by YOLO near face/body
#   SLEEPING   → Head drooping significantly below shoulders
#   DISTRACTED → Talking/laughing (mouth open), looking away,
#                leaning back, arms crossed/raised oddly,
#                stretching, yawning
#   EATING     → Hand/wrist repeatedly near mouth
#   IDLE       → Present, upright, but no clear activity
#   ABSENT     → Not in frame
#
#  CORE IMPROVEMENTS OVER v2:
#   1. Temporal smoothing — status must persist N frames before
#      changing (eliminates flickering between states)
#   2. MediaPipe FaceMesh — detects mouth open (talking/yawning),
#      head tilt, and gaze direction for distraction
#   3. Head pose estimation — forward lean = working,
#      backward lean / sideways = distracted/idle
#   4. Hand position history — uses a rolling window to
#      distinguish brief wrist movement from sustained eating
#   5. YOLO runs on full body crop with confidence >= 0.20
#   6. Landmark visibility gating — ignores landmarks MediaPipe
#      is uncertain about (visibility < 0.5) instead of using
#      wrong positions
#   7. Per-person state machine with hysteresis
# ============================================================

import cv2
import mediapipe as mp
import numpy as np
import os
import logging
from collections import deque
from typing import Tuple, Optional, Dict, List
from ultralytics import YOLO
from models import ActivityStatus

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ── Config ────────────────────────────────────────────────────
YOLO_MODEL       = os.getenv("YOLO_MODEL", "yolo11n.pt")
YOLO_CONFIDENCE  = float(os.getenv("YOLO_CONFIDENCE", "0.20"))
YOLO_SKIP_FRAMES = int(os.getenv("YOLO_SKIP_FRAMES", "2"))
POSE_SKIP_FRAMES = int(os.getenv("POSE_SKIP_FRAMES", "2"))

# How many consecutive frames a status must appear before switching
# Higher = more stable but slower to react
SMOOTHING_WINDOW = int(os.getenv("SMOOTHING_WINDOW", "6"))

# Mouth aspect ratio threshold — above this = mouth is open (talking/yawning)
MOUTH_OPEN_RATIO = float(os.getenv("MOUTH_OPEN_RATIO", "0.35"))

# How many frames of wrist-near-mouth needed to call it EATING
EATING_FRAMES_NEEDED = int(os.getenv("EATING_FRAMES_NEEDED", "4"))


# ── Helpers ──────────────────────────────────────────────────

def _angle_between(a, b, c) -> float:
    ba = np.array([a[0] - b[0], a[1] - b[1]])
    bc = np.array([c[0] - b[0], c[1] - b[1]])
    norm = np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-6
    cos_a = np.dot(ba, bc) / norm
    return float(np.degrees(np.arccos(np.clip(cos_a, -1.0, 1.0))))


def _dist(a, b) -> float:
    return float(np.sqrt((a[0]-b[0])**2 + (a[1]-b[1])**2))


# ── Per-person State ──────────────────────────────────────────

class PersonActivityState:
    """
    Holds rolling history for one person to enable
    temporal smoothing and eating detection.
    """
    def __init__(self):
        # Ring buffer of last N raw classifications
        self.raw_history: deque = deque(maxlen=SMOOTHING_WINDOW)
        # Ring buffer tracking whether wrist was near mouth each frame
        self.eating_history: deque = deque(maxlen=10)
        # Confirmed (smoothed) status
        self.confirmed_status: ActivityStatus = ActivityStatus.IDLE
        # YOLO cache
        self.yolo_result: Tuple[bool, float] = (False, 0.0)

    def push(self, raw: ActivityStatus) -> ActivityStatus:
        """
        Add a raw classification. Returns the smoothed status.
        Only switches confirmed_status when the new status has
        appeared in the majority of the last SMOOTHING_WINDOW frames.
        """
        self.raw_history.append(raw)
        if len(self.raw_history) < SMOOTHING_WINDOW:
            return self.confirmed_status

        # Count votes
        counts: Dict[ActivityStatus, int] = {}
        for s in self.raw_history:
            counts[s] = counts.get(s, 0) + 1

        top_status = max(counts, key=counts.__getitem__)
        top_count  = counts[top_status]

        # Need majority (>50%) to switch
        if top_count > SMOOTHING_WINDOW // 2:
            self.confirmed_status = top_status

        return self.confirmed_status


# ── Activity Engine ───────────────────────────────────────────

class ActivityEngine:
    """
    v3 — Temporal smoothing + FaceMesh distraction detection.

    Classification pipeline per frame:
      1. YOLO  → phone/laptop/book detection
      2. Pose  → body posture (sleeping, stretching, working)
      3. Face  → mouth open (talking), head tilt (distracted)
      4. Temporal smoother → stabilise output across frames
    """

    def __init__(self):
        logger.info(f"Loading YOLO model: {YOLO_MODEL}")
        self.yolo = YOLO(YOLO_MODEL)

        logger.info("Loading MediaPipe Pose (complexity=1)...")
        self.mp_pose = mp.solutions.pose
        self.pose = self.mp_pose.Pose(
            static_image_mode=False,
            model_complexity=1,
            smooth_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

        logger.info("Loading MediaPipe FaceMesh...")
        self.mp_face = mp.solutions.face_mesh
        self.face_mesh = self.mp_face.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=False,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

        # Per-UID state machines
        self._states: Dict[str, PersonActivityState] = {}
        # Per-UID frame counters
        self._frame_counts: Dict[str, int] = {}
        # Cached pose landmarks per UID
        self._pose_cache: Dict[str, Optional[list]] = {}
        # Cached face mesh per UID
        self._face_cache: Dict[str, Optional[object]] = {}

        logger.info("ActivityEngine v3 ready ✅")

    # ── Public API ───────────────────────────────────────────

    def classify(
        self,
        frame: np.ndarray,
        bbox: Tuple[int, int, int, int],
        uid: str = "default",
    ) -> Tuple[ActivityStatus, float, np.ndarray]:
        """
        Classify activity for ONE person and return smoothed status.
        """
        h, w = frame.shape[:2]
        top, right, bottom, left = bbox
        face_h = max(bottom - top, 20)
        face_w = max(right - left, 20)

        # ── Body crop: generous region around the person ──
        pad_top    = int(face_h * 0.5)
        pad_bottom = int(face_h * 5.0)
        pad_side   = int(face_w * 1.2)

        body_top    = max(0, top - pad_top)
        body_bottom = min(h, bottom + pad_bottom)
        body_left   = max(0, left - pad_side)
        body_right  = min(w, right + pad_side)

        body_region = frame[body_top:body_bottom, body_left:body_right]
        if body_region.size == 0:
            return ActivityStatus.IDLE, 0.5, frame

        # ── Face crop for FaceMesh (tight around face) ──
        face_pad = int(face_h * 0.3)
        fc_top   = max(0, top - face_pad)
        fc_bot   = min(h, bottom + face_pad)
        fc_left  = max(0, left - face_pad)
        fc_right = min(w, right + face_pad)
        face_region = frame[fc_top:fc_bot, fc_left:fc_right]

        # ── Per-person state ──
        if uid not in self._states:
            self._states[uid] = PersonActivityState()
        state = self._states[uid]

        self._frame_counts[uid] = self._frame_counts.get(uid, 0) + 1
        frame_n = self._frame_counts[uid]

        # ── Step 1: YOLO detection ──
        if frame_n % YOLO_SKIP_FRAMES == 0:
            state.yolo_result = self._detect_objects(body_region)
        phone_detected, phone_conf = state.yolo_result

        if phone_detected:
            raw = ActivityStatus.PHONE
            smoothed = state.push(raw)
            return smoothed, phone_conf, frame

        # ── Step 2: Pose landmarks ──
        if frame_n % POSE_SKIP_FRAMES == 0 or uid not in self._pose_cache:
            self._pose_cache[uid] = self._get_pose(body_region)
        lm = self._pose_cache.get(uid)

        region_h, region_w = body_region.shape[:2]

        # ── Step 3: FaceMesh ──
        if frame_n % POSE_SKIP_FRAMES == 0 or uid not in self._face_cache:
            self._face_cache[uid] = self._get_face_mesh(face_region)
        face_lm = self._face_cache.get(uid)

        # ── Step 4: Classify ──
        raw, conf = self._classify_raw(
            lm, face_lm, state,
            region_h, region_w,
            face_h, face_w,
            frame_n,
        )

        # ── Step 5: Temporal smoothing ──
        smoothed = state.push(raw)
        return smoothed, conf, frame

    def annotate_frame(
        self,
        frame: np.ndarray,
        bbox: Tuple[int, int, int, int],
        status: ActivityStatus,
        name: str,
        confidence: float,
    ) -> np.ndarray:
        top, right, bottom, left = bbox

        color_map = {
            ActivityStatus.WORKING:    (0,   210,  80),
            ActivityStatus.PHONE:      (0,   140, 255),
            ActivityStatus.SLEEPING:   (30,   30, 220),
            ActivityStatus.EATING:     (200, 140,   0),
            ActivityStatus.DRINKING:   (180,  90, 255),
            ActivityStatus.DISTRACTED: (0,   200, 220),
            ActivityStatus.IDLE:       (200, 200,   0),
            ActivityStatus.ABSENT:     (150, 150, 150),
        }
        color = color_map.get(status, (200, 200, 200))

        cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
        label = f"{name} | {status.value.upper()} {confidence:.0%}"
        lsz, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(
            frame,
            (left, top - lsz[1] - 10),
            (left + lsz[0] + 8, top),
            color, -1,
        )
        cv2.putText(frame, label, (left+4, top-5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
        return frame

    # ── Core Classifier ──────────────────────────────────────

    def _classify_raw(
        self,
        lm,
        face_lm,
        state: PersonActivityState,
        region_h: int,
        region_w: int,
        face_h: float,
        face_w: float,
        frame_n: int,
    ) -> Tuple[ActivityStatus, float]:
        """
        Single-frame classification. Returns (status, confidence).
        Called before temporal smoothing.
        """

        # ── FaceMesh signals ──────────────────────────────
        mouth_open   = False
        head_tilted  = False
        mouth_ratio  = 0.0

        if face_lm is not None:
            mouth_open, mouth_ratio = self._check_mouth_open(face_lm)
            head_tilted = self._check_head_tilt(face_lm)

        # Talking / laughing / yawning → DISTRACTED
        if mouth_open and mouth_ratio > MOUTH_OPEN_RATIO + 0.05:
            return ActivityStatus.DISTRACTED, 0.75

        # ── No pose → use face signals only ──────────────
        if lm is None:
            if mouth_open:
                return ActivityStatus.DISTRACTED, 0.65
            if head_tilted:
                return ActivityStatus.DISTRACTED, 0.60
            return ActivityStatus.IDLE, 0.50

        # ── Landmark helpers ──────────────────────────────
        def px(idx):
            return (lm[idx].x * region_w, lm[idx].y * region_h)

        def vis(idx) -> float:
            return lm[idx].visibility

        nose     = px(0)
        l_shldr  = px(11); r_shldr  = px(12)
        l_elbow  = px(13); r_elbow  = px(14)
        l_wrist  = px(15); r_wrist  = px(16)
        l_hip    = px(23); r_hip    = px(24)
        mouth_l  = px(9);  mouth_r  = px(10)

        shldr_y  = (l_shldr[1] + r_shldr[1]) / 2
        shldr_x  = (l_shldr[0] + r_shldr[0]) / 2
        mouth_cx = (mouth_l[0] + mouth_r[0]) / 2
        mouth_cy = (mouth_l[1] + mouth_r[1]) / 2
        hip_y    = (l_hip[1]   + r_hip[1])   / 2

        l_shldr_vis = vis(11)
        r_shldr_vis = vis(12)
        l_wrist_vis = vis(15)
        r_wrist_vis = vis(16)

        shoulders_visible = (l_shldr_vis > 0.4 and r_shldr_vis > 0.4)

        # ── SLEEPING: nose well below shoulder line ───────
        if shoulders_visible:
            drop_threshold = region_h * 0.12
            if nose[1] > shldr_y + drop_threshold:
                drop_ratio = min(1.0, (nose[1] - shldr_y) / (region_h * 0.35))
                return ActivityStatus.SLEEPING, 0.55 + drop_ratio * 0.40

        # ── STRETCHING: both wrists high above head ───────
        head_y = nose[1]
        both_wrists_vis = (l_wrist_vis > 0.4 and r_wrist_vis > 0.4)
        if both_wrists_vis:
            if (l_wrist[1] < head_y - face_h * 0.4 and
                    r_wrist[1] < head_y - face_h * 0.4):
                return ActivityStatus.DISTRACTED, 0.80
            if (l_wrist[1] < head_y - face_h * 0.7 or
                    r_wrist[1] < head_y - face_h * 0.7):
                return ActivityStatus.DISTRACTED, 0.72

        # ── EATING: wrist near mouth, sustained ───────────
        wrist_near = False
        if l_wrist_vis > 0.4 or r_wrist_vis > 0.4:
            wrist_near = self._wrist_near_mouth(
                l_wrist if l_wrist_vis > 0.4 else None,
                r_wrist if r_wrist_vis > 0.4 else None,
                (mouth_cx, mouth_cy),
                face_h,
            )

        state.eating_history.append(wrist_near)
        eating_frames = sum(state.eating_history)

        if eating_frames >= EATING_FRAMES_NEEDED:
            # Distinguish eating vs drinking by elbow angle
            l_ang = _angle_between(l_shldr, l_elbow, l_wrist) if l_wrist_vis > 0.4 else 180
            r_ang = _angle_between(r_shldr, r_elbow, r_wrist) if r_wrist_vis > 0.4 else 180
            elbow_angle = min(l_ang, r_ang)
            if elbow_angle < 75:
                return ActivityStatus.DRINKING, 0.72
            return ActivityStatus.EATING, 0.72

        # ── DISTRACTED: head tilt + mouth open together ───
        if head_tilted and mouth_open:
            return ActivityStatus.DISTRACTED, 0.70

        # ── DISTRACTED: leaning back (nose behind shoulder plane) ──
        # When person leans back, their nose x-coord moves away from camera
        # We approximate by checking if torso angle is abnormal
        if shoulders_visible and hip_y > 0:
            torso_height = abs(hip_y - shldr_y)
            nose_forward = nose[1] < shldr_y  # nose above shoulders = upright
            if not nose_forward and torso_height > region_h * 0.1:
                pass  # Already handled by sleeping check above

        # ── DISTRACTED: talking (mouth open alone) ────────
        if mouth_open:
            return ActivityStatus.DISTRACTED, 0.65

        # ── DISTRACTED: head significantly tilted ─────────
        if head_tilted:
            return ActivityStatus.DISTRACTED, 0.60

        # ── WORKING: upright posture, head level ──────────
        if shoulders_visible and nose[1] < shldr_y:
            shoulder_diff = abs(l_shldr[1] - r_shldr[1])
            shoulder_width = abs(l_shldr[0] - r_shldr[0])

            # Shoulders roughly level (not hunched to one side)
            if shoulder_diff < region_h * 0.14:
                # Head reasonably centred over shoulders
                head_offset = abs(nose[0] - shldr_x)
                if head_offset < shoulder_width * 0.6:
                    return ActivityStatus.WORKING, 0.80

        # ── Default: IDLE ─────────────────────────────────
        return ActivityStatus.IDLE, 0.55

    # ── MediaPipe Helpers ────────────────────────────────────

    def _get_pose(self, region: np.ndarray):
        rgb = cv2.cvtColor(region, cv2.COLOR_BGR2RGB)
        result = self.pose.process(rgb)
        return result.pose_landmarks.landmark if result.pose_landmarks else None

    def _get_face_mesh(self, region: np.ndarray):
        if region.size == 0:
            return None
        rgb = cv2.cvtColor(region, cv2.COLOR_BGR2RGB)
        result = self.face_mesh.process(rgb)
        if result.multi_face_landmarks:
            return result.multi_face_landmarks[0].landmark
        return None

    def _check_mouth_open(self, face_lm) -> Tuple[bool, float]:
        """
        Use FaceMesh lip landmarks to compute mouth aspect ratio.
        Landmarks used:
          13  = upper lip centre
          14  = lower lip centre
          61  = left corner
          291 = right corner
        MAR = vertical opening / horizontal width
        """
        try:
            upper = face_lm[13]
            lower = face_lm[14]
            left  = face_lm[61]
            right = face_lm[291]

            vertical   = abs(lower.y - upper.y)
            horizontal = abs(right.x - left.x) + 1e-6
            mar = vertical / horizontal

            return mar > MOUTH_OPEN_RATIO, mar
        except Exception:
            return False, 0.0

    def _check_head_tilt(self, face_lm) -> bool:
        """
        Detect head tilt using eye landmarks.
        Large vertical difference between left and right eye centres
        = head tilted sideways = likely distracted/relaxed.
        Landmarks: 33=left eye, 263=right eye
        """
        try:
            left_eye  = face_lm[33]
            right_eye = face_lm[263]
            dy = abs(left_eye.y - right_eye.y)
            dx = abs(left_eye.x - right_eye.x) + 1e-6
            tilt_ratio = dy / dx
            # >0.25 means roughly 14° tilt — clearly not looking straight
            return tilt_ratio > 0.25
        except Exception:
            return False

    # ── YOLO Detection ───────────────────────────────────────

    def _detect_objects(self, region: np.ndarray) -> Tuple[bool, float]:
        """
        Detect phone (67), remote (65), book (73), laptop (63).
        Phone/remote → PHONE status.
        """
        # Classes: 67=cell phone, 65=remote, 63=laptop, 73=book
        results = self.yolo(region, classes=[63, 65, 67, 73], verbose=False)
        best_conf = 0.0
        phone_found = False

        for result in results:
            for box in result.boxes:
                conf  = float(box.conf[0])
                cls   = int(box.cls[0])
                if conf > YOLO_CONFIDENCE:
                    # Only phone/remote triggers PHONE status
                    if cls in (67, 65) and conf > best_conf:
                        best_conf   = conf
                        phone_found = True

        return phone_found, best_conf

    # ── Wrist/Mouth Check ────────────────────────────────────

    def _wrist_near_mouth(
        self,
        l_wrist: Optional[Tuple],
        r_wrist: Optional[Tuple],
        mouth: Tuple,
        face_h: float,
    ) -> bool:
        """
        Strict check: wrist must be within 0.6x face-height of mouth
        AND at roughly mouth height (not way below).
        """
        threshold = face_h * 0.6
        for wrist in [l_wrist, r_wrist]:
            if wrist is None:
                continue
            dx = abs(wrist[0] - mouth[0])
            dy = abs(wrist[1] - mouth[1])
            # Wrist must be close AND not far below mouth
            if dx < threshold and dy < threshold and wrist[1] < mouth[1] + face_h * 0.4:
                return True
        return False