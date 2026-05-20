# AI Staff Monitor — Setup Guide

## What you're getting

A complete AI-powered staff/student activity monitoring system:
- **Detects faces** from CCTV/webcam automatically
- **Auto-creates profiles** (STF-0001, STF-0002...) for every new person
- **Classifies activity** — Working, Using Phone, Sleeping, Idle
- **Prevents duplicates** — same person from different angles = one profile
- **Web dashboard** — live feed, analytics, profile management, alerts
- **Admin fills in names later** — no pre-registration needed

---

## System Requirements

- Python 3.9 or higher
- Windows / macOS / Linux (Ubuntu recommended)
- Webcam or IP camera (RTSP)
- Minimum 4GB RAM (8GB recommended for classrooms)
- Any modern CPU (GPU optional but faster)

---

## Step 1 — Install Python dependencies

```bash
# Navigate to the project folder
cd staff_monitor

# (Recommended) Create a virtual environment
python -m venv venv
source venv/bin/activate        # Linux/Mac
venv\Scripts\activate           # Windows

# Install all packages
pip install -r requirements.txt
```

**Note:** The first run downloads YOLOv8 model (~6MB) automatically.
`dlib` may require CMake — install it with:
```bash
# Ubuntu
sudo apt install cmake build-essential

# macOS
brew install cmake

# Windows: install cmake from https://cmake.org/download/
```

---

## Step 2 — Configure your settings

```bash
# Copy the example config
cp .env.example .env

# Edit .env with your settings
nano .env   # or use any text editor
```

**Key settings to change:**
```
CAMERA_SOURCE=0              # 0 = laptop webcam, 1 = second cam
# For IP camera:
# CAMERA_SOURCE=rtsp://admin:password@192.168.1.64/stream

SECRET_KEY=your-random-secret-here   # Change this!
ORG_NAME=My School / Company
TIMEZONE=Asia/Kolkata
```

---

## Step 3 — Start the backend server

```bash
cd backend
python db.py          # Creates the database (first time only)
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

You should see:
```
==================================================
  AI Staff Monitor — Starting Up
==================================================
📦 Initialising database...
✅ Default admin created — username: admin | password: admin123
✅ Default camera registered as CAM-01
✅ Database ready!
Loading YOLOv8 model...
Loading MediaPipe Pose...
ActivityEngine ready ✅
FaceEngine ready — 0 known faces loaded
🎥 Camera monitor started — source: 0
✅ Server ready! Dashboard: http://localhost:8000
```

---

## Step 4 — Open the dashboard

Open `frontend/dashboard.html` in your browser.

Login with:
- Username: `admin`
- Password: `admin123`

**Change the password after first login!**

---

## How it works in practice

### For offices:
1. Start the system — it detects all staff automatically
2. Each new face gets a profile: STF-0001, STF-0002, etc.
3. A photo is auto-captured as profile picture
4. Admin goes to **Profiles** tab and fills in names
5. Analytics shows daily working hours per person

### For classrooms:
The system handles 60+ students robustly:
- Each unique face gets ONE profile (duplicate prevention)
- The 3-zone matching: confident → ambiguous → new person
- Ambiguous matches are flagged for admin review
- Go to **Profiles** → filter "Auto-created" to review flagged entries
- Use **Merge Profiles** (API) if the same student was created twice

---

## API Endpoints (for developers)

The backend runs at `http://localhost:8000`

| Method | Path | Description |
|--------|------|-------------|
| POST | /api/auth/login | Get JWT token |
| GET | /api/live/stats | Live stats |
| GET | /api/live/persons | People in frame now |
| GET | /api/stream/CAM-01 | MJPEG camera stream |
| GET | /api/persons | All profiles |
| PUT | /api/persons/{uid} | Update name/role |
| GET | /api/analytics/daily | Today's summary |
| GET | /api/alerts | Distraction alerts |
| POST | /api/persons/merge | Merge duplicate profiles |

Interactive API docs: http://localhost:8000/docs

---

## Running on a server (for multiple organisations)

```bash
# Install nginx
sudo apt install nginx

# Run backend as service
pip install gunicorn
gunicorn main:app -w 4 -k uvicorn.workers.UvicornWorker --bind 0.0.0.0:8000

# For multiple orgs: run on different ports (8000, 8001, 8002...)
# Each org gets their own .env with separate DATABASE_URL
```

---

## Troubleshooting

**Camera not opening:**
```
CAMERA_SOURCE=0   # Try 1, 2 if 0 doesn't work
# Test in Python: python -c "import cv2; cap=cv2.VideoCapture(0); print(cap.isOpened())"
```

**dlib install fails:**
```bash
pip install dlib --verbose   # See the actual error
# Or use conda: conda install -c conda-forge dlib
```

**Face detection too slow:**
- Lower `CAMERA_FPS=5` in .env
- The system processes 1/4 resolution frames for speed

**Duplicate profiles in classroom:**
- Increase `FACE_MATCH_THRESHOLD=0.65` in .env (stricter matching)
- Use the merge API to combine duplicates

---

## File Structure

```
staff_monitor/
├── backend/
│   ├── main.py           ← FastAPI app entry point
│   ├── models.py         ← Database table definitions
│   ├── db.py             ← Database connection
│   ├── face_engine.py    ← Face detection & identity matching
│   ├── activity_engine.py ← Working/phone/sleeping detection
│   ├── monitor.py        ← Main camera loop
│   └── routes.py         ← All REST API endpoints
├── frontend/
│   └── dashboard.html    ← Complete web dashboard
├── data/
│   ├── faces/            ← Auto-captured face photos
│   └── logs/             ← Log files
├── requirements.txt      ← Python dependencies
└── .env.example          ← Config template
```
