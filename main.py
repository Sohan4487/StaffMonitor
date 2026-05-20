# ============================================================
# main.py — FastAPI Application Entry Point
# Run with: uvicorn main:app --reload --port 8000
# ============================================================

import os
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from dotenv import load_dotenv

from db import init_db
from routes import router
from monitor import get_monitor

load_dotenv()


@asynccontextmanager
async def lifespan(app: FastAPI):
    # ── Startup ──
    print("\n" + "="*50)
    print("  AI Staff Monitor — Starting Up")
    print("="*50)
    init_db()
    get_monitor()    # Start camera in background thread
    print("\n✅ Server ready! Dashboard: http://localhost:8000\n")
    yield
    # ── Shutdown ──
    from monitor import monitor_instance
    if monitor_instance:
        monitor_instance.stop()


app = FastAPI(
    title       = os.getenv("APP_NAME", "AI Staff Monitor"),
    description = "AI-powered staff activity monitoring via CCTV",
    version     = "1.0.0",
    lifespan    = lifespan,
)

# Allow dashboard (running on port 3000) to talk to backend (port 8000)
app.add_middleware(
    CORSMiddleware,
    allow_origins  = ["*"],   # Tighten this in production
    allow_methods  = ["*"],
    allow_headers  = ["*"],
)

# Mount API routes under /api/
app.include_router(router, prefix="/api")

# Serve uploaded face photos as static files
os.makedirs("data/faces", exist_ok=True)
app.mount("/faces", StaticFiles(directory="data/faces"), name="faces")

@app.get("/health")
def health():
    return {"status": "ok", "app": os.getenv("APP_NAME", "AI Staff Monitor")}
