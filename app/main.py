"""vision-service entrypoint — FastAPI app + background supervisor/janitor.

Run: `uvicorn app.main:app --host 0.0.0.0 --port 8130` (see homehub-vision.service).
Behind nginx at `/vision/` (see ../nginx). The dashboard hits the stream + occupancy
+ enrollment + guest routes; the reader and the listen service read /occupancy +
/who_is_here + /history/* + /room/<zone>/look.

Ships runnable with VISION_BACKEND=null / VISION_FACE_BACKEND=null (no torch / no
ROCm): streaming, recording, retention, roster-sync, MQTT producer and all dashboard
plumbing work; identity lights up when a real backend is installed (see ../DECISIONS.md).
"""
from __future__ import annotations

import os
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from .config import cfg
from .face_audit import FaceAuditor
from .ingest import init_ingestion
from .perception import annotate_face_in_thumb, assess_thumb_quality
from .reaper import OccupancyReaper
from .retention import Janitor
from .roomread import RoomReader
from .routes import (camctl, enroll, gpuyield, guests, imaging, occupancy, privacy, ptz,
                     recordings, roomread as roomread_routes, streams)
from .state import gallery, index
from .supervisor import Supervisor

_supervisor: Supervisor | None = None
_janitor: Janitor | None = None
_face_auditor: FaceAuditor | None = None
_reaper: OccupancyReaper | None = None
_room_reader: RoomReader | None = None


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global _supervisor, _janitor, _face_auditor, _reaper, _room_reader
    init_ingestion()
    # Legacy guest thumbs (full-person crops) get their face located lazily at
    # review time — wire the perception-backed annotator into the gallery here so
    # gallery.py itself stays free of cv2/model imports (null-build posture).
    gallery.thumb_annotator = annotate_face_in_thumb
    gallery.thumb_assessor = assess_thumb_quality  # review-queue triage ("Clean up")
    _supervisor = Supervisor()
    _supervisor.start()
    _janitor = Janitor(index)
    _janitor.start()
    # Frame-independent occupancy sweep: leaves/expiries
    # confirm on time even when no camera is delivering frames.
    _reaper = OccupancyReaper()
    _reaper.start()
    if cfg.face_audit_interval_s > 0:
        # Gallery audit + smear alarm (face_audit.py): the tripwire that freezes
        # silent folds when two member profiles start reading confusably alike.
        _face_auditor = FaceAuditor(gallery)
        _face_auditor.start()
    if cfg.room_read_url and cfg.room_read_interval_s > 0:
        # Optional background looks (app/roomread.py); off by default, looks are on demand.
        _room_reader = RoomReader()
        _room_reader.start()
    print(f"[vision] up on :{cfg.port} (backend={cfg.backend}/{cfg.face_backend}, "
          f"rec={cfg.rec_mode_default}, ingestion={cfg.ingestion_enabled})", flush=True)
    try:
        yield
    finally:
        if _supervisor:
            _supervisor.stop()
        if _janitor:
            _janitor.stop()
        if _face_auditor:
            _face_auditor.stop()
        if _reaper:
            _reaper.stop()
        if _room_reader:
            _room_reader.stop()


app = FastAPI(title="home-hub vision-service", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"],
)

app.include_router(streams.router)
app.include_router(occupancy.router)
# Footage review (§9.5): list + play back the archived recordings (IP cams only).
app.include_router(recordings.router)
app.include_router(enroll.router)
app.include_router(guests.router)
# ONVIF control seam (CAMERA_ONVIF_CONTROL_PLAN): PTZ + imaging + per-camera summary.
app.include_router(ptz.router)
app.include_router(imaging.router)
app.include_router(camctl.router)
# Privacy mode: per-camera stop-streaming/recording switch (via the hub proxy).
app.include_router(privacy.router)
app.include_router(gpuyield.router)
app.include_router(roomread_routes.router)

# HLS playback (§6/§11.5 alternative delivery) — the recorder writes live.m3u8 here.
os.makedirs(cfg.hls_dir, exist_ok=True)
app.mount("/hls", StaticFiles(directory=cfg.hls_dir), name="hls")


@app.get("/health")
def health():
    from .state import workers
    return {
        "ok": True, "service": "vision-service",
        "backend": cfg.backend, "face_backend": cfg.face_backend,
        "cameras": len(workers), "ingestion": cfg.ingestion_enabled,
        "rec_mode": cfg.rec_mode_default,
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=cfg.port)
