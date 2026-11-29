"""Room reading routes — what is going on in a room (app/roomread.py).

GET /room                              every room with a fresh look: its state
GET /room/{zone}                       one room's last fresh look (null when nobody / none)
GET /room/{zone}/look                  look NOW, on demand (one frame to the local model, ~1.5 s),
                                       then the state; the way Catalina asks (nlu/listen room_look)
GET /room/{zone}/history?minutes=120   the looks taken in that time, oldest first

LAN-internal reads for Catalina (the same posture as /occupancy). Words only: no frames, no names.
"""
from __future__ import annotations

import time

from fastapi import APIRouter, Query

from .. import roomread
from ..config import cfg

router = APIRouter()


def _state(zone: str, now: float):
    s = roomread.current(zone, now)
    return {**s, "says": roomread.says(s)} if s else None


@router.get("/room")
def rooms():
    now = time.time()
    return {"enabled": bool(cfg.room_read_url),
            "rooms": {z: s for z in roomread.store.zones() if (s := _state(z, now))}}


@router.get("/room/{zone}")
def room(zone: str):
    return {"zone": zone, "now": _state(zone, time.time())}


@router.get("/room/{zone}/look")
def look(zone: str):
    return roomread.look_now(zone)


@router.get("/room/{zone}/history")
def history(zone: str, minutes: int = Query(default=120, ge=5, le=7 * 24 * 60)):
    looks = roomread.store.since(zone, time.time() - minutes * 60)
    return {"zone": zone, "minutes": minutes, "looks": [
        {"at": time.strftime("%H:%M", time.localtime(r["ts"])), "ts": r["ts"],
         "says": roomread.says(roomread.state_of([r], r["ts"], 1)), "people": r["people"]}
        for r in looks if not roomread.is_nobody(r["que_pasa"])]}
