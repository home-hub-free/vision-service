"""A voice names a body.

The cameras see a body and often cannot say whose it is; the house's microphones recognise a member's voice
and cannot say which body spoke. When a room holds exactly one body the cameras cannot place, and exactly one
member was just heard there whom the cameras place nowhere, the body is theirs: it takes the name
(`via: "voice"`), and the body memory learns its look (app/body.py), so the name stays after they stop talking.

Where the voices come from: the listen service tells the hub each time it recognises a member's voice in a room
(POST /voice-presence); this module reads them back (GET /voice-presence, every `cfg.voice_poll_s`). Nothing but
an id, a name, a confidence and a time is read; no audio comes here.

What it never does: name one of two unplaced bodies (it cannot know which spoke), use a voice older than
`cfg.voice_fresh_s`, or outvote a face. A track named by voice is checked against its face once a second, like a
name the body carried, and the face has the last word. How often a face later agreed or disagreed is kept
(`data/voicenames.json`, three counts) and shown by GET /body.
"""
from __future__ import annotations

import json
import os
import threading
import time
import urllib.request
from typing import Dict, List, Optional, Set

from .config import cfg

_lock = threading.Lock()
_heard: Dict[str, List[dict]] = {}     # lowercased zone -> [{id, name, confidence, at}]
_started = False
_counts: Optional[Dict[str, int]] = None


def _poll_loop() -> None:
    while True:
        try:
            req = urllib.request.Request(cfg.hub_url + "/voice-presence",
                                         headers={"X-Hub-Service-Token": cfg.hub_service_token or ""})
            with urllib.request.urlopen(req, timeout=3) as res:
                zones = json.loads(res.read()).get("zones") or {}
            fresh = {str(z).strip().lower(): [{"id": str(p.get("id") or ""), "name": p.get("name") or None,
                                               "confidence": float(p.get("confidence") or 0.0),
                                               "at": float(p.get("heardAt") or 0) / 1000.0}
                                              for p in people if p.get("id")]
                     for z, people in zones.items()}
            with _lock:
                _heard.clear()
                _heard.update(fresh)
        except Exception:  # noqa: BLE001 — the hub away means no voices, never a stalled camera
            with _lock:
                _heard.clear()
        time.sleep(max(0.5, cfg.voice_poll_s))


def ensure_started() -> None:
    global _started
    if _started or not cfg.voice_names:
        return
    _started = True
    threading.Thread(target=_poll_loop, name="voice-heard-poll", daemon=True).start()


def fresh(zone: Optional[str], now: float) -> List[dict]:
    """The members heard in this room within the last `cfg.voice_fresh_s`."""
    with _lock:
        people = list(_heard.get((zone or "").strip().lower(), []))
    return [p for p in people if 0 <= now - p["at"] <= cfg.voice_fresh_s]


def name_for(unplaced_bodies: int, heard_now: List[dict], placed: Set[str]) -> Optional[dict]:
    """The one member a lone unplaced body can be: exactly one body the cameras cannot place, and exactly one
    member heard here whom the cameras place nowhere (`placed`: lowercased ids of everyone a camera names, in
    any room). Any other count is a guess, and gives None."""
    if unplaced_bodies != 1:
        return None
    free = [p for p in heard_now if p["id"].lower() not in placed]
    return free[0] if len(free) == 1 else None


# ── the record: how the names a voice gave stood up to faces ──────────────────
def _load() -> Dict[str, int]:
    global _counts
    if _counts is None:
        try:
            with open(cfg.voice_record_file) as f:
                got = json.load(f)
        except (OSError, ValueError):
            got = {}
        _counts = {k: int(got.get(k, 0)) for k in ("named", "agreed", "disagreed")}
    return _counts


def count(what: str) -> None:
    """One more of: named (a voice named a body), agreed / disagreed (a face then read that body)."""
    with _lock:
        c = _load()
        c[what] = c.get(what, 0) + 1
        try:
            tmp = cfg.voice_record_file + ".tmp"
            with open(tmp, "w") as f:
                json.dump(c, f)
            os.replace(tmp, cfg.voice_record_file)
        except OSError:
            pass


def status() -> dict:
    with _lock:
        return {"on": bool(cfg.voice_names), **_load(),
                "heard_now": {z: len(p) for z, p in _heard.items()}}
