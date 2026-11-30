"""Room reading — the house READS the room, it does not describe it (david's ruling).

The house's own model can see (the live Gemma with its vision file, `cfg.room_read_url`; no second
copy of the model). It is asked ON DEMAND (`look_now`, GET /room/{zone}/look): when Catalina is
deciding something in a room or is asked about it, one frame of that room gets one look and
answers a small reading in the model's own words: what is going on (eight words at most), whether
people are doing it together, and the pace. No clothing, no names, no head count (counts and
names stay with the detector and the face gallery, which are better at them).

Why its own words and not a list of activities: forcing the answer into a fixed list with a
grammar does not work. The model is not shown the list, so the grammar bends whatever it means
into the nearest allowed word (a street photo read "cocinando o limpiando"; asked freely the
same model said "caminan por la calle"). The reader is an LLM; a short true phrase serves it
better than a category chosen by us. Every option the answer may use is in the prompt.

A background look every `cfg.room_read_interval_s` exists but is off by default (0): david's
ruling, no constant looking.

Two ways out, both for Catalina:
- pull: GET /room/{zone}/look (look now), /room/{zone} (the last fresh look), /room/{zone}/history;
- push: a look younger than `cfg.room_read_stale_s` also rides the hub room digest as
  `activity_hint` (the rule table stays the fallback), so readers of the hub's `/state` see it.

Frames go to the local model only and are never stored by this module; the readings are kept
in `data/roomread.db`. A private camera is never read. A voice turn (gpu_yield) pauses the
background looks; an on-demand look is Catalina's own ask and is not paused.
"""
from __future__ import annotations

import base64
import collections
import json
import os
import re
import sqlite3
import threading
import time
import unicodedata
import urllib.request
from typing import Dict, List, Optional, Tuple

from . import gpu_yield
from .config import DATA, cfg

NOBODY = "nadie"
PACES = ["quieto", "normal", "apurado"]
_PACE_WORD = {"quieto": "tranquilo", "apurado": "con prisa"}   # "normal" says nothing
MAX_WORDS = 8

SCHEMA = {"type": "object", "additionalProperties": False,
          "required": ["que_pasa", "juntos", "ritmo"],
          "properties": {"que_pasa": {"type": "string", "maxLength": 70},
                         "juntos": {"type": "boolean"},
                         "ritmo": {"type": "string", "enum": PACES}}}


def prompt_for(zone: str) -> str:
    return (f"Imagen de la cámara de un cuarto de una casa ({zone}). Lee el momento, no lo describas. Responde en JSON con: "
            f"que_pasa: qué están haciendo las personas, en máximo {MAX_WORDS} palabras, sin ropa ni nombres ni cuántas son "
            f"(si no se ve ninguna persona, escribe solo «{NOBODY}»); "
            "juntos: true si están haciendo algo juntas; "
            "ritmo: quieto, normal o apurado.")


Reading = dict  # {ts, zone, que_pasa, juntos, ritmo, people}


# ── pure logic (tested in tests/test_roomread.py) ────────────────────────────────────────
def clean(text: str) -> str:
    """The model's phrase, tidied: one line, no quotes or final period, at most MAX_WORDS words."""
    words = re.sub(r"[\"«»“”]", "", (text or "").replace("\n", " ")).strip().rstrip(".").split()
    return " ".join(words[:MAX_WORDS])


def is_nobody(text: str) -> bool:
    return clean(text).lower() in ("", NOBODY, "ninguna", "ninguna persona", "no hay nadie")


def state_of(readings: List[Reading], now: float, stale_s: float) -> Optional[dict]:
    """The room's state = its last look, if that look saw someone and is not older than `stale_s`."""
    if not readings:
        return None
    r = readings[-1]
    if now - r["ts"] > stale_s or is_nobody(r["que_pasa"]):
        return None
    return {"que_pasa": r["que_pasa"], "juntos": bool(r["juntos"]) and (r.get("people") or 0) >= 2,
            "ritmo": r["ritmo"], "last_look_s": round(now - r["ts"])}


def says(state: Optional[dict]) -> Optional[str]:
    """State -> the one line Catalina reads, e.g. "preparan comida en la estufa, juntos, tranquilo"."""
    if not state:
        return None
    bits = [state["que_pasa"]]
    if state["juntos"]:
        bits.append("juntos")
    if _PACE_WORD.get(state["ritmo"]):
        bits.append(_PACE_WORD[state["ritmo"]])
    return ", ".join(bits)


def plain(text: str) -> Optional[str]:
    """The line as the hub accepts an activity hint: plain unaccented words, 80 chars at most."""
    flat = unicodedata.normalize("NFKD", text or "").encode("ascii", "ignore").decode()
    flat = re.sub(r"\s+", " ", re.sub(r"[^a-zA-Z0-9 ,'-]", " ", flat)).strip()[:80].strip()
    return flat or None


# ── store ────────────────────────────────────────────────────────────────────────────────
class ReadingStore:
    def __init__(self, path: Optional[str] = None) -> None:
        self.path = path or os.getenv("VISION_ROOM_READ_DB", os.path.join(DATA, "roomread.db"))
        self._lock = threading.Lock()
        self._recent: Dict[str, collections.deque] = {}
        self._db: Optional[sqlite3.Connection] = None

    def _conn(self) -> sqlite3.Connection:
        if self._db is None:
            self._db = sqlite3.connect(self.path, check_same_thread=False)
            self._db.execute("create table if not exists looks (ts real, zone text, cam text, "
                             "que_pasa text, juntos integer, ritmo text, people integer, secs real)")
            self._db.execute("create index if not exists looks_zone_ts on looks (zone, ts)")
            self._db.commit()
        return self._db

    def add(self, r: Reading, cam: str = "", secs: float = 0.0) -> None:
        with self._lock:
            self._recent.setdefault(r["zone"], collections.deque(maxlen=50)).append(r)
            try:
                db = self._conn()
                db.execute("insert into looks values (?,?,?,?,?,?,?,?)",
                           (r["ts"], r["zone"], cam, r["que_pasa"], int(bool(r["juntos"])),
                            r["ritmo"], r.get("people") or 0, secs))
                db.execute("delete from looks where ts < ?", (r["ts"] - cfg.room_read_keep_days * 86400,))
                db.commit()
            except sqlite3.Error as e:
                print(f"[vision] room reading not saved: {e}", flush=True)

    def recent(self, zone: str) -> List[Reading]:
        with self._lock:
            return list(self._recent.get(zone, ()))

    def zones(self) -> List[str]:
        with self._lock:
            return sorted(self._recent)

    def since(self, zone: str, ts: float) -> List[Reading]:
        with self._lock:
            try:
                rows = self._conn().execute(
                    "select ts, zone, que_pasa, juntos, ritmo, people from looks "
                    "where zone = ? and ts >= ? order by ts", (zone, ts)).fetchall()
            except sqlite3.Error:
                return []
        return [{"ts": a, "zone": z, "que_pasa": c, "juntos": bool(j), "ritmo": p, "people": n}
                for a, z, c, j, p, n in rows]


store = ReadingStore()


def current(zone: str, now: Optional[float] = None) -> Optional[dict]:
    now = time.time() if now is None else now
    return state_of(store.recent(zone), now, cfg.room_read_stale_s)


def current_hint(zone: str, now: Optional[float] = None) -> Optional[Tuple[str, str]]:
    """What the hub digest carries: the last fresh look as plain words, or None (-> rule table)."""
    if not cfg.room_read_url:
        return None
    line = plain(says(current(zone, now)) or "")
    return (line, "medium") if line else None


# ── the looker ───────────────────────────────────────────────────────────────────────────
def _shrink(jpeg: bytes, width: int = 1280) -> bytes:
    try:
        import cv2
        import numpy as np
        img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        if img is None or img.shape[1] <= width:
            return jpeg
        h = int(img.shape[0] * width / img.shape[1])
        ok, out = cv2.imencode(".jpg", cv2.resize(img, (width, h), interpolation=cv2.INTER_AREA),
                               [cv2.IMWRITE_JPEG_QUALITY, 85])
        return out.tobytes() if ok else jpeg
    except Exception:
        return jpeg


def look(zone: str, jpeg: bytes, timeout: float = 20.0) -> dict:
    """One look: frame -> {que_pasa, juntos, ritmo}. Raises on any failure (caller swallows)."""
    content = [{"type": "image_url", "image_url": {
        "url": "data:image/jpeg;base64," + base64.b64encode(_shrink(jpeg)).decode()}},
        {"type": "text", "text": prompt_for(zone)}]
    req_body = {"messages": [{"role": "user", "content": content}], "max_tokens": 60,
                "temperature": 0, "chat_template_kwargs": {"enable_thinking": False},
                "response_format": {
                    "type": "json_schema", "json_schema": {"name": "lectura", "schema": SCHEMA}}}
    if cfg.room_read_slot >= 0:   # its own place in the model server, so a look never pushes out another caller's instructions
        req_body["id_slot"] = cfg.room_read_slot
    body = json.dumps(req_body).encode()
    req = urllib.request.Request(cfg.room_read_url.rstrip("/") + "/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        out = json.loads(json.load(resp)["choices"][0]["message"]["content"])
    if out.get("ritmo") not in PACES or not isinstance(out.get("que_pasa"), str):
        raise ValueError("reading outside the schema")
    return {"que_pasa": NOBODY if is_nobody(out["que_pasa"]) else clean(out["que_pasa"]),
            "juntos": bool(out.get("juntos")), "ritmo": out["ritmo"]}


def _look_through(w, zone: str, now: float, timeout: float) -> str:
    """Try one look through camera worker `w`; returns why it did or did not happen."""
    from .state import tracker
    if w.is_private():
        return "private"
    people = (tracker.snapshot(zone, now) or {}).get(zone) or []
    live = [p for p in people if not p.get("pending_left")]
    jpeg = w.latest_raw
    if not jpeg:
        return "no frame"
    if not live:
        return "nobody seen"
    t = time.time()
    try:
        r = look(zone, jpeg, timeout=timeout)
    except Exception as e:
        return f"look failed ({e.__class__.__name__})"
    store.add({"ts": now, "zone": zone, "people": len(live), **r}, cam=w.cam.id,
              secs=round(time.time() - t, 2))
    return "looked"


_look_lock = threading.Lock()


def look_now(zone: str, now: Optional[float] = None, reuse_s: float = 15.0) -> dict:
    """On demand: look at `zone` through its camera and return {"now": state|None, "looked": bool,
    "why": ...}. A look younger than `reuse_s` is reused (two askers in the same moment cost one
    look). No look when reading is off, no usable camera covers the room, it is private, or
    nobody is seen."""
    from .state import workers
    now = time.time() if now is None else now
    why = "off"
    if cfg.room_read_url:
        why = "no camera"
        with _look_lock:
            last = store.recent(zone)
            if last and now - last[-1]["ts"] <= reuse_s:
                why = "recent look"
            else:
                for w in list(workers.values()):
                    if w.cam.zone == zone and w.cam.context_capable:
                        why = _look_through(w, zone, now, timeout=6.0)
                        if why == "looked":
                            break
    state = current(zone, now)
    return {"zone": zone, "looked": why == "looked", "why": why,
            "now": {**state, "says": says(state)} if state else None}


class RoomReader(threading.Thread):
    """Optional background looks (off unless cfg.room_read_interval_s > 0): any occupied room
    whose last look is older than the interval gets one look."""

    def __init__(self) -> None:
        super().__init__(name="room-reader", daemon=True)
        self._stop_evt = threading.Event()
        self._last_err = 0.0

    def stop(self) -> None:
        self._stop_evt.set()

    def run(self) -> None:
        print(f"[vision] room reader on (every {cfg.room_read_interval_s:.0f}s per occupied room, "
              f"eyes at {cfg.room_read_url})", flush=True)
        while not self._stop_evt.wait(3.0):
            try:
                self._tick(time.time())
            except Exception as e:  # never die: perception must not depend on the eyes
                if time.time() - self._last_err > 300:
                    self._last_err = time.time()
                    print(f"[vision] room reader: {e.__class__.__name__}: {e}", flush=True)

    def _tick(self, now: float) -> None:
        from .state import workers
        if gpu_yield.active():
            return
        for w in list(workers.values()):
            zone = w.cam.zone
            if not zone or zone == "_" or not w.cam.context_capable:
                continue
            last = store.recent(zone)
            if last and now - last[-1]["ts"] < cfg.room_read_interval_s:
                continue
            with _look_lock:
                _look_through(w, zone, now, timeout=20.0)
