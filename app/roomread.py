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

A look also names the activity, one word from a short list (`KINDS`, every option written in the
prompt). One look's word is weak: read again a minute later it is the same 6 times in 10 (36 of
60 pairs of kitchen frames, 2026-12-16). A STAY is what holds: the looks of an occupied stretch
are cut into ten-minute blocks and a block takes the activity most of its looks name (`stays_of`).
Measured the same day on 30 blocks: 23 had a clear majority, and where both halves of a block
had one they agreed 22 times of 22. A block with no clear majority keeps who, where and when,
with no activity. Stays are what the pattern finder and Catalina read (GET /stays).

A background look every `cfg.room_read_interval_s` per occupied room feeds the stays (david,
2026-12-16: a reading a minute while a room has people; 0 turns it off and leaves looks on demand).

Two ways out, both for Catalina:
- pull: GET /room/{zone}/look (look now), /room/{zone} (the last fresh look), /room/{zone}/history,
  GET /stays (who was where doing what, from when to when);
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
# The activities a look may name. They exclude each other on purpose: with «cuidando al bebé» and
# «conviviendo» in the list the word held a minute later in 24 of 60 pairs (both are true while
# cooking), with «de paso» in 35 of 60 (a frame cannot tell passing from standing; the tracker can).
# Measured on the kitchen only: the other rooms have no camera yet.
KINDS = ["cocinando", "comiendo", "limpiando", "trabajando", "descansando", "otra"]
OTHER = "otra"

SCHEMA = {"type": "object", "additionalProperties": False,
          "required": ["que_pasa", "actividad", "juntos", "ritmo"],
          "properties": {"que_pasa": {"type": "string", "maxLength": 70},
                         "actividad": {"type": "string", "enum": KINDS + [NOBODY]},
                         "juntos": {"type": "boolean"},
                         "ritmo": {"type": "string", "enum": PACES}}}


def prompt_for(zone: str) -> str:
    return (f"Imagen de la cámara de un cuarto de una casa ({zone}). Lee el momento, no lo describas. Responde en JSON con: "
            f"que_pasa: qué están haciendo las personas, en máximo {MAX_WORDS} palabras, sin ropa ni nombres ni cuántas son "
            f"(si no se ve ninguna persona, escribe solo «{NOBODY}»); "
            f"actividad: la que mejor nombra lo que hacen: {', '.join(KINDS[:-1])} u {KINDS[-1]} "
            f"(si no se ve ninguna persona: {NOBODY}); "
            "juntos: true si están haciendo algo juntas; "
            "ritmo: quieto, normal o apurado.")


Reading = dict  # {ts, zone, que_pasa, juntos, ritmo, people, kind, who, others}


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


def _block_kind(looks: List[Reading], min_looks: int, share: float) -> Optional[str]:
    """The activity most of a block's looks name, when it is a clear majority: at least `min_looks`
    looks and `share` of the block. «otra» never wins: it is the model saying none of the list."""
    votes = collections.Counter(r.get("kind") for r in looks if r.get("kind") and r["kind"] != OTHER)
    if not votes:
        return None
    kind, n = votes.most_common(1)[0]
    return kind if n >= min_looks and n >= share * len(looks) else None


def stays_of(looks: List[Reading], gap_s: float = 180.0, block_s: float = 600.0,
             min_looks: int = 3, share: float = 0.6) -> List[dict]:
    """Looks -> stays, oldest first: {zone, kind|None, from, to, who, others, looks, says}.
    A room's looks that follow each other within `gap_s` are one stretch of the room in use; a
    stretch is cut into blocks of `block_s`; a block's activity is its looks' clear majority
    (`_block_kind`); neighbouring blocks with the same activity are one stay. `who` = the members
    the cameras named in it, `others` = the most people it saw at once that had no name, `says` =
    the model's own words from a look that named the stay's activity (its middle one)."""
    by_zone: Dict[str, List[Reading]] = {}
    for r in sorted(looks, key=lambda r: r["ts"]):
        if not is_nobody(r["que_pasa"]):
            by_zone.setdefault(r["zone"], []).append(r)
    out: List[dict] = []
    for zone, rs in by_zone.items():
        stretch: List[Reading] = []
        for r in rs + [None]:
            if r is not None and (not stretch or r["ts"] - stretch[-1]["ts"] <= gap_s):
                stretch.append(r)
                continue
            blocks: List[List[Reading]] = []
            for x in stretch:
                if blocks and x["ts"] - blocks[-1][0]["ts"] < block_s:
                    blocks[-1].append(x)
                else:
                    blocks.append([x])
            stays: List[Tuple[Optional[str], List[Reading]]] = []
            for b in blocks:
                kind = _block_kind(b, min_looks, share)
                if stays and stays[-1][0] == kind:
                    stays[-1][1].extend(b)
                else:
                    stays.append((kind, list(b)))
            for kind, ls in stays:
                named = [x for x in ls if x.get("kind") == kind] if kind else ls
                out.append({"zone": zone, "kind": kind, "from": ls[0]["ts"], "to": ls[-1]["ts"],
                            "who": sorted({u for x in ls for u in (x.get("who") or [])}),
                            "others": max((x.get("others") or 0) for x in ls), "looks": len(ls),
                            "says": named[len(named) // 2]["que_pasa"]})
            stretch = [r] if r is not None else []
    return sorted(out, key=lambda s: s["from"])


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
            have = {row[1] for row in self._db.execute("pragma table_info(looks)")}
            for col, decl in (("kind", "text"), ("who", "text"), ("others", "integer")):
                if col not in have:   # what a stay is built from: the activity named, the members seen, the unnamed
                    self._db.execute(f"alter table looks add column {col} {decl}")
            self._db.commit()
        return self._db

    def add(self, r: Reading, cam: str = "", secs: float = 0.0) -> None:
        with self._lock:
            self._recent.setdefault(r["zone"], collections.deque(maxlen=50)).append(r)
            try:
                db = self._conn()
                db.execute("insert into looks (ts, zone, cam, que_pasa, juntos, ritmo, people, secs, kind, who, others) "
                           "values (?,?,?,?,?,?,?,?,?,?,?)",
                           (r["ts"], r["zone"], cam, r["que_pasa"], int(bool(r["juntos"])),
                            r["ritmo"], r.get("people") or 0, secs, r.get("kind"),
                            json.dumps(r.get("who") or []), r.get("others") or 0))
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

    def since(self, zone: Optional[str], ts: float, until: Optional[float] = None) -> List[Reading]:
        """The looks kept from `ts` on (to `until`), oldest first; `zone` None = every room."""
        with self._lock:
            try:
                rows = self._conn().execute(
                    "select ts, zone, que_pasa, juntos, ritmo, people, kind, who, others from looks "
                    "where (? is null or zone = ?) and ts >= ? and ts <= ? order by ts",
                    (zone, zone, ts, until if until is not None else 1e12)).fetchall()
            except sqlite3.Error:
                return []
        return [{"ts": a, "zone": z, "que_pasa": c, "juntos": bool(j), "ritmo": p, "people": n,
                 "kind": k, "who": json.loads(w) if w else [], "others": o or 0}
                for a, z, c, j, p, n, k, w, o in rows]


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
    nobody = is_nobody(out["que_pasa"])
    kind = out.get("actividad")
    return {"que_pasa": NOBODY if nobody else clean(out["que_pasa"]),
            "juntos": bool(out.get("juntos")), "ritmo": out["ritmo"],
            "kind": None if nobody or kind not in KINDS else kind}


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
    who = sorted({str(p["id"]) for p in live if p.get("class") == "household" and p.get("id")})
    store.add({"ts": now, "zone": zone, "people": len(live), "who": who,
               "others": len(live) - len(who), **r}, cam=w.cam.id, secs=round(time.time() - t, 2))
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
    """The background looks the stays are built from (cfg.room_read_interval_s; 0 = none): any
    occupied room whose last look is older than the interval gets one look."""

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
