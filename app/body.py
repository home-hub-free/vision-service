"""The body carries the name.

A face names a person only while the camera can read it, and most of the time it cannot: they have their
back to it, they are far, they look down. So when a face does name someone, the house also keeps the look
of their body (clothes, build, as a vector from a small network), and for the rest of the day a body with
that look and no readable face keeps the name.

What it never does:
  - It never names on its own word. Every time a face names a body, the house first writes down what the
    look alone would have said (`BodyMemory.confirm`). The carry names nobody until that record shows it
    right `cfg.body_bar` of the times it would have named, and it goes quiet again if the record drops.
    The record is numbers only (`data/bodyproof.json`): a score, a lead, right or wrong.
  - It never keeps a look past the day (the day turns at 04:00), nor on disk: looks live in memory only.
  - It never outvotes a face. A face that disagrees wins, and takes that look out of the memory.
  - It never learns from itself: only a name a face gave teaches a look.

A change of clothes matches nothing remembered, so the person is "someone" until a face names them again;
from then on both looks are theirs for the day. A body close to two people is nobody's.
"""
from __future__ import annotations

import json
import os
import threading
import time
from typing import Dict, List, Optional, Tuple

from .config import cfg
from .occupancy import Identity

try:
    import numpy as np
except ImportError:  # the null build has no numpy, and no body engine to feed this
    np = None

# The scores tried, lowest first, when looking for the one from which the record holds.
FLOORS = [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90]
ALONE = 9.0     # the lead of a best that has no second (one person remembered)
DAY_TURNS_H = 4


def _day(ts: float) -> str:
    return time.strftime("%Y-%m-%d", time.localtime(ts - DAY_TURNS_H * 3600))


def floor_of(checks: List[dict], margin: float, bar: float, least: int) -> Optional[float]:
    """The lowest score from which the record holds: at least `least` bodies would have been named, and
    `bar` of them rightly. None when there is no such score, and then the carry names nobody."""
    led = [c for c in checks if c["m"] >= margin]
    for floor in FLOORS:
        named = [c for c in led if c["s"] >= floor]
        if len(named) >= least and sum(1 for c in named if c["ok"]) >= bar * len(named):
            return floor
    return None


class BodyMemory:
    """The looks of the people a face named today, and the record of how right the looks have been."""

    def __init__(self, proof_file: Optional[str] = None) -> None:
        self._lock = threading.Lock()
        self._file = proof_file
        self._day: Optional[str] = None
        self._looks: Dict[str, List[Tuple[float, object]]] = {}     # person id -> [(when, look)]
        self._who: Dict[str, Tuple[Optional[str], str]] = {}        # person id -> (name, class)
        self._checked: Dict[str, float] = {}                        # person id -> when last checked
        self._checks: List[dict] = self._read()
        self._floor = self._settle()

    # ── the record ────────────────────────────────────────────────────────────
    def _read(self) -> List[dict]:
        try:
            with open(self._file) as f:
                return [c for c in json.load(f) if {"t", "s", "m", "ok"} <= set(c)][-cfg.body_proof_n:]
        except (OSError, TypeError, ValueError):
            return []

    def _write(self) -> None:
        if not self._file:
            return
        try:
            tmp = self._file + ".tmp"
            with open(tmp, "w") as f:
                json.dump(self._checks, f)
            os.replace(tmp, self._file)
        except OSError as e:
            print(f"[vision] body record not written: {e!r}", flush=True)

    def _settle(self) -> Optional[float]:
        return floor_of(self._checks, cfg.body_margin, cfg.body_bar, cfg.body_proof_min)

    # ── the looks ─────────────────────────────────────────────────────────────
    def _turn(self, now: float) -> None:
        day = _day(now)
        if day != self._day:
            self._day, self._looks, self._who = day, {}, {}

    def _best(self, look, before: Optional[float] = None) -> Tuple[Optional[str], float, float]:
        """Whose look this is closest to: (person id, score, lead over the next person). A person's score
        is the mean of their three closest looks; `before` counts only looks older than that moment."""
        scores = []
        for pid, looks in self._looks.items():
            near = sorted((float(np.dot(look, v)) for ts, v in looks if before is None or ts <= before),
                          reverse=True)[:3]
            if near:
                scores.append((sum(near) / len(near), pid))
        if not scores:
            return None, 0.0, 0.0
        scores.sort(reverse=True)
        lead = scores[0][0] - scores[1][0] if len(scores) > 1 else ALONE
        return scores[0][1], scores[0][0], lead

    def _keep(self, ident: Identity, look, now: float) -> None:
        looks = self._looks.setdefault(ident.id, [])
        self._who[ident.id] = (ident.name, ident.cls)
        if any(float(np.dot(look, v)) >= cfg.body_same for _, v in looks):
            return  # a look already kept
        looks.append((now, look))
        del looks[:-cfg.body_keep]

    # ── what the camera calls ─────────────────────────────────────────────────
    def confirm(self, ident: Identity, look, now: float) -> None:
        """A face named this body on this frame. Write down what the look alone would have said, from what
        was remembered `cfg.body_proof_gap_s` ago (a look learned a second ago proves nothing), then learn
        the look. One check a person in that same span: a face is read every few seconds while someone
        stands at the counter, and one long stay must not fill the record with the same easy answer."""
        if not ident.id:
            return
        with self._lock:
            self._turn(now)
            said, score, lead = self._best(look, before=now - cfg.body_proof_gap_s)
            if said is not None and now - self._checked.get(ident.id, 0.0) >= cfg.body_proof_gap_s:
                self._checked[ident.id] = now
                self._checks.append({"t": round(now), "s": round(score, 4), "m": round(lead, 4),
                                     "ok": said == ident.id})
                del self._checks[:-cfg.body_proof_n]
                floor = self._settle()
                if floor != self._floor:
                    print(f"[vision] body carry: {'names from a score of %.2f' % floor if floor else 'names nobody'}"
                          f" ({len(self._checks)} checks)", flush=True)
                    self._floor = floor
                self._write()
            self._keep(ident, look, now)

    def learn(self, ident: Identity, look, now: float) -> None:
        """The same body a face named, followed by the tracker: one more of its looks (its back, its side)."""
        if not ident.id:
            return
        with self._lock:
            self._turn(now)
            self._keep(ident, look, now)

    def name(self, look, now: float) -> Optional[Identity]:
        """Whose body this is, or None: nobody remembered looks like it, two people do, or the record does
        not yet allow the carry to name."""
        with self._lock:
            self._turn(now)
            if self._floor is None:
                return None
            pid, score, lead = self._best(look)
            if pid is None or score < self._floor or lead < cfg.body_margin:
                return None
            pname, cls = self._who[pid]
            # Never as sure as a face (a face match starts at 0.7): when a face and a body give two tracks
            # one name, the face's stays, and a face read always replaces a carried name.
            return Identity(id=pid, name=pname, cls=cls, confidence=round(min(0.65, 0.4 + 0.25 * score), 3),
                            via="body")

    def forget(self, person_id: Optional[str], look) -> int:
        """A face said this body is not that person: take the looks that said so out of their memory."""
        with self._lock:
            looks = self._looks.get(person_id) or []
            floor = self._floor or FLOORS[0]
            kept = [(ts, v) for ts, v in looks if float(np.dot(look, v)) < floor]
            gone = len(looks) - len(kept)
            if gone:
                self._looks[person_id] = kept
            return gone

    def status(self) -> dict:
        with self._lock:
            led = [c for c in self._checks if c["m"] >= cfg.body_margin]
            named = [c for c in led if self._floor is not None and c["s"] >= self._floor]
            return {"floor": self._floor, "checks": len(self._checks),
                    "named": len(named), "right": sum(1 for c in named if c["ok"]),
                    "bar": cfg.body_bar, "least": cfg.body_proof_min,
                    "remembered": {pid: len(v) for pid, v in self._looks.items()}}


# ── the network that reads a look ─────────────────────────────────────────────
def usable(bbox) -> bool:
    """A box whose look is worth reading: tall enough, and not a sliver."""
    x1, y1, x2, y2 = bbox
    return (y2 - y1) >= cfg.body_min_px and (x2 - x1) >= cfg.body_min_px / 3


class NullBodyEngine:
    backend = "null"

    def looks(self, frame, boxes) -> list:
        return [None] * len(boxes)


class _OsnetBody:
    """OSNet-AIN x1.0 with the MSMT17 weights (17 MB): a body crop in, a 512-number look out. The weights are
    the ones published by the network's authors (https://huggingface.co/kaiyangzhou/osnet); the file is not
    in the repo."""
    backend = "osnet"
    _MEAN = (0.485, 0.456, 0.406)
    _STD = (0.229, 0.224, 0.225)

    def __init__(self) -> None:
        import torch
        from .vendor.osnet_ain import osnet_ain_x1_0
        self._torch = torch
        model = osnet_ain_x1_0(num_classes=1000)
        saved = torch.load(cfg.body_model, map_location="cpu", weights_only=True)
        saved = {k.replace("module.", ""): v for k, v in saved.get("state_dict", saved).items()}
        own = model.state_dict()
        fits = {k: v for k, v in saved.items() if k in own and own[k].shape == v.shape}
        # Everything but the two weights of the training head (which names the training set's people).
        missing = [k for k in own if k not in fits and not k.startswith("classifier.")]
        if missing:
            raise RuntimeError(f"{len(missing)} layers of the body network have no weights in {cfg.body_model}")
        model.load_state_dict(fits, strict=False)
        self.device = os.getenv("VISION_DEVICE", "cpu")
        self._model = model.eval().to(self.device)
        self._mean = torch.tensor(self._MEAN, device=self.device).view(1, 3, 1, 1)
        self._std = torch.tensor(self._STD, device=self.device).view(1, 3, 1, 1)
        self._lock = threading.Lock()  # one network for every camera
        with torch.no_grad():  # the first pass compiles the network on the card: pay it here, not on a frame
            self._model(torch.zeros(2, 3, 256, 128, device=self.device))
        print(f"[vision] body carry on ({cfg.body_model.rsplit('/', 1)[-1]} on {self.device})", flush=True)

    def looks(self, frame, boxes) -> list:
        import cv2
        torch = self._torch
        h, w = frame.shape[:2]
        crops, at = [], []
        for i, (x1, y1, x2, y2) in enumerate(boxes):
            x1, y1, x2, y2 = max(0, int(x1)), max(0, int(y1)), min(w, int(x2)), min(h, int(y2))
            if x2 - x1 < 8 or y2 - y1 < 8:
                continue
            crops.append(cv2.cvtColor(cv2.resize(frame[y1:y2, x1:x2], (128, 256)), cv2.COLOR_BGR2RGB))
            at.append(i)
        out: list = [None] * len(boxes)
        with self._lock, torch.no_grad():
            for i, crop in zip(at, crops):
                x = torch.from_numpy(crop).to(self.device).permute(2, 0, 1).float().unsqueeze(0) / 255.0
                x = (x - self._mean) / self._std
                # The look and its mirror, always as one batch of two: the card compiles one input
                # shape once, and no frame waits on a new one.
                f = self._model(torch.cat([x, torch.flip(x, dims=[3])])).sum(0, keepdim=True)
                out[i] = torch.nn.functional.normalize(f, dim=1)[0].cpu().numpy()
        return out


_engine = None
_engine_lock = threading.Lock()


def engine():
    """The one body network of the service (null when off, or when it cannot be loaded)."""
    global _engine
    with _engine_lock:
        if _engine is None:
            _engine = NullBodyEngine()
            if cfg.body_backend == "osnet":
                try:
                    _engine = _OsnetBody()
                except Exception as e:  # noqa: BLE001 — never crash the box on a model issue
                    print(f"[vision] body carry unavailable ({e}); off", flush=True)
        return _engine
