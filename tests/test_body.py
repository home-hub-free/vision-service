"""The body carries the name (app/body.py): what the memory keeps, when it names, and the proof it owes first."""
import json
import math
import time

import numpy as np

from app import camera as cam_mod
from app.body import BodyMemory, floor_of
from app.camera import CameraWorker
from app.config import cfg
from app.hub_client import Camera
from app.occupancy import Identity, UNKNOWN, _better
from app.perception import DetectedTrack

NOW = time.mktime((2026, 12, 16, 12, 0, 0, 0, 0, -1))
ANA = Identity(id="ana", name="Ana", cls="household", confidence=0.9)
DAVID = Identity(id="david", name="David", cls="household", confidence=0.9)


def look(*parts):
    """A unit vector: `parts` are its first coordinates (looks that share them are alike)."""
    v = np.zeros(16, dtype=np.float32)
    v[:len(parts)] = parts
    return v / np.linalg.norm(v)


RED, BLUE, GREEN = look(1, 0, 0), look(0, 1, 0), look(0, 0, 1)
NEAR_RED = look(1, 0.2, 0)        # 0.98 with RED
BETWEEN = look(1, 1, 0)           # 0.71 with RED and with BLUE


def proven(tmp_path, checks=None):
    """A memory whose record already allows it to name (from a score of 0.5)."""
    f = tmp_path / "proof.json"
    f.write_text(json.dumps(checks if checks is not None else
                            [{"t": 1, "s": 0.8, "m": 0.3, "ok": True}] * cfg.body_proof_min))
    return BodyMemory(str(f))


def test_a_body_a_face_named_keeps_the_name_when_the_face_is_gone(tmp_path):
    m = proven(tmp_path)
    m.confirm(ANA, RED, NOW)
    got = m.name(NEAR_RED, NOW + 60)
    assert (got.id, got.name, got.cls, got.via) == ("ana", "Ana", "household", "body")
    assert got.confidence < 0.7          # never as sure as a face
    assert m.name(GREEN, NOW + 60) is None      # a look nobody has


def test_a_body_close_to_two_people_is_nobodys(tmp_path):
    m = proven(tmp_path)
    m.confirm(ANA, RED, NOW)
    m.confirm(DAVID, BLUE, NOW)
    assert m.name(BETWEEN, NOW + 60) is None
    assert m.name(NEAR_RED, NOW + 60).id == "ana"


def test_a_change_of_clothes_is_someone_until_a_face_names_them_again_then_both_looks_are_theirs(tmp_path):
    m = proven(tmp_path)
    m.confirm(ANA, RED, NOW)
    assert m.name(GREEN, NOW + 3600) is None
    m.confirm(ANA, GREEN, NOW + 3700)
    assert m.name(GREEN, NOW + 3800).id == "ana"
    assert m.name(RED, NOW + 3800).id == "ana"


def test_a_face_that_disagrees_takes_that_look_out_of_the_memory(tmp_path):
    m = proven(tmp_path)
    m.confirm(ANA, RED, NOW)
    m.confirm(ANA, GREEN, NOW)
    assert m.forget("ana", NEAR_RED) == 1        # David put on what Ana wore
    assert m.name(RED, NOW + 60) is None
    assert m.name(GREEN, NOW + 60).id == "ana"   # her other look stays


def test_the_memory_lasts_the_day_and_the_day_turns_at_four(tmp_path):
    m = proven(tmp_path)
    m.confirm(ANA, RED, NOW)
    assert m.name(RED, NOW + 10 * 3600).id == "ana"       # 22:00
    assert m.name(RED, NOW + 17 * 3600) is None           # 05:00 the next morning


def test_the_same_look_many_times_is_kept_once(tmp_path):
    m = proven(tmp_path)
    for i in range(20):
        m.learn(ANA, RED, NOW + i)
    assert m.status()["remembered"] == {"ana": 1}


def test_it_names_nobody_until_its_record_against_faces_holds(tmp_path):
    m = BodyMemory(str(tmp_path / "proof.json"))
    m.confirm(ANA, RED, NOW)
    assert m.name(RED, NOW + 60) is None and m.status()["floor"] is None
    # Each later face read of Ana is a check against what was remembered five minutes before.
    for i in range(1, cfg.body_proof_min):
        m.confirm(ANA, RED, NOW + 400 * i)
        assert m.name(RED, NOW + 400 * i) is None
    m.confirm(ANA, RED, NOW + 400 * cfg.body_proof_min)
    assert m.status()["floor"] == 0.5 and m.status()["checks"] == cfg.body_proof_min
    assert m.name(RED, NOW + 400 * cfg.body_proof_min).id == "ana"
    # The record is numbers only, and it is read back after a restart.
    kept = json.loads((tmp_path / "proof.json").read_text())
    assert set(kept[0]) == {"t", "s", "m", "ok"}
    assert BodyMemory(str(tmp_path / "proof.json")).status()["floor"] == 0.5


def test_a_look_learned_a_moment_ago_is_no_proof(tmp_path):
    m = BodyMemory(str(tmp_path / "proof.json"))
    for i in range(100):
        m.confirm(ANA, RED, NOW + i)       # one stay, a face read every second
    assert m.status()["checks"] == 0


def test_one_long_stay_is_one_check_every_five_minutes_not_one_a_face_reading(tmp_path):
    m = BodyMemory(str(tmp_path / "proof.json"))
    m.confirm(ANA, RED, NOW)
    for i in range(400, 1300, 20):        # fifteen minutes at the counter, her face read every 20 s
        m.confirm(ANA, RED, NOW + i)
    assert m.status()["checks"] == 3
    m.confirm(DAVID, NEAR_RED, NOW + 1300)     # another person is their own check
    assert m.status()["checks"] == 4


def test_a_body_given_the_other_persons_name_counts_against_the_record(tmp_path):
    """Only Ana was seen today; a face then names David on a body that looks like hers."""
    m = BodyMemory(str(tmp_path / "proof.json"))
    m.confirm(ANA, RED, NOW)
    m.confirm(DAVID, NEAR_RED, NOW + 400)
    assert json.loads((tmp_path / "proof.json").read_text())[0]["ok"] is False


def test_the_floor_is_the_lowest_score_from_which_the_record_holds():
    right = [{"t": 1, "s": 0.85, "m": 0.3, "ok": True}] * 40
    wrong_low = [{"t": 1, "s": 0.62, "m": 0.3, "ok": False}] * 10
    assert floor_of(right, 0.1, 0.95, 40) == 0.5
    assert floor_of(right + wrong_low, 0.1, 0.95, 40) == 0.65      # above the wrong ones
    assert floor_of(right[:39], 0.1, 0.95, 40) is None             # too few to say
    assert floor_of([{"t": 1, "s": 0.85, "m": 0.3, "ok": i % 5 > 0} for i in range(60)], 0.1, 0.95, 40) is None
    assert floor_of([dict(c, m=0.05) for c in right], 0.1, 0.95, 40) is None   # no lead, no name


def test_the_carry_goes_quiet_again_when_the_record_drops(tmp_path):
    m = proven(tmp_path)
    m.confirm(ANA, RED, NOW)
    assert m.name(RED, NOW + 60).id == "ana"
    for i in range(1, 6):
        m.confirm(DAVID, NEAR_RED, NOW + 400 * i)      # five bodies it would have named wrongly
        m.forget("david", RED)                         # (keep the day's memory Ana's alone)
        m._looks.pop("david", None)
    assert m.status()["floor"] is None
    assert m.name(RED, NOW + 3000) is None


def test_someone_the_house_can_place_is_kept_over_someone_it_cannot():
    often_seen = Identity(id="guest:7", name=None, cls="guest", confidence=0.6, passing=True)
    carried = Identity(id="ana", name="Ana", cls="household", confidence=0.58, via="body")
    assert _better(often_seen, carried) is carried
    assert _better(carried, often_seen) is carried
    assert _better(carried, ANA) is ANA                # and a face over the body


# ── the camera worker ─────────────────────────────────────────────────────────
class _FakeBody:
    backend = "fake"

    def __init__(self, by_track):
        self.by_track = by_track
        self.asked = []

    def looks(self, frame, boxes):
        self.asked.append(list(boxes))
        return [self.by_track.get(tuple(b)) for b in boxes]


class _Gallery:
    def __init__(self, resolves=None, rechecks=None):
        self.resolves, self.rechecks = resolves or {}, rechecks or {}

    def resolve(self, emb, thumb=None, thumb_box=None):
        return self.resolves.get(emb, UNKNOWN)

    def recheck(self, emb):
        return self.rechecks.get(emb)

    def default_label(self, guest_id):
        return "Person 1"


class _Tracker:
    def __init__(self):
        self.seen = []

    def update(self, cam_id, zone, observations, now, zone_occupied=None):
        self.seen.append({o.track_id: o.identity for o in observations})
        return []

    def snapshot(self, zone=None, now=None):
        return {}


class _Detector:
    backend = "fake"

    def __init__(self):
        self.tracks = []

    def detect_and_track(self, frame):
        return self.tracks


BOX_A, BOX_B = (10, 10, 110, 310), (400, 10, 500, 310)


def _wire(monkeypatch, tmp_path, gallery, body_looks, record=None):
    w = CameraWorker(Camera({"id": "t", "zone": "z", "ip": "1.2.3.4", "stream": {"port": 81, "path": "/s"}}))
    monkeypatch.setattr(Camera, "context_capable", property(lambda self: True))   # a room camera, not a desk one
    w.detector, w.body = _Detector(), _FakeBody(body_looks)
    tr, mem = _Tracker(), (proven(tmp_path) if record is None else record)
    embeds = {}
    monkeypatch.setattr(cam_mod, "decode_jpeg", lambda jpeg: np.zeros((480, 640, 3), dtype=np.uint8))
    monkeypatch.setattr(cam_mod, "gallery", gallery)
    monkeypatch.setattr(cam_mod, "tracker", tr)
    monkeypatch.setattr(cam_mod, "bodies", mem)
    monkeypatch.setattr(cam_mod, "draw_overlay", lambda *a, **k: b"")
    monkeypatch.setattr(cam_mod, "crop_jpeg", lambda *a, **k: b"")
    monkeypatch.setattr(w, "_embed_tracks", lambda frame, trks, need: {t: (e, b"", None) for t, e in embeds.items() if t in need})
    return w, tr, mem, embeds


def test_a_track_with_no_readable_face_gets_the_name_its_body_carries(monkeypatch, tmp_path):
    g = _Gallery(resolves={"ana-face": ANA})
    w, tr, mem, embeds = _wire(monkeypatch, tmp_path, g, {BOX_A: RED, BOX_B: NEAR_RED})
    # 12:00, Ana comes in facing the camera: named by her face, and her look is learned.
    w.detector.tracks, embeds["1"] = [DetectedTrack(track_id="1", bbox=BOX_A)], "ana-face"
    w._run_pipeline(b"", NOW)
    assert tr.seen[-1]["1"].via == "face" and mem.status()["remembered"] == {"ana": 1}
    # 12:30, a new track with its back to the camera: no face, the same look.
    w.detector.tracks = [DetectedTrack(track_id="2", bbox=BOX_B)]
    embeds.clear()
    w._run_pipeline(b"", NOW + 1800)
    got = tr.seen[-1]["2"]
    assert (got.id, got.via, got.placed) == ("ana", "body", True)


def test_the_face_has_the_last_word_over_a_name_the_body_carried(monkeypatch, tmp_path):
    g = _Gallery(resolves={"ana-face": ANA}, rechecks={"david-face": DAVID})
    w, tr, mem, embeds = _wire(monkeypatch, tmp_path, g, {BOX_A: RED, BOX_B: NEAR_RED})
    w.detector.tracks, embeds["1"] = [DetectedTrack(track_id="1", bbox=BOX_A)], "ana-face"
    w._run_pipeline(b"", NOW)
    w.detector.tracks = [DetectedTrack(track_id="2", bbox=BOX_B)]
    embeds.clear()
    w._run_pipeline(b"", NOW + 1800)
    assert tr.seen[-1]["2"].id == "ana"
    # He turns round two seconds later: the face says David.
    embeds["2"] = "david-face"
    w._run_pipeline(b"", NOW + 1802)
    got = tr.seen[-1]["2"]
    assert (got.id, got.via) == ("david", "face")
    assert mem.status()["remembered"] == {"ana": 0, "david": 1}      # that look is no longer Ana's


def test_a_body_is_not_read_while_its_box_crosses_anothers_nor_when_the_carry_is_off(monkeypatch, tmp_path):
    w, tr, mem, embeds = _wire(monkeypatch, tmp_path, _Gallery(), {})
    w.detector.tracks = [DetectedTrack(track_id="1", bbox=(10, 10, 210, 310)),
                         DetectedTrack(track_id="2", bbox=(60, 10, 260, 310))]
    w._run_pipeline(b"", NOW)
    assert w.body.asked == []
    w.detector.tracks = [DetectedTrack(track_id="3", bbox=BOX_B)]
    w._run_pipeline(b"", NOW + 100)
    assert w.body.asked == [[BOX_B]]
    w.body.backend = "null"
    w._run_pipeline(b"", NOW + 200)
    assert len(w.body.asked) == 1
