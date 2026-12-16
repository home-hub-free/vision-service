"""A voice names a body (app/heard.py): the one unplaced body in a room takes the name of the one member heard there."""
from app import camera as cam_mod, heard
from app.perception import DetectedTrack

from test_body import ANA, BOX_A, BOX_B, DAVID, NEAR_RED, NOW, RED, _Gallery, _wire

ANA_HEARD = {"id": "ana", "name": "Ana", "confidence": 0.9, "at": NOW - 3}
DAVID_HEARD = {"id": "david", "name": "David", "confidence": 0.9, "at": NOW - 3}


def test_one_unplaced_body_and_one_member_heard_whom_no_camera_places():
    assert heard.name_for(1, [ANA_HEARD], set()) is ANA_HEARD
    assert heard.name_for(2, [ANA_HEARD], set()) is None                   # which of the two spoke?
    assert heard.name_for(0, [ANA_HEARD], set()) is None
    assert heard.name_for(1, [ANA_HEARD, DAVID_HEARD], set()) is None      # two voices, one body
    assert heard.name_for(1, [ANA_HEARD, DAVID_HEARD], {"david"}) is ANA_HEARD   # David is the one the camera names
    assert heard.name_for(1, [ANA_HEARD], {"ana"}) is None                 # she is placed already: the body is someone else


def test_a_voice_older_than_the_fresh_span_names_nobody(monkeypatch):
    monkeypatch.setattr(heard, "_heard", {"cocina": [dict(ANA_HEARD, at=NOW - 60), dict(DAVID_HEARD, at=NOW - 3)]})
    assert [p["id"] for p in heard.fresh("Cocina", NOW)] == ["david"]
    assert heard.fresh("sala", NOW) == []


class _Ledger:
    """The tracker as the camera reads it: who is where right now."""
    def __init__(self):
        self.seen, self.people = [], []

    def update(self, cam_id, zone, observations, now, zone_occupied=None):
        self.seen.append({o.track_id: o.identity for o in observations})
        return []

    def snapshot(self, zone=None, now=None):
        return {}

    def who_is_here(self, zone=None):
        return self.people


def _wire_voice(monkeypatch, tmp_path, gallery, looks, heard_now):
    w, _tr, mem, embeds = _wire(monkeypatch, tmp_path, gallery, looks)
    tr, counts = _Ledger(), []
    monkeypatch.setattr(cam_mod, "tracker", tr)
    monkeypatch.setattr(heard, "fresh", lambda zone, now: list(heard_now))
    monkeypatch.setattr(heard, "count", counts.append)
    return w, tr, mem, embeds, counts


def test_the_lone_unplaced_body_takes_the_name_of_the_member_just_heard_and_its_look_is_learned(monkeypatch, tmp_path):
    w, tr, mem, embeds, counts = _wire_voice(monkeypatch, tmp_path, _Gallery(), {BOX_A: RED}, [ANA_HEARD])
    w.detector.tracks = [DetectedTrack(track_id="1", bbox=BOX_A)]
    w._run_pipeline(b"", NOW)
    got = tr.seen[-1]["1"]
    assert (got.id, got.name, got.cls, got.via, got.placed) == ("ana", "Ana", "household", "voice", True)
    assert got.confidence < 0.7 and counts == ["named"]
    w._run_pipeline(b"", NOW + 11)                 # the tracker still follows her: the body memory learns her look
    assert mem.status()["remembered"] == {"ana": 1}
    assert counts == ["named"]                     # named once, not on every frame


def test_two_unplaced_bodies_are_not_named_by_a_voice(monkeypatch, tmp_path):
    w, tr, mem, embeds, counts = _wire_voice(monkeypatch, tmp_path, _Gallery(), {}, [ANA_HEARD])
    w.detector.tracks = [DetectedTrack(track_id="1", bbox=BOX_A), DetectedTrack(track_id="2", bbox=BOX_B)]
    w._run_pipeline(b"", NOW)
    assert not tr.seen[-1]["1"].placed and not tr.seen[-1]["2"].placed and counts == []


def test_a_second_unplaced_body_in_the_rooms_record_stops_the_voice(monkeypatch, tmp_path):
    w, tr, mem, embeds, counts = _wire_voice(monkeypatch, tmp_path, _Gallery(), {}, [ANA_HEARD])
    tr.people = [{"zone": "z", "id": None, "class": "unknown"}, {"zone": "z", "id": None, "class": "unknown"}]
    w.detector.tracks = [DetectedTrack(track_id="1", bbox=BOX_A)]
    w._run_pipeline(b"", NOW)
    assert not tr.seen[-1]["1"].placed
    tr.people = [{"zone": "z", "id": None, "class": "unknown"},
                 {"zone": "z", "id": None, "class": "unknown", "pending_left": True}]   # the other one is fading out
    w._run_pipeline(b"", NOW + 1)
    assert tr.seen[-1]["1"].id == "ana"


def test_a_member_a_camera_places_in_another_room_is_not_the_body_here(monkeypatch, tmp_path):
    w, tr, mem, embeds, counts = _wire_voice(monkeypatch, tmp_path, _Gallery(), {}, [ANA_HEARD])
    tr.people = [{"zone": "sala", "id": "ana", "class": "household"}]
    w.detector.tracks = [DetectedTrack(track_id="1", bbox=BOX_A)]
    w._run_pipeline(b"", NOW)
    assert not tr.seen[-1]["1"].placed and counts == []


def test_the_face_has_the_last_word_over_a_voice_and_the_record_keeps_score(monkeypatch, tmp_path):
    g = _Gallery(rechecks={"david-face": DAVID, "ana-face": ANA})
    w, tr, mem, embeds, counts = _wire_voice(monkeypatch, tmp_path, g, {BOX_A: RED, BOX_B: NEAR_RED}, [ANA_HEARD])
    w.detector.tracks = [DetectedTrack(track_id="1", bbox=BOX_A)]
    w._run_pipeline(b"", NOW)
    w._run_pipeline(b"", NOW + 11)                 # her look is learned under the voice's name
    assert mem.status()["remembered"] == {"ana": 1}
    embeds["1"] = "david-face"                     # the face is read: it was David, Ana spoke from out of view
    w._run_pipeline(b"", NOW + 13)
    got = tr.seen[-1]["1"]
    assert (got.id, got.via) == ("david", "face")
    assert counts == ["named", "disagreed"]
    assert mem.status()["remembered"] == {"ana": 0, "david": 1}     # the look the voice taught is taken back
    # and a face that agrees is counted too
    w.detector.tracks = [DetectedTrack(track_id="9", bbox=BOX_B)]
    embeds.clear()
    w._run_pipeline(b"", NOW + 100)
    assert tr.seen[-1]["9"].via in ("voice", "body")
