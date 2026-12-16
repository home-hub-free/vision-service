"""Camera profile photos + passing faces.

A camera face may become one more anchor of a member only when (1) it clears that
member's ENROLMENT photos by score and margin and (2) a person said yes. A face the
gallery cannot place (a cluster nobody named, or a member's own cluster on a
poor frame) leaves the service as "someone", never as a visitor.
"""
import json
import os
import tempfile

from app.config import cfg
from app.gallery import Gallery

JPEG = b"\xff\xd8\xff\xd9"


def _g() -> Gallery:
    cfg.captures_enabled = True
    # other test modules leave their own values on the shared cfg: pin what these tests read
    cfg.face_match_threshold, cfg.face_match_margin = 0.42, 0.08
    cfg.guest_cluster_threshold, cfg.guest_min_sightings = 0.5, 3
    cfg.face_camera_anchor_threshold, cfg.face_camera_anchor_margin = 0.45, 0.12
    cfg.face_camera_anchor_max, cfg.face_camera_anchor_offer, cfg.face_camera_anchor_days = 12, 3, 21
    cfg.face_autoheal_threshold, cfg.face_autoheal_min_sightings = 0.99, 99
    return Gallery(os.path.join(tempfile.mkdtemp(), "gallery.db"))


def _vec(axis: int, dim: int = 16):
    v = [0.01] * dim
    v[axis % dim] = 1.0
    return v


def _look(axis: int, alt: int, w: float = 0.75, dim: int = 16):
    """Another look of the same face: cos(base, look) is about 0.8 at w=0.75."""
    v = _vec(axis, dim)
    v[alt % dim] = w
    return v


def _members(g: Gallery):
    for alt in (8, 9, 10):
        g.enroll("david", "David", _look(1, alt), JPEG)
        g.enroll("ana", "Ana", _look(2, alt), JPEG)


def test_confident_camera_match_is_offered_and_added_only_on_yes():
    g = _g(); _members(g)
    assert g.resolve(_look(1, 12), JPEG).id == "david"            # a camera match, archived
    cards = [c for c in g.review_queue()["queue"] if c.get("kind") == "profile_photo"]
    assert len(cards) == 1 and cards[0]["suggested"]["id"] == "david"
    assert g.camera_anchors("david") == []                         # offered is not added
    cid = cards[0]["capture_id"]
    assert g.add_camera_anchor(cid, "ana") is False                # not hers
    assert g.add_camera_anchor(cid, "david") is True
    assert [a["capture_id"] for a in g.camera_anchors("david")] == [cid]
    assert not [c for c in g.review_queue()["queue"] if c.get("kind") == "profile_photo"]
    assert g.add_camera_anchor(cid, "david") is False              # once


def test_a_no_is_remembered():
    g = _g(); _members(g)
    g.resolve(_look(1, 12), JPEG)
    cid = g.camera_anchor_candidates()[0]["capture_id"]
    assert g.reject_camera_anchor(cid) is True
    assert g.camera_anchor_candidates() == []
    assert g.add_camera_anchor(cid, "david") is False


def test_camera_photos_cannot_vouch_for_more_camera_photos():
    """A look that matches only THROUGH a camera photo (not the enrolment photos) is
    recognised from then on, and is never itself offered as a profile photo."""
    g = _g(); _members(g)
    g.resolve(_look(1, 12), JPEG)
    g.add_camera_anchor(g.camera_anchor_candidates()[0]["capture_id"], "david")
    drift = _vec(12); drift[1] = 0.55                             # near the camera photo, weak vs enrolment
    assert g._camera_anchor_ok(drift, "david") is None
    conn = g._db()
    conn.execute("INSERT INTO captures (kind, resolved_id, score, embedding, path) VALUES ('match','david',0.5,?,?)",
                 (json.dumps(drift), "x.jpg"))
    conn.commit(); conn.close()
    open(os.path.join(g.captures_dir, "x.jpg"), "wb").write(JPEG)
    assert g.camera_anchor_candidates() == []


def test_enrolling_again_keeps_camera_photos_and_removal_gives_the_photo_back():
    g = _g(); _members(g)
    g.resolve(_look(1, 12), JPEG)
    cid = g.camera_anchor_candidates()[0]["capture_id"]
    g.add_camera_anchor(cid, "david")
    for alt in [a for a in (3, 4, 5, 6, 7, 11, 13, 14, 15, 0) if a != 12][:cfg.face_anchor_cap + 2]:   # other looks, never the camera photo's own
        g.enroll("david", "David", _look(1, alt), JPEG)
    anchors = g.camera_anchors("david")
    assert len(anchors) == 1
    assert g.remove_camera_anchor(anchors[0]["id"]) is True
    assert g.camera_anchors("david") == []
    assert [c["capture_id"] for c in g.camera_anchor_candidates()] == [cid]


def test_a_face_nobody_named_is_someone_however_often_it_comes_back():
    g = _g(); _members(g)
    first = g.resolve(_vec(5), JPEG)
    assert first.cls == "guest" and first.passing                  # the track stays resolved…
    assert first.as_meta() == {"id": None, "name": None, "class": "unknown", "via": "face", "confidence": 0.0}
    assert not first.placed                                        # …and leaves the service as someone
    for _ in range(cfg.guest_min_sightings + 5):
        last = g.resolve(_vec(5), JPEG)
    assert last.id == first.id and not last.placed and last.as_meta()["class"] == "unknown"


def test_a_cluster_merged_into_a_named_guest_answers_as_that_guest_not_as_family():
    g = _g(); _members(g)
    lupita = g.resolve(_vec(5), JPEG).id
    g.name_guest(lupita, "Lupita")
    other = g.resolve(_vec(6), JPEG).id                             # the same visitor, another look
    assert g.merge_guests(other, lupita)
    again = g.resolve(_vec(6), JPEG)
    assert (again.id, again.name, again.cls, again.placed) == (lupita, "Lupita", "guest", True)


def test_a_named_guest_is_a_guest_from_the_first_sighting_and_members_are_never_passing():
    g = _g(); _members(g)
    gid = g.resolve(_vec(5), JPEG).id
    g.name_guest(gid, "Lupita")
    again = g.resolve(_vec(5), JPEG)
    assert again.placed and again.name == "Lupita"
    assert g.resolve(_look(1, 12), JPEG).placed


def test_pace_sums_up_the_steps_between_passes():
    from app.camera import pace_of
    assert pace_of([]) == {"n": 0}
    got = pace_of([0.2] * 8 + [0.7, 0.9])
    assert got == {"n": 10, "p50_ms": 200, "p95_ms": 900, "over_500ms": 0.2}
