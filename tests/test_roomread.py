"""Room reading: the last fresh look, the line Catalina reads, the hub's plain-words form, on-demand looks."""
import re

from app import roomread as R


def _r(ts, que, juntos=False, ritmo="normal", people=1):
    return {"ts": ts, "zone": "cocina", "que_pasa": que, "juntos": juntos, "ritmo": ritmo, "people": people}


def test_no_look_an_old_look_or_an_empty_room_is_no_state():
    assert R.state_of([], 1000, 120) is None
    assert R.state_of([_r(100, "comen en la mesa")], 1000, 120) is None
    assert R.state_of([_r(990, "nadie")], 1000, 120) is None
    assert R.is_nobody("Nadie.") and R.is_nobody("") and not R.is_nobody("nadie cocina")


def test_the_line_says_what_together_and_pace():
    s = R.state_of([_r(900, "lavan trastes"), _r(990, "comen en la mesa", True, "quieto", 2)], 1000, 120)
    assert R.says(s) == "comen en la mesa, juntos, tranquilo" and s["last_look_s"] == 10
    assert R.says(R.state_of([_r(990, "busca algo en el refri", True, "apurado", 1)], 1000, 120)) == "busca algo en el refri, con prisa"
    assert R.says(None) is None  # together needs two people; normal pace says nothing


def test_the_model_phrase_is_tidied_and_capped():
    assert R.clean('«Preparan café\nen la estufa».') == "Preparan café en la estufa"
    assert len(R.clean("uno dos tres cuatro cinco seis siete ocho nueve diez").split()) == R.MAX_WORDS


def test_the_hub_form_is_plain_words():
    line = R.plain("preparan café en la estufa, juntos, tranquilo — ¡rápido!")
    assert line == "preparan cafe en la estufa, juntos, tranquilo rapido"
    assert re.fullmatch(r"[a-z0-9 ,'-]{1,80}", line, re.I) and R.plain("¿?") is None
    assert len(R.plain("palabra " * 30)) <= 80


def test_fresh_look_takes_the_digest_slot_and_rules_stay_the_fallback(monkeypatch, tmp_path):
    from app import hub_push
    from app.config import cfg
    monkeypatch.setattr(R, "store", R.ReadingStore(str(tmp_path / "r.db")))
    monkeypatch.setattr(cfg, "room_read_url", "http://eyes")
    hub_push._reset_hint_hold()
    people = [{"id": "ana", "name": "Ana", "class": "household", "confidence": 0.9, "dwell_s": 400, "moving": False, "posture": "standing"}]
    body = hub_push.room_digest_payload("cocina", people, hour=8, now=1000)
    assert body["activity_hint"] == "making breakfast or coffee"  # no look yet: the rule table
    R.store.add(_r(995, "prepara café"))
    body = hub_push.room_digest_payload("cocina", people, hour=8, now=1000)
    assert (body["activity_hint"], body["activity_hint_conf"]) == ("prepara cafe", "medium")
    body = hub_push.room_digest_payload("cocina", people, hour=8, now=1000 + 500)
    assert body["activity_hint"] == "making breakfast or coffee"  # stale look: back to the rules
    assert R.store.since("cocina", 0)[0]["que_pasa"] == "prepara café"


def test_on_demand_look_reads_once_reuses_a_recent_look_and_skips_an_empty_or_private_room(monkeypatch, tmp_path):
    from app import state
    from app.config import cfg
    monkeypatch.setattr(R, "store", R.ReadingStore(str(tmp_path / "r.db")))
    monkeypatch.setattr(cfg, "room_read_url", "http://eyes")
    calls = []
    monkeypatch.setattr(R, "look", lambda zone, jpeg, timeout=6.0: calls.append(zone) or {"que_pasa": "comen en la mesa", "juntos": True, "ritmo": "quieto"})

    class W:
        def __init__(self, zone, private=False):
            self.cam = type("C", (), {"zone": zone, "context_capable": True, "id": "c-" + zone})()
            self.latest_raw = b"jpeg"; self._p = private
        def is_private(self): return self._p
    people = {"cocina": [{"id": "ana"}, {"id": "david"}], "sala": [{"id": "x", "pending_left": True}], "cuarto": [{"id": "ana"}]}
    monkeypatch.setattr(state, "workers", {"a": W("cocina"), "b": W("sala"), "c": W("cuarto", private=True)})
    monkeypatch.setattr(state.tracker, "snapshot", lambda zone=None, now=None: {zone: people[zone]})
    out = R.look_now("cocina", now=1000)
    assert out["looked"] and out["now"]["says"] == "comen en la mesa, juntos, tranquilo" and calls == ["cocina"]
    assert R.look_now("cocina", now=1005)["why"] == "recent look" and calls == ["cocina"]
    assert R.look_now("sala", now=1000) == {"zone": "sala", "looked": False, "why": "nobody seen", "now": None}
    assert R.look_now("cuarto", now=1000)["why"] == "private" and R.look_now("patio", now=1000)["why"] == "no camera"
    assert calls == ["cocina"]
