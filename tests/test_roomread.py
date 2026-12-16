"""Room reading: the last fresh look, the line Catalina reads, the hub's plain-words form, on-demand looks."""
import json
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


# ── stays: the looks of an occupied stretch, in ten-minute blocks, each with its looks' clear majority ──
def _look(ts, kind, who=("david",), others=0, que="pica verdura", zone="cocina"):
    return {"ts": ts, "zone": zone, "que_pasa": que, "juntos": False, "ritmo": "normal", "people": len(who) + others,
            "kind": kind, "who": list(who), "others": others}


def test_a_block_takes_the_activity_most_of_its_looks_name():
    looks = [_look(60 * i, k) for i, k in enumerate(["cocinando", "otra", "cocinando", "descansando", "cocinando", "cocinando"])]
    [stay] = R.stays_of(looks)
    assert (stay["zone"], stay["kind"], stay["from"], stay["to"], stay["looks"]) == ("cocina", "cocinando", 0, 300, 6)
    assert stay["who"] == ["david"] and stay["says"] == "pica verdura"


def test_no_clear_majority_keeps_the_stay_without_an_activity():
    mixed = [_look(60 * i, k) for i, k in enumerate(["cocinando", "comiendo", "descansando", "cocinando", "comiendo"])]
    assert [s["kind"] for s in R.stays_of(mixed)] == [None]
    short = [_look(0, "cocinando"), _look(60, "cocinando")]                 # two looks are not a stay's worth
    assert [s["kind"] for s in R.stays_of(short)] == [None]
    other = [_look(60 * i, "otra") for i in range(5)]                        # «otra» never names a stay
    assert [s["kind"] for s in R.stays_of(other)] == [None]


def test_a_change_of_activity_and_an_empty_room_each_start_a_new_stay():
    cook = [_look(60 * i, "cocinando") for i in range(10)]
    eat = [_look(600 + 60 * i, "comiendo", who=("ana", "david")) for i in range(10)]
    later = [_look(5000 + 60 * i, "limpiando", who=(), others=1) for i in range(4)]
    stays = R.stays_of(later + eat + cook)
    assert [(s["kind"], s["from"], s["to"]) for s in stays] == [("cocinando", 0, 540), ("comiendo", 600, 1140), ("limpiando", 5000, 5180)]
    assert stays[1]["who"] == ["ana", "david"] and (stays[2]["who"], stays[2]["others"]) == ([], 1)


def test_neighbouring_blocks_with_the_same_activity_are_one_stay_and_rooms_do_not_mix():
    long = [_look(60 * i, "cocinando") for i in range(25)]
    desk = [_look(60 * i, "trabajando", zone="oficina") for i in range(5)]
    stays = R.stays_of(long + desk + [_look(90, "cocinando", que="nadie")])
    assert [(s["zone"], s["kind"], s["looks"]) for s in stays] == [("cocina", "cocinando", 25), ("oficina", "trabajando", 5)]


def test_the_store_keeps_what_a_stay_is_built_from(tmp_path):
    st = R.ReadingStore(str(tmp_path / "r.db"))
    st.add(_look(100.0, "cocinando", who=("ana",), others=1), cam="c1", secs=0.7)
    st.add({"ts": 160.0, "zone": "sala", "que_pasa": "ven la tele", "juntos": True, "ritmo": "quieto", "people": 2})
    got = st.since(None, 0)
    assert [(r["zone"], r["kind"], r["who"], r["others"]) for r in got] == [("cocina", "cocinando", ["ana"], 1), ("sala", None, [], 0)]
    assert st.since("cocina", 0, until=120.0)[0]["kind"] == "cocinando" and st.since("sala", 0, until=120.0) == []


def test_a_look_that_names_no_listed_activity_or_sees_nobody_has_no_kind(monkeypatch):
    def answer(payload):
        class Resp:
            def __enter__(self): return self
            def __exit__(self, *a): return False
            def read(self): return json.dumps({"choices": [{"message": {"content": json.dumps(payload)}}]}).encode()
        return lambda req, timeout=0: Resp()
    monkeypatch.setattr(R.cfg, "room_read_url", "http://x")
    monkeypatch.setattr(R.urllib.request, "urlopen", answer({"que_pasa": "pican verdura.", "actividad": "cocinando", "juntos": False, "ritmo": "normal"}))
    assert R.look("cocina", b"\xff\xd8\xff\xd9")["kind"] == "cocinando"
    monkeypatch.setattr(R.urllib.request, "urlopen", answer({"que_pasa": "nadie", "actividad": "cocinando", "juntos": False, "ritmo": "quieto"}))
    assert R.look("cocina", b"\xff\xd8\xff\xd9")["kind"] is None
    assert "cocinando, comiendo, limpiando, trabajando, descansando u otra" in R.prompt_for("cocina")
