---
title: vision-service
summary: Local-first camera perception (:8130) — MJPEG/RTSP readers → person/face → occupancy/identity world-model for the house, plus the on-demand room reading; run, endpoints, contracts, adding a camera.
status: LIVE
owner: vision-service
updated: 2026-12-16
tags: [vision, camera, perception, python]
---

# vision-service

Local-first camera perception for home-hub. A camera is a dumb sensor (an ESP32-CAM
serving MJPEG, or an IP camera serving RTSP); **all intelligence runs here** (the box).
This service is the single consumer of each camera stream and turns pixels into a small,
debounced **occupancy/identity world-model**. Frames never leave the box — only digested
events and a queryable snapshot do.

```
camera ──MJPEG / RTSP──► vision-service ──► occupancy/identity world-model
                          decode → YOLO person → tracker           │
                          → SCRFD face → ArcFace embed             ├─► MQTT (homehub/<zone>/<cam>/person|occupancy, meta.identity) → memory
                          → match gallery {household, guest}       ├─► hub POST /perception (the per-zone digest in GET /state `rooms`)
                          → recording + retention + event index    ├─► dashboard: annotated stream + who is here + enroll + guests + recordings
                                                                   └─► pull: /occupancy /who_is_here /history/* /room/<zone>/look
```

Port **:8130**, behind nginx at `/vision/`. Person detection is `VISION_BACKEND=ultralytics`
and face identity `VISION_FACE_BACKEND=insightface`, both on the CPU (`VISION_DEVICE=cpu`).
`VISION_BACKEND=null` is a first-class mode: it streams, records, prunes, syncs the roster
and serves every dashboard route without any model, and a backend that fails to import
falls back to it instead of crashing.

## Run
```bash
./setup.sh                 # venv + deps + .env
.venv/bin/python -m uvicorn app.main:app --host 0.0.0.0 --port 8130
# or: sudo cp homehub-vision.service /etc/systemd/system && sudo systemctl enable --now homehub-vision
curl -s http://127.0.0.1:8130/health     # liveness + backend + camera summary
```

## Endpoints
| Route | Purpose |
|---|---|
| `GET /health` | liveness + backend/camera summary |
| `GET /stream/{cam}` · `/stream/{cam}/raw` · `/snapshot/{cam}` | live view (annotated / raw) — the dashboard views HERE, never the cam |
| `GET /hls/{cam}/live.m3u8` | HLS playback (recorder output) |
| `GET /occupancy` · `/who_is_here?zone=` | the world-model snapshot (pull) |
| `GET /body` | **the body carry**: whether it names yet and from which score, and its record against faces; under `voice`, how many bodies a voice named and how often a face then agreed (numbers only) |
| `GET /history/who-came-by` · `/history/events` · `/history/segment` | answerable history from the event index (never video) |
| `GET /room/{zone}/look` · `/room/{zone}` · `/room` · `/room/{zone}/history?minutes=` | **room reading**: look NOW on demand / the last fresh look / all rooms / the looks taken (words only) |
| `GET /stays?since=&until=&zone=&person=` | **stays**: who was where doing what, from when to when (the looks joined; default the last 24 h) |
| `POST /faces/enroll` · `/faces/forget` · `GET /faces/profiles` | Face-ID enrollment (dashboard, bearer-auth) |
| `GET /people` · `GET /faces/thumb/{id}` | every labelled person (household + default-id'd guests) + their captured face |
| `POST /guests/{id}/name` · `/guests/{id}/promote` · `/merge` · `/reject` · `DELETE /guests/{id}` | admin labels a person / links to a member (bearer-auth) |
| `GET /people/review` | the review queue: unnamed people worth a human answer |
| `POST /people/review/triage` | "Clean up": list (dry run) / discard (`apply`) review cards no human could identify (bearer-auth) |
| `GET /faces/health` · `POST /faces/audit` · `GET/POST /faces/thresholds` | the gallery's health check and its thresholds |
| `GET /recordings/cameras` · `/recordings/{cam}/segments` · `/clip/{seg}` · `/thumb/{seg}` | footage review (list = bearer-auth; clip bytes = signed short-TTL token) |
| `GET/POST /privacy` · `/ptz/{cam}/*` · `/imaging/{cam}` · `/camctl/{cam}` | camera privacy mode, pan/tilt, image settings, capabilities |

**Room reading (`app/roomread.py`):** the house reads the room, it does not describe it.
On demand (`GET /room/{zone}/look`) and once a minute while a room has people, one frame of a room goes to the house's own local model
(the live Gemma with its vision file, `VISION_ROOM_READ_URL`, normally `http://127.0.0.1:8083`;
no second model) and comes back as a small reading in the model's own words: `que_pasa` (eight
words at most), `actividad` (one word from `roomread.KINDS`, every option written in the prompt),
`juntos`, `ritmo`. Skipped when nobody is seen, the camera is private, or the room
has no IP camera; a look younger than 15 s is reused. Callers: the listen service when it gathers
facts for a decision (`nlu/listen/engine.py` `room_look`) and the house's brain when a question
needs it (the harness's `room_look` tool, `harness/src/house.ts`). A look younger than
`VISION_ROOM_READ_STALE_S` (120) also rides the hub digest as `activity_hint`, with the rule
table (`app/actions.py`) as the fallback. Looks are kept in `data/roomread.db`; frames are never
stored by it and never leave the box. The timer is `VISION_ROOM_READ_INTERVAL_S` (60; 0 = looks on
demand only, and no stays). Do not force the answer into a list with a grammar alone: the model is not
shown a grammar's options and bends its answer to the nearest allowed word (measured: a street
photo read "cocinando o limpiando"); every option must also be written in the prompt.

**Stays (`roomread.stays_of`, `GET /stays`):** who was where doing what, from when to when; what the night
pattern finder reads (`nlu/dream/jobs/patterns.py`, source `stays`). One look's activity word is weak: read
again a minute later it is the same in 36 of 60 pairs of kitchen frames (2026-12-16; 24 of 60 with «cuidando al
bebé» and «conviviendo» in the list, which are true while cooking; 35 of 60 with «de paso»). So the looks of
a room in use (no gap over `VISION_STAY_GAP_S`, 180) are cut into blocks of `VISION_STAY_BLOCK_S` (600), and a
block takes the activity that at least `VISION_STAY_MIN_LOOKS` (3) looks and `VISION_STAY_SHARE` (0.6) of its
looks name; «otra» never wins. Measured on 30 ten-minute blocks: 23 had a clear majority, and where both halves
of a block had one they agreed 22 times of 22. A block with no clear majority is a stay with `kind: null` (who,
where, when and the model's words, no activity). Neighbouring blocks with the same activity are one stay. `who` =
the members the cameras named during it, `others` = the most unnamed people seen at once. A stay is the room's
activity with the people in it: two people doing different things read as one. Stays are derived from the kept
looks at each read (`VISION_ROOM_READ_KEEP_DAYS`, 70), so a change of the rule re-reads the past. Measured on
the kitchen only; the list of activities has not been tried on another room.

**Label everyone by default + surface faces:** every detected person is
auto-labelled with a stable id (`guest:N`) + a friendly "Person N" label + a captured
face thumbnail. The dashboard People panel (Settings → Household) shows each face beside
its label so the **admin** (any authenticated member) can name them or link them to a
household member — those write endpoints are bearer-auth gated.

## Contracts
1. **Declare** `stream` block — stored by the hub (`captureStreamDeclare`), read via `/get-devices`.
2. **Ingestion** — `homehub/<zone>/<cam>/person|occupancy`, `source:"device"`, `meta.identity`.
3. **`EventMeta.identity`** — additive hub type (`server/src/clients/ingestion.ts`).
4. **Roster/enroll** — `/get-devices` + `/auth/users` via `HUB_SERVICE_TOKEN`; faces land HERE, not the hub.
5. **Salience** — edges (`person_entered` …) are pushed; `occupancy` is pulled.

## Tests
```bash
.venv/bin/python -m pytest tests/      # pure logic: occupancy debounce, gallery, mjpeg, retention, static cams
```
**Trap:** run the tests with a throwaway data dir. Pointed at the live `data/`, they write to the
production `gallery.db`.

## Adding a camera

The reader picks the transport by URL scheme (`app/rtsp.is_rtsp`): `http(s)://` → MJPEG
(`app/mjpeg.py`, ESP32-CAM); `rtsp://` → H.264 decoded via OpenCV's FFmpeg backend
(`app/rtsp.py`, Reolink/Amcrest/Dahua/Tapo/any ONVIF cam). RTSP needs opencv installed and, for
codec-copy recording of the main stream, `ffmpeg` on PATH — see requirements.txt. **Dual-stream:**
point the detect stream at the cheap SUBSTREAM and give a `record_url` MAIN stream (recorded by
codec-copy — full quality, ~zero CPU). A camera archives footage only when it has an RTSP main stream.

A source that does not declare itself is added two ways:

**A — `VISION_STATIC_CAMERAS` (no hub write).** A comma-list of
`id@zone@url`; the reader picks MJPEG vs RTSP by scheme. For dual-stream, give two
space-separated URLs — `<detect-substream> <record-mainstream>`:
```bash
# MJPEG-HTTP (ESP32-CAM / webcam):
VISION_STATIC_CAMERAS="lab@sala@http://192.168.1.50:81/stream" \
  .venv/bin/python -m uvicorn app.main:app --host 0.0.0.0 --port 8130
# RTSP, dual-stream (detect on stream2 / record stream1 by codec-copy):
VISION_STATIC_CAMERAS="patio@garden@rtsp://user:pass@192.168.1.50:554/stream2 rtsp://user:pass@192.168.1.50:554/stream1" \
  .venv/bin/python -m uvicorn app.main:app --host 0.0.0.0 --port 8130
```
These augment the roster (the roster wins on an id clash) and survive a hub outage.

**Zone is dashboard-assigned, not .env-baked.** Each static camera is proxy-declared to
the hub on every roster sync (`hub_client.declare_camera` — heartbeat semantics, like an
ESP32-CAM's own declare), so it gets a normal device card whose zone is set/changed in
the dashboard like any other device and persists in the hub DB. The roster zone then
wins over the static entry's zone on every poll; the `@zone@` in the spec is only the
first-boot / hub-down fallback. RTSP URLs + credentials never leave this box — the
declare carries identity only, and `.env` stays the single secret store. Moving a
camera to another room is a dashboard dropdown change, no redeploy.

**B — a real declare (exercises the hub path too).** Hand-build the `stream` block:
```bash
curl -sX POST http://127.0.0.1:8088/device-declare -H 'Content-Type: application/json' -d '{
  "id":"lab-cam","name":"camera","fw_version":"manual",
  "stream":{"proto":"mjpeg-http","port":81,"path":"/stream","snapshot":"/capture","res":"SVGA","fps":10}}'
curl -s http://127.0.0.1:8088/get-devices | jq '.[] | select(.deviceCategory=="camera")'
# the hub reads the IP from the request — declare FROM the cam's host, or assign zone/ip in the dashboard
```

Then check `GET /vision/who_is_here` and the annotated `GET /vision/stream/<id>` while standing
at realistic room distance, angle and lighting.

## Backends and the GPU

```bash
# person detect:  pip install ultralytics ; VISION_BACKEND=ultralytics
# face ID:        pip install insightface onnxruntime ; VISION_FACE_BACKEND=insightface
.venv/bin/pip install opencv-python-headless numpy   # frame decode + annotation
```
Both run on the CPU (`VISION_DEVICE=cpu`, `VISION_ORT_PROVIDERS=CPUExecutionProvider`);
`VISION_DETECT_FPS` (5) is the throttle. `VISION_DEVICE=cuda` (torch-ROCm) and
`VISION_ORT_PROVIDERS=ROCMExecutionProvider,CPUExecutionProvider` (onnxruntime-ROCm) select a GPU
runtime; with one, uncomment `HIP_VISIBLE_DEVICES` + the `render`/`video` groups in
`homehub-vision.service`.

The body carry (`VISION_BODY_BACKEND=osnet`) runs on the same torch and device as person detection: about
14 ms a body on the GPU, 17 MB. Its weights are not in the repo: `osnet_ain_x1_0_msmt17.pth` in this folder, the file
`osnet_ain_x1_0_msmt17_256x128_amsgrad_ep50_lr0.0015_coslr_b64_fb10_softmax_labsmth_flip_jitter.pth` published by
the network's authors at <https://huggingface.co/kaiyangzhou/osnet> (MIT). The network's definition is
`app/vendor/osnet_ain.py`, with its licence beside it.

See **DECISIONS.md** for every knob with its default and how identity, review and recording
work. Biometrics stay on the box; the hub never holds them.

## The body carries the name

A face names a person only while the camera can read it. When a face names someone, the service also keeps the look
of their body (`app/body.py`: a 512-number vector from OSNet-AIN), and for the rest of the day a body with that look
and no readable face keeps the name. It leaves the service as `via: "body"`, with a confidence under any face match.

- **It proves itself before it names.** Each time a face names a body, the service first writes down what the look
  alone would have said, from looks at least 5 minutes old (`VISION_BODY_PROOF_GAP_S`): a score, a lead over the
  next person, right or wrong (`data/bodyproof.json`, numbers only, the last 300). One check a person every 5 minutes, so one long
  stay cannot fill the record. The carry names nobody until
  there is a score from which at least 40 of those bodies would have been named and 95 in 100 of them rightly
  (`VISION_BODY_PROOF_MIN`, `VISION_BODY_BAR`); it takes the lowest such score, and goes quiet again when none
  holds. `GET /body` shows where it stands; the log says when it starts and stops naming.
- **The memory lasts the day**, in memory only: looks are dropped at 04:00 and at a restart, never written to disk.
  Up to 80 different looks a person (`VISION_BODY_KEEP`).
- **A face has the last word.** A track named by its body is checked against its face once a second; a face that
  disagrees replaces the name and takes that look out of the other person's memory. Only a name a face gave
  teaches a look: the carry never learns from itself.
- **A change of clothes** matches nothing remembered, so the person is "someone" until a face names them again;
  from then on both looks are theirs for the day. **A body close to two people** is nobody's
  (`VISION_BODY_MARGIN`, 0.10).
- A body whose box crosses another's is not read, nor one under 96 pixels tall, nor any on the face-only cameras.

What the proof cannot see: a visitor nobody named has no face to be checked against, so a visitor who looks like a
member that day is covered only by the score and the lead. Off: `VISION_BODY_BACKEND=null`.

## One person stays one person

The count of people in a room is what tells family from visitors (`nlu/listen` `outsiders`: more unplaced bodies than
the family has members unplaced), so the ledger must not hold a body twice. Measured on the kitchen before this
(14 days): four or more people held at once during 33 of 59 occupied hours, in a house of three. Two causes, both in
`app/occupancy.py`:

- The tracker gives a body a new id within a second or two; the old track's grace (`VISION_LEAVE_GRACE_S`, 6 s) had
  not run out, so the old entry was not yet pending-left and the new track became one more person, while the old
  one faded for two minutes. Now a new unresolved track takes the place of an unresolved person the camera lost
  sight of on that same pass (`_lost_unknown`, the nearest when there are several), and a named person lost that way
  is rejoined at the same spot (`_adoptable_named_ghost`, provisional like every position adoption).
- A face nobody can place carried its cluster id into the ledger and was keyed as a person of its own: one body
  whose poor face fell into three unnamed clusters was three people. The ledger now takes it as unresolved.

Replayed on eight stretches of kept video (old against new ledger, same detections): the old ledger held more people
than the largest number of bodies in any one frame in 6 of 8, the new one in none; arrivals 27 → 19.

The tracker under the ledger is the one named in `app/perception.py` (`TRACKER`, ultralytics' TrackTrack): on eleven
stretches it gave 73 ids to 24 bodies, and it follows a body from one pass to the next, so it loses people when the
passes are far apart (3 in 100 clear bodies unfollowed at 0.2 s steps, 50 in 100 at 0.8 s). `GET /occupancy` shows each
camera's `pace`: the step between passes with a body in frame (`p50_ms`, `p95_ms`, the share `over_500ms`).

Still open: a person the camera loses for more than `VISION_LEAVE_GRACE_S` before their arrival was said (the first
`VISION_IDENTIFY_SETTLE_S`, 8 s) is forgotten, and the arrival is said late.

## A voice names a body

The microphones recognise a member's voice far more often than a camera reads a face (kitchen, 14 days: 2,341
recognised utterances against 1,133 named face readings), and cannot say which body spoke. `app/heard.py` reads who
was just heard in each room from the hub (`GET /voice-presence`, every 2 s; an id, a name, a confidence, a time) and
`camera._name_by_voice` gives the name to a body only when there is no guess in it: this frame holds exactly one body
nobody could place, the room's record holds no second one, and exactly one member was heard there within 15 s
(`VISION_VOICE_FRESH_S`) whom no camera places in any room. The body leaves the service as `via: "voice"`, with a
confidence under any face match, and the body memory learns its look, so the name stays after they stop talking.

A track named by voice is checked against its face once a second, like a body-carried name; a face that disagrees
replaces the name and takes back the look the voice taught. `GET /body` → `voice` counts the bodies named and how
often a face then agreed or disagreed (`data/voicenames.json`). What it cannot see: a member speaking from out of the
camera's view while one other person stands in it. Off: `VISION_VOICE_NAMES=off`.

## Camera profile photos and passing faces

**Camera profile photos.** A member's face profile is their enrolment photos (immutable anchors) plus, at most
`VISION_FACE_CAMERA_ANCHOR_MAX` (12), photos the cameras took of them (`anchors.source = 'camera'`). A camera photo is
never added on its own: recent confident matches are offered as cards at the head of the review queue
(`GET /people/review`, `kind: "profile_photo"`, three per member at a time, the least like the photos already held
first), and one is added only when a person answers yes (`POST /faces/captures/{id}/anchor {user_id}`; any other
answer means it is not offered again). A candidate is judged against the **enrolment** photos alone
(`_camera_anchor_ok`: score ≥ 0.45, margin ≥ 0.12), so a camera photo can never vouch for the next one.
`GET /faces/{user}/camera-anchors` lists them, `DELETE /faces/camera-anchors/{id}` takes one back out.

**Passing faces.** A face the gallery cannot place leaves the service as "someone" (`Identity.passing`, class
`unknown`, no id): a cluster nobody has named, however often it is seen, and a member's own cluster on a frame too
poor to carry their name. Inside the service the track keeps its cluster id, so the camera does not embed it again
every frame. A visitor is a guest a person named; a cluster merged into a named guest answers as that guest. An
unnamed person too many in a room is counted by the listener (`nlu/listen` `outsiders`), not decided here.
`VISION_GUEST_MIN_SIGHTINGS` only decides which unnamed faces the review queue shows.

