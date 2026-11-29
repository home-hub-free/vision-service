---
title: vision-service
summary: Local-first camera perception (:8130) — MJPEG/RTSP readers → person/face → occupancy/identity world-model to the agent; run, milestones, endpoints, contracts, validation spike.
status: LIVE
owner: vision-service
updated: 2026-07-04
tags: [vision, camera, perception, python]
---

# vision-service

Local-first camera perception for home-hub. Implements CAMERA_VISION_PLAN.md §4/§9:
the ESP32-CAM is a dumb MJPEG sensor; **all intelligence runs here** (the box). This
service is the single consumer of each camera stream and turns pixels into a small,
debounced **occupancy/identity world-model** that flows to the agent through the
existing ingestion seam (MQTT → Node-RED → memory + agent). The agent never sees
frames — only digested events + a queryable snapshot.

```
ESP32-CAM ──HTTP MJPEG──► vision-service ──► occupancy/identity world-model
 (/stream :81)             decode → YOLO person → ByteTrack         │
                            → SCRFD face → ArcFace embed            ├─► MQTT (homehub/<zone>/<cam>/person|occupancy, meta.identity)
                            → match gallery {household, guest}      ├─► dashboard: annotated stream + WHO is here + enroll + guests
                            → recording + retention + event index   └─► agent: /occupancy /who_is_here /history/* (pull) + edges (push)
```

Port **:8130**, behind nginx at `/vision/`. Parallels the other box services
(memory-service, tts-service, voice-pipeline, speaker-id).

## Run (null/CPU build — M0, no GPU, no torch)
```bash
./setup.sh                 # venv + web/MQTT deps + .env
.venv/bin/python -m uvicorn app.main:app --host 0.0.0.0 --port 8130
# or: sudo cp homehub-vision.service /etc/systemd/system && sudo systemctl enable --now homehub-vision
```
The null build streams, records, prunes, syncs the roster, and serves all the
dashboard plumbing. Identity lights up when a real backend is installed (see below).

## Milestones (each ships standalone — §10)
- **M0** stream + view + record (`VISION_BACKEND=null`) — works today.
- **M1** presence + occupancy: `pip install ultralytics`, `VISION_BACKEND=ultralytics`.
- **M2** household identity: `pip install insightface onnxruntime`, `VISION_FACE_BACKEND=insightface` + Face-ID enroll.
- **M3** guests: auto-clustering is on; review/promote via `/vision/guests`.
- **M4** recording + history: `/vision/history/*` over the event index.

## Endpoints
| Route | Purpose |
|---|---|
| `GET /health` | liveness + backend/camera summary |
| `GET /stream/{cam}` · `/stream/{cam}/raw` · `/snapshot/{cam}` | live view (annotated / raw) — the dashboard views HERE, never the cam |
| `GET /hls/{cam}/live.m3u8` | HLS playback (recorder output) |
| `GET /occupancy` · `/who_is_here?zone=` | the agent's PULL world-model snapshot |
| `GET /history/who-came-by` · `/history/events` · `/history/segment` | answerable history from the event index (never video) |
| `GET /room/{zone}/look` · `/room/{zone}` · `/room` · `/room/{zone}/history?minutes=` | **room reading**: look NOW on demand / the last fresh look / all rooms / the looks taken (words only) |
| `POST /faces/enroll` · `/faces/forget` · `GET /faces/profiles` | Face-ID enrollment (dashboard, bearer-auth) |
| `GET /people` · `GET /faces/thumb/{id}` | every labelled person (household + default-id'd guests) + their captured face |
| `POST /guests/{id}/name` · `/guests/{id}/promote` · `DELETE /guests/{id}` | admin labels a person / links to a member (bearer-auth) |
| `POST /people/review/triage` | "Clean up": list (dry run) / discard (`apply`) review cards no human could identify (bearer-auth) |

**Room reading (2026-11-29, `app/roomread.py`):** the house reads the room, it does not describe it.
On demand only (`GET /room/{zone}/look`), one frame of a room goes to the house's own local model
(the live Gemma with its vision file, `VISION_ROOM_READ_URL`, normally `http://127.0.0.1:8083`;
no second model) and comes back as a small reading in the model's own words: `que_pasa` (eight
words at most), `juntos`, `ritmo`. Skipped when nobody is seen, the camera is private, or the room
has no IP camera; a look younger than 15 s is reused. Callers: the listen service when it gathers
facts for a decision (`nlu/listen/engine.py` `room_look`) and the command reader on a question
about the house or its people (`nlu/move/house.py` `_looks`). A look younger than
`VISION_ROOM_READ_STALE_S` (120) also rides the hub digest as `activity_hint`, with the rule
table (`app/actions.py`) as the fallback. Looks are kept in `data/roomread.db`; frames are never
stored by it and never leave the box. There is no timer: `VISION_ROOM_READ_INTERVAL_S` (default 0)
turns background looks on. Do not force the answer into a list with a grammar: the model is not
shown a grammar's options and bends its answer to the nearest allowed word (measured: a street
photo read "cocinando o limpiando").

**Label everyone by default + surface faces (§6):** every detected person is
auto-labelled with a stable id (`guest:N`) + a friendly "Person N" label + a captured
face thumbnail. The dashboard People panel (Settings → Household) shows each face beside
its label so the **admin** (any authenticated member) can name them or link them to a
household member — those write endpoints are bearer-auth gated.

## Contracts (locked — §12)
1. **Declare** `stream` block — stored by the hub (`captureStreamDeclare`), read via `/get-devices`.
2. **Ingestion** — `homehub/<zone>/<cam>/person|occupancy`, `source:"device"`, `meta.identity` (§5.1).
3. **`EventMeta.identity`** — additive hub type (`server/src/clients/ingestion.ts`).
4. **Roster/enroll** — `/get-devices` + `/auth/users` via `HUB_SERVICE_TOKEN`; faces land HERE, not the hub.
5. **Salience** — push edges (`person_entered` …) vs pull (`occupancy`), gated in Node-RED `mqtt-to-agent`.

## Tests
```bash
.venv/bin/pip install pytest
.venv/bin/python -m pytest tests/      # pure-logic: occupancy debounce, gallery, mjpeg, retention, static-cams
```

## Validation spike (§2 image-quality go/no-go) — no firmware required

The service pulls any **MJPEG-over-HTTP** source, so you can validate the *whole box
pipeline* (detect → track → face → ID) against a known-good camera **before** investing
in ESP32-CAM firmware — the cheapest de-risk and the answer to DECISIONS #3.

> **Transport: HTTP MJPEG + RTSP/H.264.** The reader auto-selects by URL scheme
> (`app/rtsp.is_rtsp`): `http(s)://` → MJPEG (`app/mjpeg.py`, ESP32-CAM); `rtsp://` →
> H.264 decoded via OpenCV's FFmpeg backend (`app/rtsp.py`, Reolink/Amcrest/Dahua/Tapo/
> any ONVIF cam). RTSP needs opencv installed (reader) and, for codec-copy recording of
> the main stream, `ffmpeg` on PATH — see requirements.txt. **Dual-stream:** point the
> reader/detect stream at the cheap SUBSTREAM and give a `record_url` MAIN stream
> (recorded by codec-copy — full quality, ~zero CPU); see the two-URL form below.

Inject a non-declaring source two ways:

**A — `VISION_STATIC_CAMERAS` escape hatch (no hub write).** A comma-list of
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
  "id":"lab-cam","name":"camera","fw_version":"spike",
  "stream":{"proto":"mjpeg-http","port":81,"path":"/stream","snapshot":"/capture","res":"SVGA","fps":10}}'
curl -s http://127.0.0.1:8088/get-devices | jq '.[] | select(.deviceCategory=="camera")'
# the hub reads the IP from the request — declare FROM the cam's host, or assign zone/ip in the dashboard
```

Then with a real backend on (below), **[HUMAN/HW]** stand at realistic room
distance/angle/lighting and check `GET /vision/who_is_here` + the annotated
`GET /vision/stream/<id>`. Record the verdict in **DECISIONS.md #3**.

## M1/M2: enabling the real backends + the ROCm spike

Defaults run the `null`/CPU build (M0). To turn the brain on:

```bash
# M1 person-detect:  pip install ultralytics ; VISION_BACKEND=ultralytics
# M2 face ID:        pip install insightface onnxruntime ; VISION_FACE_BACKEND=insightface
#                    (Face-ID enroll in dashboard Settings → Household)
.venv/bin/pip install opencv-python-headless numpy   # frame decode + annotation
```

**ROCm spike (DECISIONS #2 — the one real engineering risk, mirrors the TTS ROCm
friction).** In a throwaway venv, try both runtimes and keep whichever loads a model
and runs one frame without exploding; record the winner + the working install line in
`requirements.txt`:
- **torch-ROCm** (ultralytics-native): `pip install --index-url
  https://download.pytorch.org/whl/rocm6.2 torch torchvision` → `VISION_DEVICE=cuda`
  (ROCm maps onto the cuda device string).
- **onnxruntime-ROCm** (export YOLO→ONNX): `VISION_ORT_PROVIDERS=ROCMExecutionProvider,CPUExecutionProvider`.
- **CPU fallback is valid** (`VISION_DEVICE=cpu`) — face stages are small; the backend
  falls back to `null` on import failure, so a bad ROCm day degrades to presence-less
  streaming, not a crash.

Then **[HUMAN/HW]** measure voice **TTFA with vision running** vs idle and tune
`VISION_DETECT_FPS` down until within target — record the cap + target in DECISIONS #1.
For the GPU path, uncomment `HIP_VISIBLE_DEVICES=0` + the `render`/`video` groups in
`homehub-vision.service` (mirror the TTS unit).

See **DECISIONS.md** for the open calls (GPU/ROCm, retention numbers, fusion, …),
each wired with a safe default. Biometrics stay on the box; the hub never holds them.
