---
title: Camera Vision — decisions and how identity, review and recording work
summary: vision-service's decisions as config knobs with their defaults, then how face identity stays clean, how the review queue is kept answerable, and which cameras record.
status: LIVE
owner: vision-service
updated: 2026-11-29
tags: [vision, camera, decisions]
---

# Camera Vision — decisions

Every human decision is a **config knob with a safe default**; each row says *where it plugs
in*, so changing it is a config edit.

| # | Decision | Default | Where it plugs in | What changing it takes |
|---|---|---|---|---|
| 1 | **GPU contention** — vision vs voice TTFA | `VISION_DETECT_FPS=5`, face-embed gated on new tracks, CPU backends | `app/camera.py` throttle + `app/config.py` `detect_fps` | Open: measure voice TTFA with vision on a GPU; set the FPS cap. Target "vision must not regress TTFA beyond X". **Measured 2026-12-01** with person+pose on GPU 1 (the voice card) and three people in view: Ming 1.26 → 1.30 s median, Whisper 0.29 → 0.51 s (the CPU was still busy with faces then; the two causes not separated). |
| 2 | **ROCm runtime** — torch-ROCm vs onnxruntime-ROCm | CPU (`VISION_DEVICE=cpu`) | `app/perception.py` `_UltralyticsDetector.device`, `_InsightFaceEngine` providers; `requirements.txt` | **2026-12-01, David: "move vision to the GPU".** `VISION_DEVICE=cuda` + `HIP_VISIBLE_DEVICES=1` (GPU 1; GPU 0 is Gemma's): torch 2.10.0+rocm7.0 (the TTS's build) in `.venv` (the CPU one kept as `.venv-cpu`). bus.jpg: yolov8s 31.9 → 12.7 ms, pose 16.1 → 11.6 ms, 0.9 GB on GPU 1; vision's CPU with people in view 10–19 → ~7.5 cores. Faces stay on CPU: AMD's `onnxruntime_rocm 1.22.1` (rocm-rel-7.0, cp312) needs MIOpen installed system-wide, which this box does not have (`sudo apt install miopen-hip`). |
| 3 | **ESP32-CAM image quality for ID** | open (presence works regardless) | `VISION_STATIC_CAMERAS` env (`hub_client.parse_static_cameras`) — pull any MJPEG-HTTP **or RTSP** source (reader selects by scheme, `app/rtsp.py`); dual-stream via a 2nd record URL | Stand at room distance in front of the cam and check `who_is_here`. If OV2640 ID is poor → point the roster (or a static entry) at a higher-res IP cam (1080p); use the dual-stream form for ID rooms (detect on substream, record main by codec-copy), and keep the ESP32-CAM for presence. |
| 4 | **Recording encode** — CPU libx264 vs GPU VAAPI/AMF | `VISION_REC_ENCODER=libx264` | `app/recorder.py` `_encode_args` | Measure CPU under load; set `VISION_REC_ENCODER=vaapi` (or `amf`) if it saturates AND doesn't starve the vision/LLM GPU. |
| 5 | **Retention numbers / disk cap** | `VISION_RETENTION_DAYS=5` (age-only, `DISK_CAP_GB=0`) | `app/config.py` + `app/retention.py` + `.env` | With a NAS: add a disk cap (or point `rec_dir` at the mount) if 5-day volume outgrows the box. |
| 6 | **At-rest encryption** of recordings | off (playback gated: **list = hub bearer `require_user`; clip bytes = signed short-TTL token**, `app/media_token.py`) | `app/recorder.py` output path | Decide if raw video at rest needs encryption; if so, encrypt the `recordings/` volume. |
| 7 | **Gallery storage** — vision-local vs memory-service | vision-local sqlite (`app/gallery.py`) | `app/gallery.py` db path | Keep biometrics on the box (recommended). Only move if there's a reason; don't put embeddings in the hub. |
| 8 | **Guest lifecycle** — cluster threshold, TTL, prompt-to-name | `GUEST_CLUSTER_THRESHOLD=0.5`, `GUEST_MIN_SIGHTINGS=3`, `GUEST_TTL_DAYS=30` | `app/config.py` + `app/gallery.py` cluster + `guests` route | Tune on real footage; add a TTL janitor for stale unnamed guests if needed. |
| 8a | **Who is a visitor** (David, 2026-12-16) | a guest a person named; a face nobody named is "someone" however often it returns (`Identity.passing`); a cluster merged into a named guest answers as that guest | `app/gallery.py` `resolve` | Counted over 14 days: 64 of 83 visitor events came from unnamed faces. An unnamed body too many in a room is the listener's count (`nlu/listen` `outsiders`). `GUEST_MIN_SIGHTINGS` now only picks what the review queue shows. |
| 8b | **Stays and the minute look** (David, 2026-12-16) | `VISION_ROOM_READ_INTERVAL_S=60`, `VISION_STAY_GAP_S=180`, `VISION_STAY_BLOCK_S=600`, `VISION_STAY_MIN_LOOKS=3`, `VISION_STAY_SHARE=0.6`, `VISION_ROOM_READ_KEEP_DAYS=70` | `app/roomread.py` `stays_of` + `GET /stays` | A reading a minute while a room has people replaces the earlier «no constant looking». Interval 0 turns it off. Re-measure the list of activities when a second room has a camera. |
| 8c | **The body carries the name** (David, 2026-12-16: «Make it real») | `VISION_BODY_BACKEND=osnet`, `VISION_BODY_BAR=0.95`, `VISION_BODY_PROOF_MIN=40`, `VISION_BODY_PROOF_N=300`, `VISION_BODY_PROOF_GAP_S=300`, `VISION_BODY_MARGIN=0.10`, `VISION_BODY_KEEP=80`, `VISION_BODY_SAME=0.92`, `VISION_BODY_TRY_S=2`, `VISION_BODY_LEARN_S=10`, `VISION_BODY_MIN_PX=96` | `app/body.py`, `camera._carry_bodies`, `GET /body` | A face names a person; the look of their body (OSNet-AIN on the GPU, `app/body.py`) keeps the name for the day when the face cannot be read (`via: "body"`). The bar he accepted on the plan page was 95 right in 100 when it names, measured before it ships. The measurement on kept video was not run, so the service measures itself on the live house: every face reading is first a check of what the look alone would have said, and the carry names nobody until 40 bodies would have been named and 95 in 100 rightly, and stops when that no longer holds. A face overrules a carried name and removes the look; looks are kept in memory for the day only. Not measured by the proof: an unnamed visitor who looks like a member. Off: `VISION_BODY_BACKEND=null`. README «The body carries the name». |
| 8d | **A voice names a body** (David, 2026-12-16: «Do 1, 2») | `VISION_VOICE_NAMES=on`, `VISION_VOICE_FRESH_S=15`, `VISION_VOICE_POLL_S=2` | `app/heard.py`, `camera._name_by_voice`, hub `GET /voice-presence` | One body the cameras cannot place, one member just heard in the room whom no camera places anywhere: the body takes the name (`via: "voice"`) and the body memory learns its look. Two unplaced bodies are never named this way. A face overrules it; `GET /body` counts how often faces agreed. Not covered: a member speaking from out of view while another person stands in it. README «A voice names a body». |
| 8e | **One person stays one person** (David, 2026-12-16: «Do 1, 2») | (no knob) | `app/occupancy.py` `_lost_unknown`, `_adoptable_named_ghost`, `update` | The head count is what tells family from visitors. A new unresolved track takes the place of an unresolved person the camera lost sight of on that pass; a named person lost that way is rejoined at the same spot; a face nobody can place is unresolved for the ledger and not a person of its own. Before: four or more people held at once in the kitchen during 33 of 59 occupied hours. README «One person stays one person». |
| 9 | **Enrollment endpoint owner** | **vision-service** (`POST /vision/faces/enroll`), hub stays biometrics-free | `app/routes/enroll.py` + dashboard Face-ID control | Hub only brokers identity (roster + token). |
| 10 | **Multi-camera scaling** | one daemon thread per stream; perception at `detect_fps` | `app/supervisor.py` + `app/camera.py` | If N grows large, consider an async task model or a worker pool; back-pressure lives in the worker. |
| 11 | **Identity fusion (face × voice)** | not fused | `app/occupancy.Identity` (shared envelope) + voice resolver (separate repo) | Design the rule: same person seen + heard in one zone → boost confidence / face confirms a low-confidence voiceprint. Both fill the same identity envelope, so fusion is a reconcile step, not new plumbing. |
| 12 | **Dashboard stream delivery** — MJPEG proxy vs HLS vs WebRTC | **MJPEG proxy** (`/vision/stream/<id>`); HLS also served (`/vision/hls/<id>/live.m3u8`) | `app/routes/streams.py` + `app/main.py` static mount; dashboard tile | Pick per deployment; both are wired. WebRTC is the low-latency option (most work). |
| 13 | **Event index → memory-service?** | vision-local only (events reach memory via MQTT) | `app/index_db.EventIndex._to_memory` (empty stub) | If the segment pointer must live in memory-service too, implement the POST in `_to_memory`. |
| 14 | **Camera zone assignment** — flash-time vs dashboard | dashboard-assigned (units interchangeable), static/.env IP cams included: they are proxy-declared to the hub each roster sync (`hub_client.declare_camera`), so their zone is a dashboard dropdown like any device; the `@zone@` in `VISION_STATIC_CAMERAS` is only the first-boot/hub-down fallback | hub `/devices-data-set` merges `zone`; roster carries it to the worker | No code change — assign zone in the dashboard after declare. |

## Identity quality
**Embeddings of small, blurry or turned-away faces are noise**, and noise folded into a profile
makes two members read alike. Four rules keep identity clean:
- **Identity abstains below the quality bar.** Engine-enforced det/pose/sharpness
  gates (`face_quality_reason`) + a size floor (`face_min_px`, applied AFTER the
  high-res rescue so far faces still get their main-stream upgrade). A gated-out
  face still counts for occupancy. Enrollment is stricter (`assess_enroll`:
  exactly-one-face, 110px, yaw≤30) and its 422s coach the guided flow.
- **Profiles are immutable anchor sets.** `anchors` table = individually-stored
  gated enroll embeddings; matching = top-2 anchor mean (one rogue anchor can't
  impersonate). Runtime never mutates anchors.
- **Silent folds must be earned.** Promotion = routing only (never writes `faces`);
  autoheal needs maturity (`min_sightings`/`min_span_s`/`min_coherence`) — never a
  single frame. Human review answers stay ungated.
- **A tripwire watches member-vs-member similarity.** `app/face_audit.py` (boot +
  every 6h, `GET /faces/health`, `POST /faces/audit`): max cross-anchor cosine
  ≥ 0.45 → SMEAR ALARM, all silent folds freeze (self-clears on a healthy pass);
  promotions are re-scored against anchors (detach < 0.30); a 24h cluster-churn signal.

## The review loop
A household member's "yes, it's me" answer compounds; the system never fights it:
- **Human confirms are sticky.** `guests.promoted_by` tags each promotion `human`
  (review flow) or `auto` (autoheal); NULL reads as human. The auditor detaches ONLY
  `auto` promotions.
- **A promotion must cohere to speak.** `resolve()` gates the promoted path on an
  absolute floor (`face_promoted_min_coherence`, 0.30): the LIVE face must resemble
  the member's anchors, not merely beat the other members on margin. A junk or blurry
  confirm therefore routes nothing. Promoted-only members (no anchors) are unaffected.
- **The auditor's detach is not a rejection.** `detach_cluster(reject=False)`: a low
  coherence score is statistical, not a human "not me", so it does not enter the
  cluster's `rejected` set.
- **A confirm clears a prior rejection.** `promote_guest` removes the member from the
  cluster's `rejected` set.
- **Unanswerable single blips aren't queued.** `review_queue` skips a
  seen-exactly-once cluster whose only crop has no locatable face — hidden until it
  recurs (its thumb self-heals then). The ledger `reinforced` flag records an ACTUAL fold.

## Review-queue triage — "Clean up"
Most cards in a long-untouched review queue are unanswerable (no detectable face, or a face
the live identity gate would refuse). Settings → People has a **Clean up** button next to
**Review** (`POST /people/review/triage`, auth-gated):
- **Same bar as the pipeline.** `perception.assess_thumb` re-judges the stored thumb
  with the LIVE gate (`face_min_det_score` / yaw / pitch / `face_min_sharpness`) plus
  the `face_min_px` floor; verdicts are `ok` / `no_face` / `too_small` /
  `low_confidence` / `off_angle` / `blurry`, and a card with no photo is `no_photo`.
  Not the enroll gate — that would flag most cards, identifiable faces included.
- **Cached, resumable, dry-run first.** Verdicts cache in `guests.thumb_quality`
  (NULL = unjudged; reset by the thumb-replacing UPDATE in `_cluster_guest`, so a
  self-healed thumb is re-judged). Judging costs ~0.26 s/thumb on CPU, so each call
  judges for `budget_s` (default 15 s) and reports `complete`/`pending`; the dashboard
  re-calls until complete, shows "N of M unidentifiable", and only then sends
  `apply: true`. The server refuses to apply on a partial scan.
- **Recurring people are never touched.** `face_triage_keep_sightings` (3): a cluster
  seen that often is a real visitor whose thumb self-heals on the next face-located
  sighting. Applying is plain `DELETE` — identical to the card's Discard button; a
  discarded person re-enters review with a fresh crop if seen again.
- **Null build judges nothing.** No engine → `thumb_assessor` returns None →
  `unjudged`, never discarded on a guess.

## Footage review + record scope
- **Record scope** = a camera archives footage **iff it declares an RTSP main stream**
  (`Camera.record_url`). `app/camera.py` builds the IP-cam fleet's recorder (codec-copy
  continuous) and gives every MJPEG-only cam a hard-off recorder (`mode="off"`).
  `status().records` surfaces this to the dashboard so only recording cams show a
  Recordings entry point.
- **Review routes** (`app/routes/recordings.py`): `GET /recordings/cameras` (recording
  cams + footage days) and `GET /recordings/{cam}/segments?start=&end=` are
  `require_user` bearer-gated; each segment carries its event markers +
  `GET /recordings/{cam}/clip/{seg_id}?token=` (Range-seekable `FileResponse`, path-
  traversal-guarded, gated by a signed short-TTL token from `app/media_token.py` so a
  `<video>` element with no Authorization header can still play member-only footage).
- **Index reads**: `index_db.segments_between` / `recording_days` / `segment_by_id`.
- **Dashboard**: Recordings lightbox (day chips → clip list with "who was present" →
  seekable `<video>`), reached from the camera live view when `records` is true.

## Firmware
The ESP32-CAM firmware lives in the standalone `devices` repo (`devices/camera`) and follows
`FIRMWARE_CONTRACT.md`: it declares with the `stream` block, serves `/stream` + `/capture`
on :81 and `/status` + `/control` on :80, and finds the hub by mDNS. The hub accepts the
declare (`captureStreamDeclare`).
