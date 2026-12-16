"""vision-service configuration — all env-driven, with decision-stub defaults.

Every human decision is a **config knob with a safe default**, so a decision is
"flip an env var", not "write code". See ../DECISIONS.md for the list and where
each plugs in.

The service ships runnable with the NULL perception backends (no torch / no ROCm),
exactly like the speaker-service's `stub` backend: the streaming, recording,
retention, roster-sync, MQTT-producer and dashboard plumbing all work; identity
lights up when a real backend is installed and selected.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field


def _b(name: str, default: bool) -> bool:
    return os.getenv(name, str(default)).strip().lower() in ("1", "true", "yes", "on")


def _f(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except ValueError:
        return default


def _i(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except ValueError:
        return default


HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(HERE, "data")


@dataclass
class Config:
    # ── service ──────────────────────────────────────────────────────────────
    port: int = field(default_factory=lambda: _i("VISION_PORT", 8130))

    # ── hub (roster + identity broker) ───────────────────────────────────────
    # The vision-service reads the camera roster (GET /get-devices) and the person
    # roster (GET /auth/users) using HUB_SERVICE_TOKEN — the same internal-caller
    # pattern voice uses (CLAUDE.md "Service token"). The hub never sees frames.
    hub_url: str = field(default_factory=lambda: os.getenv("HUB_URL", "http://127.0.0.1:8088").rstrip("/"))
    hub_service_token: str = field(default_factory=lambda: os.getenv("HUB_SERVICE_TOKEN", ""))
    roster_poll_s: float = field(default_factory=lambda: _f("VISION_ROSTER_POLL_S", 30.0))

    # ── §2 validation escape hatch (CAMERA_BRINGUP_PLAN §2, DECISIONS #3 go/no-go) ─
    # Pull a camera that has NOT declared to the hub — an MJPEG-HTTP IP cam, a laptop/USB
    # webcam served as MJPEG, or the bare ESP32-CAM before its firmware declares — so
    # the WHOLE box pipeline (detect → track → face → ID) can be validated for the
    # image-quality go/no-go BEFORE any firmware exists. Comma-list of `id@zone@url`
    # entries, e.g. "lab@sala@http://192.168.1.50:81/stream". The roster stays the
    # default source; these only fill ids the roster doesn't already carry. Empty by
    # default → roster is the only camera source.
    static_cameras: str = field(default_factory=lambda: os.getenv("VISION_STATIC_CAMERAS", ""))

    # ── RTSP transport (rtsp:// cameras — Reolink/Amcrest/Dahua/Tapo/ONVIF) ──────
    # The reader auto-selects RTSP vs HTTP-MJPEG by URL scheme (`app/rtsp.is_rtsp`). TCP
    # is the reliable default (UDP corrupts H.264 on busy Wi-Fi); raise the timeout for
    # flaky links. These apply only to rtsp:// sources. RTSP cameras need opencv installed
    # (the reader decodes via OpenCV's FFmpeg backend) + ffmpeg on PATH for codec-copy
    # recording of the main stream — see requirements.txt.
    rtsp_transport: str = field(default_factory=lambda: os.getenv("VISION_RTSP_TRANSPORT", "tcp"))
    rtsp_timeout_s: float = field(default_factory=lambda: _f("VISION_RTSP_TIMEOUT_S", 5.0))
    rtsp_max_read_misses: int = field(default_factory=lambda: _i("VISION_RTSP_MAX_READ_MISSES", 30))
    # Wall-clock deadman: if no frame decodes for this long the reader raises so the worker
    # reconnects — the count-based escape alone scales with the read timeout (each miss can
    # block a full rtsp_timeout_s inside cap.read()), not with real time.
    rtsp_stall_s: float = field(default_factory=lambda: _f("VISION_RTSP_STALL_S", 15.0))

    # ── ingestion (this service is its OWN MQTT producer — §5.2) ─────────────
    # Mirrors the hub's seam: publishes to homehub/<zone>/<camId>/<channel>, gated on
    # a live broker, fire-and-forget. Default ON; flip off for an isolated bring-up.
    ingestion_enabled: bool = field(default_factory=lambda: _b("VISION_INGESTION_ENABLED", True))
    mqtt_url: str = field(default_factory=lambda: os.getenv("MQTT_URL", "mqtt://127.0.0.1:1883"))

    # ── ONVIF control seam (CAMERA_ONVIF_CONTROL_PLAN — PTZ/imaging/events/clock) ─
    # The control seam lives HERE (plan §1): credentials are parsed from each camera's
    # existing rtsp:// stream URL (never a second secret store), capabilities are probed
    # per-camera (the C110s are fixed — events+imaging, no PTZ), and everything degrades
    # per-capability. Port 2020 is the Tapo/Mercusys family default; override globally
    # here (a per-camera override only gets built when a camera actually differs).
    onvif_enabled: bool = field(default_factory=lambda: _b("VISION_ONVIF_ENABLED", True))
    onvif_port: int = field(default_factory=lambda: _i("VISION_ONVIF_PORT", 2020))
    onvif_timeout_s: float = field(default_factory=lambda: _f("VISION_ONVIF_TIMEOUT_S", 6.0))
    # A continuous PTZ move is auto-stopped after its ttl; this caps the ttl a caller
    # may request (plan §2: never leave a continuous move running).
    ptz_max_ttl_s: float = field(default_factory=lambda: _f("VISION_PTZ_MAX_TTL_S", 2.0))
    # In-camera motion/tamper via PullPoint (plan §3). Default on; per-camera it only
    # activates when the capability probe says the camera actually emits events.
    onvif_events_enabled: bool = field(default_factory=lambda: _b("VISION_ONVIF_EVENTS_ENABLED", True))
    # 5s, not 10: the MC200 kills PullMessages sockets held ~10s+ on an idle scene
    # (verified live — 10s pulls churned the subscription every ~21s;
    # 3–5s pulls answer cleanly with an empty response).
    onvif_pull_timeout_s: float = field(default_factory=lambda: _f("VISION_ONVIF_PULL_TIMEOUT_S", 5.0))
    # Opt-in GPU/CPU saver: run the heavy perception pipeline only while the camera's
    # own motion detector says something moved (+ linger). Default OFF — always-on
    # detection stays the baseline; YOLO remains authoritative for *person*.
    detect_on_motion: bool = field(default_factory=lambda: _b("VISION_DETECT_ON_MOTION", False))
    motion_linger_s: float = field(default_factory=lambda: _f("VISION_MOTION_LINGER_S", 10.0))
    # WAN-blocked cameras can't NTP → push the box clock daily (plan §6). 0 disables.
    onvif_time_sync_h: float = field(default_factory=lambda: _f("VISION_ONVIF_TIME_SYNC_H", 24.0))

    # ── hub room-digest push (the hub fuses it into GET /state `rooms`) ──────────
    # Besides the MQTT producer (above, which feeds memory), we PUSH a
    # small per-zone occupancy+identity digest straight to the hub on every salient change, so
    # the hub can FUSE it (with ambient mic + PIR) into the `rooms` world-model the reader reads
    # on GET /state. Best-effort like ingestion: POST /perception, fire-and-forget, never throws
    # into perception, a no-op when the hub is down. Only resolved {id,name,class,confidence}
    # crosses — NEVER an embedding (biometrics stay on the box). Default ON; flip off to isolate.
    hub_push_enabled: bool = field(default_factory=lambda: _b("VISION_HUB_PUSH_ENABLED", True))

    # ── perception backends (§4.2, §11.1/§11.2 — the GPU/ROCm decisions) ─────
    # person/track: "null" (no detection) | "ultralytics" (YOLO+ByteTrack).
    # face: "null" (no ID) | "insightface" (SCRFD detect + ArcFace embed).
    # DECISION (§11.2): onnxruntime-ROCm vs torch-ROCm runtime — selected inside the
    # backend module; default install runs CPU/null so nothing is blocked on ROCm.
    backend: str = field(default_factory=lambda: os.getenv("VISION_BACKEND", "null"))
    face_backend: str = field(default_factory=lambda: os.getenv("VISION_FACE_BACKEND", "null"))
    detect_fps: float = field(default_factory=lambda: _f("VISION_DETECT_FPS", 5.0))  # §11.1 GPU lever
    person_conf: float = field(default_factory=lambda: _f("VISION_PERSON_CONF", 0.4))
    face_match_threshold: float = field(default_factory=lambda: _f("VISION_FACE_THRESHOLD", 0.35))
    # A live match must also BEAT the 2nd-best member by this margin — a 0.36-vs-0.34
    # face is ambiguous, not a match (ambiguity is how members cross-contaminate).
    face_match_margin: float = field(default_factory=lambda: _f("VISION_FACE_MATCH_MARGIN", 0.05))
    # Re-verify a track's cached household label every N seconds (0 disables): heals
    # tracker id-switches (two people cross → their labels swap and stick otherwise).
    face_reverify_s: float = field(default_factory=lambda: _f("VISION_FACE_REVERIFY_S", 20.0))

    # ── SCRFD face-detector sizing (the far/small-face levers) ────────────────
    # `det_size` is the square SCRFD works at: 640 (the insightface default) throws away
    # the detail that lets it find a DISTANT face; 1024–1280 recovers range at the cost of
    # more CPU per detected NEW track (SCRFD only runs on new/unmatched tracks at
    # detect_fps, so it's affordable). `det_thresh` is SCRFD's own confidence bar (its
    # default is 0.5) — lower it to keep weak far-face detections. `face_min_px` is the
    # identity size floor: a face whose bbox longest side is under this many pixels never
    # produces an IDENTITY embedding (0 = off). It is applied by the camera worker AFTER
    # the high-res upgrade pass — a small substream face still triggers the main-stream
    # re-embed (which usually lifts it past the floor); only what is STILL small after
    # that abstains. ArcFace works at 112×112: below ~70 source pixels the embedding is
    # measurably noise, and noise averaged into a profile makes two members read alike
    # and swap names.
    face_det_size: int = field(default_factory=lambda: _i("VISION_FACE_DET_SIZE", 1024))
    face_det_thresh: float = field(default_factory=lambda: _f("VISION_FACE_DET_THRESH", 0.4))
    face_min_px: int = field(default_factory=lambda: _i("VISION_FACE_MIN_PX", 72))

    # ── identity-grade quality gate ───────────────────────────────────────────
    # Embeddings of blurry / turned-away / low-confidence faces are noise: measured on
    # the live capture ledger, one person's own enroll burst agreed with itself at only
    # cos ~0.2, and averaging hundreds of such vectors converged two members' centroids
    # onto the shared "average junk" direction (david-vs-ana 0.702) — the swap engine.
    # A face below ANY of these bars still counts for occupancy ("someone is here") but
    # ABSTAINS from identity: no member match, no guest cluster, no fold, no enroll.
    # Gates are enforced inside the face engine (det/pose/sharpness are intrinsic to
    # the face) except size, which the camera owns (see face_min_px above).
    face_min_det_score: float = field(default_factory=lambda: _f("VISION_FACE_MIN_DET_SCORE", 0.55))
    face_max_yaw: float = field(default_factory=lambda: _f("VISION_FACE_MAX_YAW", 45.0))
    face_max_pitch: float = field(default_factory=lambda: _f("VISION_FACE_MAX_PITCH", 35.0))
    # Sharpness = Laplacian variance of the gray face crop (downscale-only to ≤112px so
    # the number is comparable across sizes). Well-lit sharp faces read hundreds; motion
    # blur / defocus reads single digits to ~25.
    face_min_sharpness: float = field(default_factory=lambda: _f("VISION_FACE_MIN_SHARPNESS", 30.0))
    # Enrollment samples are ground truth (the anchor set every identity decision leans
    # on), so the enroll gate is STRICTER than the live gate — and it must reject with
    # an actionable reason so the guided flow can coach instead of silently accepting a
    # profile-view 87px face as "who david is" (that literally happened).
    enroll_min_px: int = field(default_factory=lambda: _i("VISION_ENROLL_MIN_PX", 110))
    enroll_min_det_score: float = field(default_factory=lambda: _f("VISION_ENROLL_MIN_DET_SCORE", 0.65))
    enroll_max_yaw: float = field(default_factory=lambda: _f("VISION_ENROLL_MAX_YAW", 30.0))
    enroll_max_pitch: float = field(default_factory=lambda: _f("VISION_ENROLL_MAX_PITCH", 25.0))
    enroll_min_sharpness: float = field(default_factory=lambda: _f("VISION_ENROLL_MIN_SHARPNESS", 60.0))
    # Review-queue triage ("Clean up" in Settings → People): re-judges every queued
    # cluster's stored thumbnail against the LIVE gate above (+ face_min_px) and
    # offers to discard the ones no human could identify either — no detectable
    # face, too small, too blurry, turned away, low detector confidence. A cluster
    # seen at least this many times is a recurring person and is always kept (its
    # thumb self-heals on the next face-located sighting). Measured on a
    # 797-card backlog: 300 no-face + 227 gate failures, 11 recurring clusters.
    face_triage_keep_sightings: int = field(default_factory=lambda: _i("VISION_FACE_TRIAGE_KEEP_SIGHTINGS", 3))
    # A member's profile is their ANCHOR SET: individually-stored, immutable enroll
    # embeddings; matching scores against the top-k nearest anchors, and nothing that
    # happens at runtime (matches, promotions, autoheal) ever mutates them. The cap
    # keeps the newest N anchors (matching cost + one stale look shouldn't dominate).
    face_anchor_cap: int = field(default_factory=lambda: _i("VISION_FACE_ANCHOR_CAP", 60))

    # Online reinforcement (§4.3): on a confident, UNAMBIGUOUS household match, fold the
    # live embedding into that member's centroid so passive recognition self-improves
    # day-to-day (no manual re-enroll). Gated strictly to prevent drift: the match must
    # clear `reinforce_threshold` (deliberately > the match threshold) AND beat the
    # 2nd-best member by `reinforce_margin` (so a look-alike can't pull a centroid), and
    # the running-mean weight is capped at `reinforce_cap` so no single frame dominates
    # (it becomes a gentle EMA once a member is well-established).
    face_reinforce: bool = field(default_factory=lambda: _b("VISION_FACE_REINFORCE", True))
    face_reinforce_threshold: float = field(default_factory=lambda: _f("VISION_FACE_REINFORCE_THRESHOLD", 0.5))
    face_reinforce_margin: float = field(default_factory=lambda: _f("VISION_FACE_REINFORCE_MARGIN", 0.08))
    face_reinforce_cap: int = field(default_factory=lambda: _i("VISION_FACE_REINFORCE_CAP", 50))

    # ── T0 activity: dwell + speed (VISION_CONTEXT_TIERS_PLAN §2 — no model) ──
    # Zone activity is classified from data the tracker already has: `passing` when
    # dwell is short OR the speed EMA is above the bar; `settled` past the settle
    # dwell at low speed; `lingering` between. Speed is in frame-widths/s.
    activity_pass_dwell_s: float = field(default_factory=lambda: _f("VISION_ACTIVITY_PASS_DWELL_S", 20.0))
    activity_settle_dwell_s: float = field(default_factory=lambda: _f("VISION_ACTIVITY_SETTLE_DWELL_S", 60.0))
    activity_speed_fws: float = field(default_factory=lambda: _f("VISION_ACTIVITY_SPEED_FWS", 0.25))
    # Occupied-zone digest heartbeat: activity/dwell changes with no salient edge still
    # reach the hub within this period (and keep the hub's vision TTL fresh). Edges
    # remain the primary push; this is NOT per-frame spam.
    digest_heartbeat_s: float = field(default_factory=lambda: _f("VISION_DIGEST_HEARTBEAT_S", 30.0))

    # ── T2a activity hints: context rules (plan §4.2a — no model, digest-build only) ─
    # zone-kind × dwell × posture × hour → a hedged activity HINT on the digest
    # ("making breakfast or coffee"). Pure code over T0/T1 fields, evaluated only when
    # a digest is built (never per frame). Flag off = the tier's §8 kill switch.
    hints_enabled: bool = field(default_factory=lambda: _b("VISION_ACTIVITY_HINTS", True))
    # Zone-name → kind overrides, "zone=kind,zone2=kind" (kinds: kitchen|dining|living|
    # office|bedroom|entrance|bathroom). The built-in es/en synonym table covers the
    # common names; this knob exists for zones the table can't guess ("cueva=office").
    zone_kinds: str = field(default_factory=lambda: os.getenv("VISION_ZONE_KINDS", ""))
    # Hint hysteresis: a fired hint survives brief rule dropouts (a posture flicker, one
    # `moving` snapshot) for this long while the zone stays occupied. An emptied zone or
    # a DIFFERENT fired hint clears/replaces it immediately.
    hint_hold_s: float = field(default_factory=lambda: _f("VISION_HINT_HOLD_S", 30.0))

    # ── Room reading (app/roomread.py): a local model that can see reads each occupied room ─
    # Empty URL = off (the rule-table hint above is then the only activity hint). The URL is an
    # OpenAI-compatible llama-server with image input: the live house model (:8083, Gemma + its vision file).
    room_read_url: str = field(default_factory=lambda: os.getenv("VISION_ROOM_READ_URL", ""))
    # The model server keeps one set of instructions ready per place, and every caller names its own
    # (nlu/gemma.py lists them). A look is a picture and never repeats, so it goes to the place kept for that: 4.
    # -1 = name none (the server then takes whichever place was used least, pushing out its instructions).
    room_read_slot: int = field(default_factory=lambda: _i("VISION_ROOM_READ_SLOT", -1))
    # Background looks per occupied room, every N seconds: what the stays are built from. 0 = none:
    # looks happen only on demand (GET /room/{zone}/look), and no stay is kept.
    room_read_interval_s: float = field(default_factory=lambda: _f("VISION_ROOM_READ_INTERVAL_S", 60.0))
    # A look older than this is not the room's state.
    room_read_stale_s: float = field(default_factory=lambda: _f("VISION_ROOM_READ_STALE_S", 120.0))
    # The looks are kept as long as the pattern finder looks back (eight weeks) and a little more.
    room_read_keep_days: float = field(default_factory=lambda: _f("VISION_ROOM_READ_KEEP_DAYS", 70.0))
    # Stays (roomread.stays_of): looks within `gap` are one stretch of a room in use; a stretch is cut
    # into blocks of `block`; a block takes the activity that at least `min_looks` looks and `share`
    # of its looks name. Measured 2026-12-16: 22 of 22 blocks agree between their two halves.
    stay_gap_s: float = field(default_factory=lambda: _f("VISION_STAY_GAP_S", 180.0))
    stay_block_s: float = field(default_factory=lambda: _f("VISION_STAY_BLOCK_S", 600.0))
    stay_min_looks: int = field(default_factory=lambda: _i("VISION_STAY_MIN_LOOKS", 3))
    stay_share: float = field(default_factory=lambda: _f("VISION_STAY_SHARE", 0.6))

    # ── T1 posture: pose → body state (plan §3 — CPU, motion-gated, cost-gated) ─
    # "null" ships the tier dark; "ultralytics" runs yolov8n-pose on the SAME cadence
    # as detect, only on frames that already have person tracks. `pose_every_n` is the
    # §3 cost-gate lever: N>1 runs pose every Nth detect frame (posture changes slowly).
    pose_backend: str = field(default_factory=lambda: os.getenv("VISION_POSE_BACKEND", "null"))
    pose_every_n: int = field(default_factory=lambda: _i("VISION_POSE_EVERY_N", 1))
    pose_min_kp_conf: float = field(default_factory=lambda: _f("VISION_POSE_MIN_KP_CONF", 0.3))
    # Posture debounce: a NEW posture must hold this long before it replaces the
    # committed one. A partial bbox at frame-exit reads "lying" for a few frames and
    # would otherwise flap the digest (and drop a T2a hint). The first read commits
    # immediately (nothing to protect yet).
    posture_stable_s: float = field(default_factory=lambda: _f("VISION_POSTURE_STABLE_S", 10.0))
    # Fall-shaped alert (§3): `lying` outside these zones for longer than the dwell bar
    # emits one posture_alert edge per episode. Alert-only — no autonomy attached.
    lying_ok_zones: str = field(default_factory=lambda: os.getenv(
        "VISION_LYING_OK_ZONES", "bedroom,recamara,cuarto,living,sala"))
    lying_alert_dwell_s: float = field(default_factory=lambda: _f("VISION_LYING_ALERT_DWELL_S", 60.0))

    # ── occupancy debounce (§4.3 / §8 — fire once per arrival, not per frame) ─
    enter_frames: int = field(default_factory=lambda: _i("VISION_ENTER_FRAMES", 3))   # consecutive hits → present
    leave_grace_s: float = field(default_factory=lambda: _f("VISION_LEAVE_GRACE_S", 6.0))  # gone this long → track expires
    rewake_cooldown_s: float = field(default_factory=lambda: _f("VISION_REWAKE_COOLDOWN_S", 30.0))  # re-arm window
    # Identity-level hysteresis (the presence LEDGER — see occupancy.py). Detector
    # dropouts on seated people re-form tracks 30–170s later, which without the ledger
    # emits false enter/leave edges. `leave_confirm_s`: a vanished
    # person goes pending-left silently and person_left only emits after this much
    # continuous absence (a return inside the window heals with ZERO edges; 0 =
    # per-track behaviour). `identify_settle_s`: a NEW unresolved (unknown) presence
    # holds its entered edge this long so the face can resolve first — a flap-heal or
    # a short-lived detection blip then never wakes anyone (0 = announce instantly).
    leave_confirm_s: float = field(default_factory=lambda: _f("VISION_LEAVE_CONFIRM_S", 120.0))
    identify_settle_s: float = field(default_factory=lambda: _f("VISION_IDENTIFY_SETTLE_S", 8.0))

    # ── position-anchored identity persistence (SMART_FACE_ID — the stillness fix) ─
    # YOLO drops a seated/still person (measured 30–170s), and the re-detection comes
    # back a fresh unknown → the ledger overcounts ("David + 1 guest + 1 more" when
    # David is alone). Physics we exploit: a body lost to STILLNESS has not moved, so
    # the next detection at the SAME spot is the same person. A named ghost that went
    # pending-left with a *dropout* signature (still + mid-frame, NOT walking out at a
    # frame edge) is adopted by a new unresolved track on the same camera whose bbox
    # overlaps its remembered position — provisionally (`assumed`, confidence capped),
    # verified for free when a face reads again on that track. Overlap voids assumptions
    # (the false-ID case); the mmWave/PIR sensor — not vision — owns whether the room is
    # still occupied. `assume_identity` is the kill switch (gates BOTH adoption and the
    # sensor-hold); off = the 120s-ghost-then-left behaviour.
    assume_identity: bool = field(default_factory=lambda: _b("VISION_ASSUME_IDENTITY", True))
    # Position gate for adoption: the new track's bbox must overlap the ghost's last
    # remembered bbox at IoU ≥ assume_min_iou, OR its center must sit within
    # assume_radius_fw (width-normalized, isotropic units — same space as norm_cx/cy) of
    # the ghost's. Either is enough (a re-detected still person's box wanders a little).
    assume_min_iou: float = field(default_factory=lambda: _f("VISION_ASSUME_MIN_IOU", 0.3))
    assume_radius_fw: float = field(default_factory=lambda: _f("VISION_ASSUME_RADIUS_FW", 0.15))
    # Exit signature: a track whose last speed ≥ activity_speed_fws AND whose center is
    # within this margin of a frame boundary *walked out* — its ghost is NOT adopted or
    # sensor-held (the person really left). Everything else is a stillness dropout.
    edge_exit_margin_fw: float = field(default_factory=lambda: _f("VISION_EDGE_EXIT_MARGIN_FW", 0.06))
    # Assumed identity is a hypothesis, not a read: confidence is capped at assume_conf_cap
    # the moment we adopt/hold, then decays linearly to assume_conf_floor by assume_max_s
    # of coasting on position without a face — the longer we go unverified, the less sure.
    assume_conf_cap: float = field(default_factory=lambda: _f("VISION_ASSUME_CONF_CAP", 0.5))
    assume_conf_floor: float = field(default_factory=lambda: _f("VISION_ASSUME_CONF_FLOOR", 0.2))
    assume_max_s: float = field(default_factory=lambda: _f("VISION_ASSUME_MAX_S", 3600.0))
    # After a mismatch (an adopted track's face resolves to someone ELSE), the wrongly
    # assumed entry reverts to pending-left and is barred from re-adoption/re-hold for
    # this long — so it can't immediately re-grab the very track that disproved it.
    adopt_block_s: float = field(default_factory=lambda: _f("VISION_ADOPT_BLOCK_S", 60.0))
    # Overlap taint (the "2 people cross → drop assumptions" rule): two person boxes
    # overlapping past overlap_taint_iou taint BOTH tracks — force-reverify their cached
    # labels (heals a ByteTrack id-swap in ~1s instead of waiting face_reverify_s) and
    # bar them from ghost adoption. Taint clears on a decisive recheck or after
    # taint_max_s with no further overlap.
    overlap_taint_iou: float = field(default_factory=lambda: _f("VISION_OVERLAP_TAINT_IOU", 0.35))
    taint_max_s: float = field(default_factory=lambda: _f("VISION_TAINT_MAX_S", 300.0))
    # The ledger's sensor-hold trusts a zone_occupied reading only this fresh; older →
    # treated as None (no corroboration → the sensorless 120s behaviour). The worker
    # injects zone_presence.occupied(zone), which is itself already staleness-gated.
    zone_sensor_stale_s: float = field(default_factory=lambda: _f("VISION_ZONE_SENSOR_STALE_S", 30.0))
    # Frame-independent occupancy reaper period: an idle pipeline delivers no frames, so
    # a dedicated thread (app/reaper.py) calls tracker.reap() this often — otherwise
    # ghosts would stay in /occupancy — pure in-memory, cheap; keep it well under
    # leave_confirm_s so expiries land on time. 0 disables (frame-driven only).
    occupancy_reap_s: float = field(default_factory=lambda: _f("VISION_OCCUPANCY_REAP_S", 15.0))

    # ── recording (§9) ───────────────────────────────────────────────────────
    # mode: "off" | "continuous" | "gated" | "hybrid" (§9.2; hybrid is the rec default).
    # encoder: "libx264" (CPU, the default) | "vaapi"/"amf" (GPU — DECISION §9.1/§11.4).
    rec_mode_default: str = field(default_factory=lambda: os.getenv("VISION_REC_MODE", "hybrid"))
    rec_encoder: str = field(default_factory=lambda: os.getenv("VISION_REC_ENCODER", "libx264"))
    rec_dir: str = field(default_factory=lambda: os.getenv("VISION_REC_DIR", os.path.join(DATA, "recordings")))
    hls_dir: str = field(default_factory=lambda: os.getenv("VISION_HLS_DIR", os.path.join(DATA, "hls")))
    # Playback scrub thumbnails (extracted on demand from segments, disk-cached).
    thumb_dir: str = field(default_factory=lambda: os.getenv("VISION_THUMB_DIR", os.path.join(DATA, "thumbs")))
    segment_seconds: int = field(default_factory=lambda: _i("VISION_SEGMENT_SECONDS", 300))  # 5-min archive segments
    preroll_seconds: float = field(default_factory=lambda: _f("VISION_PREROLL_SECONDS", 12.0))  # gated ring buffer
    rec_fps: int = field(default_factory=lambda: _i("VISION_REC_FPS", 10))

    # ── retention janitor (§9.3 — mandatory; never wedge the disk) ───────────
    # DECISION (§9.6/§11.4): exact numbers from a MEASURED day. Defaults are placeholders.
    retention_days: int = field(default_factory=lambda: _i("VISION_RETENTION_DAYS", 5))
    disk_cap_gb: float = field(default_factory=lambda: _f("VISION_DISK_CAP_GB", 0.0))  # 0 = no cap (age-only)
    janitor_interval_s: float = field(default_factory=lambda: _f("VISION_JANITOR_INTERVAL_S", 600.0))

    # ── privacy mode (per-camera "stop watching NOW" — see app/privacy.py) ───
    # Persisted set of private cam ids; must survive restarts, so it's a file in
    # DATA next to the gallery/index DBs, not an env flag.
    privacy_file: str = field(default_factory=lambda: os.getenv("VISION_PRIVACY_FILE", os.path.join(DATA, "privacy.json")))

    # ── the body carries the name (app/body.py) ──────────────────────────────
    # A face names a person; the look of their body keeps that name for the day when the
    # face cannot be read. "osnet" turns it on (torch, on VISION_DEVICE); "null" is off.
    body_backend: str = field(default_factory=lambda: os.getenv("VISION_BODY_BACKEND", "null"))
    body_model: str = field(default_factory=lambda: os.getenv("VISION_BODY_MODEL", os.path.join(HERE, "osnet_ain_x1_0_msmt17.pth")))
    # The proof: each time a face names a body, the house first writes down what the look
    # alone would have said, from looks at least body_proof_gap_s old. The carry names
    # nobody until, over the last body_proof_n of those, there is a score from which at
    # least body_proof_min bodies were named and body_bar of them rightly.
    body_proof_file: str = field(default_factory=lambda: os.getenv("VISION_BODY_PROOF_FILE", os.path.join(DATA, "bodyproof.json")))
    body_bar: float = field(default_factory=lambda: _f("VISION_BODY_BAR", 0.95))
    body_proof_min: int = field(default_factory=lambda: _i("VISION_BODY_PROOF_MIN", 40))
    body_proof_n: int = field(default_factory=lambda: _i("VISION_BODY_PROOF_N", 300))
    body_proof_gap_s: float = field(default_factory=lambda: _f("VISION_BODY_PROOF_GAP_S", 300.0))
    # A body close to two people is nobody's: the best must lead the next by this much.
    body_margin: float = field(default_factory=lambda: _f("VISION_BODY_MARGIN", 0.10))
    # Looks kept per person for the day, and how alike a new look must be to an old one
    # to add nothing (the memory keeps a person's different looks, not one look many times).
    body_keep: int = field(default_factory=lambda: _i("VISION_BODY_KEEP", 80))
    body_same: float = field(default_factory=lambda: _f("VISION_BODY_SAME", 0.92))
    # How often a body nobody named is tried, and how often a named one is learned from.
    body_try_s: float = field(default_factory=lambda: _f("VISION_BODY_TRY_S", 2.0))
    body_learn_s: float = field(default_factory=lambda: _f("VISION_BODY_LEARN_S", 10.0))
    # The smallest box (its height, in pixels of the frame) whose look is read.
    body_min_px: int = field(default_factory=lambda: _i("VISION_BODY_MIN_PX", 96))

    # ── a voice names a body (app/heard.py) ──────────────────────────────────
    # One body the cameras cannot place, one member just heard in the room: the body is theirs.
    voice_names: bool = field(default_factory=lambda: _b("VISION_VOICE_NAMES", True))
    # How old a recognised voice may be and still name a body, and how often the hub is asked.
    voice_fresh_s: float = field(default_factory=lambda: _f("VISION_VOICE_FRESH_S", 15.0))
    voice_poll_s: float = field(default_factory=lambda: _f("VISION_VOICE_POLL_S", 2.0))
    voice_record_file: str = field(default_factory=lambda: os.getenv("VISION_VOICE_RECORD_FILE", os.path.join(DATA, "voicenames.json")))

    # ── gallery + guests (§4.3 / §11.6 / §11.7 — biometrics stay on the box) ─
    gallery_db: str = field(default_factory=lambda: os.getenv("VISION_GALLERY_DB", os.path.join(DATA, "gallery.db")))
    index_db: str = field(default_factory=lambda: os.getenv("VISION_INDEX_DB", os.path.join(DATA, "index.db")))
    face_dim: int = field(default_factory=lambda: _i("VISION_FACE_DIM", 512))  # ArcFace buffalo_l = 512-d
    guest_cluster_threshold: float = field(default_factory=lambda: _f("VISION_GUEST_CLUSTER_THRESHOLD", 0.5))
    guest_min_sightings: int = field(default_factory=lambda: _i("VISION_GUEST_MIN_SIGHTINGS", 3))  # surface to review
    guest_ttl_days: int = field(default_factory=lambda: _i("VISION_GUEST_TTL_DAYS", 30))

    # ── on-demand high-res sampling (the far-face accuracy lever) ─────────────
    # Detect/track stays on the cheap substream; when a NEW track's face is found but
    # SMALL (under min_face_px on the substream — the noisy-embedding zone that seeded
    # 146 clusters for 3 people), ONE full-res frame is fetched from the camera's main
    # source and the face re-embedded from it. ArcFace normalizes to 112×112, so
    # ~110px-wide faces gain nothing (near cams skip this entirely) while a 50px face
    # doubling to 100px is the difference between cluster fodder and a clean match.
    # Near-zero continuous cost: fires only on new/re-verified tracks, rate-limited per
    # camera, and only cameras with a dual-stream main (`record_url`) participate.
    # Source order: declared snapshot URL → ONVIF GetSnapshotUri (probed once; the
    # C110 faults on it — verified) → one-frame RTSP grab of the main
    # stream. Repeated failures (e.g. the camera caps concurrent RTSP sessions) mark
    # the sampler degraded: substream embeddings pass through unchanged and retries
    # slow to 10× the interval, so a broken source can never starve recognition.
    highres_enabled: bool = field(default_factory=lambda: _b("VISION_HIGHRES_ENABLED", True))
    highres_min_face_px: int = field(default_factory=lambda: _i("VISION_HIGHRES_MIN_FACE_PX", 90))
    highres_interval_s: float = field(default_factory=lambda: _f("VISION_HIGHRES_INTERVAL_S", 3.0))

    # ── capture ledger (identity-pollution insurance) ─────────────────────────
    # The gallery centroids are running means: once an embedding is folded into a
    # member it can never be exactly recovered (reinforce folds especially). This
    # ledger permanently archives every face crop + embedding behind an identity
    # decision — plain JPEGs on disk grouped per identity, indexed (with the exact
    # embedding) in the gallery DB — so the household can always review the raw
    # ingredients and REBUILD any member's profile from curated ones
    # (tools/rebuild_profile.py). No retention on purpose (crops are ~10 KB; a busy
    # week is a few MB). Dir default "" = a `captures/` folder next to the gallery DB.
    captures_enabled: bool = field(default_factory=lambda: _b("VISION_CAPTURES_ENABLED", True))
    captures_dir: str = field(default_factory=lambda: os.getenv("VISION_CAPTURES_DIR", ""))
    # Longest side of the stored face/person crops (ledger + review cards). Display
    # and archive only — embeddings are computed from the live frame BEFORE the crop
    # is downscaled, so this knob buys reviewability/re-embeddability, never accuracy.
    # 480 ≈ 30 KB/crop vs 220px ≈ 10 KB: cheap insurance that the archived ingredient
    # is comfortably judgeable by a human and re-embeddable if its ledger row is lost.
    capture_crop_px: int = field(default_factory=lambda: _i("VISION_CAPTURE_CROP_PX", 480))

    # ── review tiers (self-healing gallery — how a guest cluster resolves) ───
    # Each unpromoted cluster is scored against the household centroids and lands in
    # one of three tiers:
    #   score ≥ autoheal_threshold (+margin) → "definitely them": silently merged into
    #     that member, never shown to anyone (same strictness posture as reinforce).
    #   score ≥ suggest_threshold            → "probably them": surfaced as an
    #     "Is this you?" card addressed to that member only.
    #   below                                 → unknown: surfaced to every member.
    # A member answering "No" is recorded per-cluster and permanently blocks both
    # suggesting AND auto-healing that cluster into them.
    face_autoheal_threshold: float = field(default_factory=lambda: _f("VISION_FACE_AUTOHEAL_THRESHOLD", 0.5))
    face_autoheal_margin: float = field(default_factory=lambda: _f("VISION_FACE_AUTOHEAL_MARGIN", 0.08))
    face_suggest_threshold: float = field(default_factory=lambda: _f("VISION_FACE_SUGGEST_THRESHOLD", 0.2))
    # Camera profile photos: a face the cameras matched to a member may become one more
    # anchor of that member, so the profile also holds how they look FROM the cameras.
    # Never automatic: the photo is offered in the review queue and added on a person's
    # yes. A candidate is judged against the ENROLMENT anchors alone (score + margin), so
    # camera anchors can never vouch for more camera anchors.
    face_camera_anchor_threshold: float = field(default_factory=lambda: _f("VISION_FACE_CAMERA_ANCHOR_THRESHOLD", 0.45))
    face_camera_anchor_margin: float = field(default_factory=lambda: _f("VISION_FACE_CAMERA_ANCHOR_MARGIN", 0.12))
    face_camera_anchor_max: int = field(default_factory=lambda: _i("VISION_FACE_CAMERA_ANCHOR_MAX", 12))      # per member
    face_camera_anchor_offer: int = field(default_factory=lambda: _i("VISION_FACE_CAMERA_ANCHOR_OFFER", 3))   # cards per member at a time
    face_camera_anchor_days: int = field(default_factory=lambda: _i("VISION_FACE_CAMERA_ANCHOR_DAYS", 21))    # how far back to look
    # Autoheal MATURITY: a cluster must earn the right to be silently folded into an
    # identity — never promote a single frame (a single-sighting cluster is
    # a junk embedding that would wear a member's name).
    # A cluster is eligible only when it has enough sightings, spread over enough
    # wall-clock time (a 20-frame burst of one bad angle is still one look), and its
    # recorded captures agree with its own centroid (internal coherence — a cluster
    # that is a grab-bag of different faces must go to the human review queue, not
    # silently become somebody). The human "Is this you?" flow is NOT gated: a
    # deliberate answer beats maturity.
    face_autoheal_min_sightings: int = field(default_factory=lambda: _i("VISION_FACE_AUTOHEAL_MIN_SIGHTINGS", 5))
    face_autoheal_min_span_s: float = field(default_factory=lambda: _f("VISION_FACE_AUTOHEAL_MIN_SPAN_S", 600.0))
    face_autoheal_min_coherence: float = field(default_factory=lambda: _f("VISION_FACE_AUTOHEAL_MIN_COHERENCE", 0.45))
    # A PROMOTED cluster only ANSWERS as its member when the LIVE face still coheres
    # with that member's anchors at least this much. The promotion is a routing hint
    # ("this cluster is David"), but a promoted cluster's centroid can drift as it
    # absorbs new sightings, and a junk-embedding cluster the human confirmed from a
    # blurry card carries no real identity signal — without this floor either one
    # stamps the member's name on WHOEVER walks past (measured: 11% of
    # promoted-path hits were noise faces scoring <0.20 vs the member's anchors). Below
    # the floor we answer as an anonymous sighting instead. Set at the auditor's
    # detach bar: a live face too weak to keep the promotion is too weak to speak for
    # it. Well under face_match_threshold, so the legit far/angled camera (the whole
    # reason the promoted path exists, ~0.30–0.42 vs anchors) still resolves.
    face_promoted_min_coherence: float = field(default_factory=lambda: _f("VISION_FACE_PROMOTED_MIN_COHERENCE", 0.30))

    # ── gallery audit + smear alarm (app/face_audit.py — the tripwire) ────────
    # Profile pollution shows in one number: how similar two members' profiles read
    # (two different people sit at cos ~0.0–0.25). The auditor recomputes it on a schedule; at/above the alarm bar
    # it FREEZES every silent fold (autoheal live + read paths) and logs loudly —
    # distinct people sit ~0.0–0.3 apart, so 0.45 means cross-contamination, and
    # folding more would only deepen it. The freeze self-clears when a later audit
    # measures healthy again (post cleanup/re-enroll). The auditor also re-scores
    # every member promotion against the member's ANCHORS and detaches clusters that
    # do not cohere (back to the review queue, re-heal blocked), and reports
    # 24h cluster churn (a 3-person house creating 150 clusters/day = mush signal).
    face_audit_interval_s: float = field(default_factory=lambda: _f("VISION_FACE_AUDIT_INTERVAL_S", 21600.0))
    face_smear_alarm_cos: float = field(default_factory=lambda: _f("VISION_FACE_SMEAR_ALARM_COS", 0.45))
    face_audit_detach_below: float = field(default_factory=lambda: _f("VISION_FACE_AUDIT_DETACH_BELOW", 0.30))
    face_churn_warn_24h: int = field(default_factory=lambda: _i("VISION_FACE_CHURN_WARN_24H", 30))

    def __post_init__(self) -> None:
        for d in (DATA, self.rec_dir, self.hls_dir, self.thumb_dir):
            os.makedirs(d, exist_ok=True)


cfg = Config()
