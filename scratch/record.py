"""Recording on movement, kept forever.

Three threads:

- `motion` compares each live frame with the one before it, small and grey; the share of the picture that changed is
  the movement. At or over MOTION_SHARE the room is moving, and the second is noted in `moves`.
- `recorder` keeps one ffmpeg writing the camera's full stream into 10-second pieces in `buffer/`, all the time: the
  video copied as the camera sends it (no re-encode), the sound made AAC. The camera sends a whole frame every 2 s,
  so a piece always starts clean.

  The camera's timestamps jump back about 340 ms and forward about 420 ms every second or so. Written straight to a
  segment muxer, ffmpeg clamps the backward jumps: about 6 frames share one time, then a 420 ms hole, and the clip
  stutters (measured 2026-12-18: 73 holes over 100 ms in 70 s). Written through `-f tee`, as the old recorder did,
  the same stream comes out even (0 shared times, 1 hole a piece). The sound is re-timed from its sample count
  (`asetpts=N/SR/TB`): its own timestamps had the same jumps (a third of the packets sharing a time, also in the old
  recordings); re-timed, every packet is 128 ms after the last and a 20 s clip stays within 0.1 s of the video.
- `keeper` decides each finished piece once BEFORE_S has passed after it: kept when movement was seen from BEFORE_S
  before it to AFTER_S after it, otherwise deleted. Kept pieces gather in `pending/`; the first piece not kept closes
  them into one clip, joined without re-encoding, `clips/<day>/<HHMMSS>.mp4` named by its first piece's start.

Nothing deletes a clip. A join that fails leaves its pieces in `unjoined/` instead of losing them.
"""
import glob
import os
import shutil
import subprocess
import threading
import time
from datetime import datetime

HERE = os.path.dirname(os.path.abspath(__file__))
CAMERA_ID = os.getenv("SCRATCH_CAMERA_ID", "c110-6946")
DATA = os.path.join(os.getenv("SCRATCH_DATA", os.path.join(HERE, "..", "data", "scratch")), CAMERA_ID)
BUFFER, PENDING, CLIPS, UNJOINED = (os.path.join(DATA, d) for d in ("buffer", "pending", "clips", "unjoined"))
PIECE_S = 10
BEFORE_S = float(os.getenv("SCRATCH_BEFORE_S", "20"))
AFTER_S = float(os.getenv("SCRATCH_AFTER_S", "30"))
MOTION_SHARE = float(os.getenv("SCRATCH_MOTION_SHARE", "0.01"))   # 1% of the picture changed
MOTION_FPS = 5
LOW_DISK_GB = float(os.getenv("SCRATCH_LOW_DISK_GB", "50"))

moves = []          # the seconds movement was seen in, the last 10 minutes
state = {"share": 0.0, "moving": False, "recording": False, "clips_today": 0, "free_gb": 0.0, "low_disk": False,
         "last_clip": None, "threshold": MOTION_SHARE}


def motion(get_frame):
    import cv2
    import numpy as np
    prev = None
    last = b""
    while True:
        t0 = time.time()
        jpeg = get_frame()
        if jpeg and jpeg is not last:
            last = jpeg
            img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_REDUCED_GRAYSCALE_4)
            img = cv2.GaussianBlur(img, (5, 5), 0)
            if prev is not None and prev.shape == img.shape:
                share = float(np.count_nonzero(cv2.absdiff(img, prev) > 25)) / img.size
                state["share"] = round(share, 4)
                state["moving"] = share >= MOTION_SHARE
                if state["moving"] and (not moves or t0 - moves[-1] >= 1):
                    moves.append(t0)
            prev = img
        time.sleep(max(0.0, 1 / MOTION_FPS - (time.time() - t0)))


def recorder(stream):
    os.makedirs(BUFFER, exist_ok=True)
    while True:
        p = subprocess.run(["ffmpeg", "-loglevel", "error", "-rtsp_transport", "tcp", "-i", stream,
                            "-map", "0:v:0", "-map", "0:a:0?", "-c:v", "copy",
                            "-af", "asetpts=N/SR/TB", "-c:a", "aac", "-b:a", "32k",
                            "-f", "tee", f"[f=segment:segment_time={PIECE_S}:reset_timestamps=1:strftime=1]"
                                         + os.path.join(BUFFER, "%Y%m%d-%H%M%S.ts")])
        print(f"[scratch] recorder ended (ffmpeg {p.returncode}); again in 5 s", flush=True)
        time.sleep(5)


def start_of(path):
    return datetime.strptime(os.path.basename(path)[:15], "%Y%m%d-%H%M%S").timestamp()


def close_clip():
    """Join the pending pieces into one clip, named by the first piece's start."""
    pieces = sorted(glob.glob(os.path.join(PENDING, "*.ts")))
    if not pieces:
        return
    first = os.path.basename(pieces[0])
    day = f"{first[:4]}-{first[4:6]}-{first[6:8]}"
    os.makedirs(os.path.join(CLIPS, day), exist_ok=True)
    out = os.path.join(CLIPS, day, first[9:15] + ".mp4")
    listing = os.path.join(PENDING, "pieces.txt")
    with open(listing, "w") as f:
        f.writelines(f"file '{p}'\n" for p in pieces)
    p = subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0", "-i", listing,
                        "-c", "copy", "-bsf:a", "aac_adtstoasc", "-movflags", "+faststart", out])
    os.remove(listing)
    if p.returncode == 0 and os.path.getsize(out) > 0:
        for q in pieces:
            os.remove(q)
        state["last_clip"] = os.path.relpath(out, DATA)
        print(f"[scratch] clip {state['last_clip']}: {len(pieces)} pieces", flush=True)
    else:
        keep = os.path.join(UNJOINED, first[:15])
        os.makedirs(keep, exist_ok=True)
        for q in pieces:
            shutil.move(q, keep)
        print(f"[scratch] clip not joined (ffmpeg {p.returncode}); its pieces are in {keep}", flush=True)


def step(now):
    """One pass of the keeper: decide the finished pieces, refresh the numbers."""
    while moves and moves[0] < now - 600:
        moves.pop(0)
    for piece in sorted(glob.glob(os.path.join(BUFFER, "*.ts")))[:-1]:   # the newest is still being written
        s = start_of(piece)
        e = s + PIECE_S
        if now < e + BEFORE_S:
            break   # movement within BEFORE_S after it would still keep it
        if any(s - AFTER_S <= m <= e + BEFORE_S for m in moves):
            shutil.move(piece, PENDING)
        else:
            close_clip()
            os.remove(piece)
    state["recording"] = state["moving"] or bool(glob.glob(os.path.join(PENDING, "*.ts")))
    state["clips_today"] = len(glob.glob(os.path.join(CLIPS, datetime.now().strftime("%Y-%m-%d"), "*.mp4")))
    free = shutil.disk_usage(DATA).free / 1e9
    if free < LOW_DISK_GB and not state["low_disk"]:
        print(f"[scratch] LOW DISK: {free:.0f} GB free; clips are never deleted", flush=True)
    state["free_gb"], state["low_disk"] = round(free, 1), free < LOW_DISK_GB


def keeper():
    for d in (BUFFER, PENDING, CLIPS):
        os.makedirs(d, exist_ok=True)
    close_clip()   # pieces left pending by a stop
    while True:
        step(time.time())
        time.sleep(2)


def start(get_frame, stream):
    for fn, args in ((motion, (get_frame,)), (recorder, (stream,)), (keeper, ())):
        threading.Thread(target=fn, args=args, daemon=True).start()
    print(f"[scratch] recording on movement ({MOTION_SHARE:.1%} of the picture), "
          f"{BEFORE_S:g} s before, {AFTER_S:g} s after, into {DATA}", flush=True)
