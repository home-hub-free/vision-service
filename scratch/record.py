"""Recording when somebody is there or something moves, kept forever.

In doubt, a piece is kept. It is deleted only when both watchers looked all through its time and saw nothing:

- `motion` compares each live frame with the one before it, small and grey; the share of the picture that changed is
  the movement, and at or over MOTION_SHARE the room is moving.
- the people thread (serve.py) says whether it saw a person: somebody sitting still hardly moves the picture.

Both write what they saw, second by second, with `saw`. A time nobody watched (a restart, the live view down) is not a
quiet time: what was recorded then is kept.

- `recorder` keeps one ffmpeg writing the camera's full stream into 10-second pieces in `buffer/`, all the time: the
  video copied as the camera sends it (no re-encode), the sound made AAC. The camera sends a whole frame every 2 s,
  so a piece always starts clean. When nothing is written for SILENCE_S it starts again.

  The camera's timestamps jump back about 340 ms and forward about 420 ms every second or so. Written straight to a
  segment muxer, ffmpeg clamps the backward jumps: about 6 frames share one time, then a 420 ms hole, and the clip
  stutters (measured 2026-12-18: 73 holes over 100 ms in 70 s). Written through `-f tee`, as the old recorder did,
  the same stream comes out even (0 shared times, 1 hole a piece). The sound is re-timed from its sample count
  (`asetpts=N/SR/TB`): its own timestamps had the same jumps (a third of the packets sharing a time, also in the old
  recordings); re-timed, every packet is 128 ms after the last and a 20 s clip stays within 0.1 s of the video.
- `keeper` decides each finished piece once BEFORE_S has passed after it: deleted when it was quiet from AFTER_S before
  it to BEFORE_S after it, otherwise kept. Kept pieces gather in `pending/`; the first piece not kept closes them into
  a clip, joined without re-encoding, `clips/<day>/<HHMMSS>.mp4` named by its first piece's start. A hole in the
  recording ends a clip and starts another, so a clip's clock is always the room's.

Nothing deletes a clip, and a piece goes only when its clip was read back with every frame in it. What cannot be read
or joined is left in `unjoined/`.
"""
import glob
import os
import shutil
import subprocess
import threading
import time
from datetime import datetime

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CAMERA_ID = os.getenv("SCRATCH_CAMERA_ID", "c110-6946")
DATA = os.path.join(os.getenv("SCRATCH_DATA", os.path.join(HERE, "..", "data", "scratch")), CAMERA_ID)
BUFFER, PENDING, CLIPS, UNJOINED = (os.path.join(DATA, d) for d in ("buffer", "pending", "clips", "unjoined"))
PIECE_S = 10
BEFORE_S = float(os.getenv("SCRATCH_BEFORE_S", "20"))
AFTER_S = float(os.getenv("SCRATCH_AFTER_S", "30"))
MOTION_SHARE = float(os.getenv("SCRATCH_MOTION_SHARE", "0.003"))   # 0.3% of the picture changed
MOTION_FPS = 5
SILENCE_S = 15      # the recorder starts again when nothing was written for this long
HOLE_S = 5          # a longer hole is a time nobody watched (looks), or the end of a clip (pieces)
LOW_DISK_GB = float(os.getenv("SCRATCH_LOW_DISK_GB", "50"))

looks = {"motion": {}, "people": {}}   # watcher -> {second: whether it saw something}, the last 10 minutes
state = {"share": 0.0, "moving": False, "writing": False, "recording": False, "clips_today": 0, "free_gb": 0.0,
         "low_disk": False, "last_clip": None, "threshold": MOTION_SHARE}


def saw(watcher, at, something):
    """A watcher looked at the frame of this moment, and saw something in it or did not."""
    seconds = looks[watcher]
    seconds[int(at)] = seconds.get(int(at), False) or something


def quiet(start, end):
    """Whether every watcher looked all through this time and saw nothing."""
    for seconds in looks.values():
        hole = 0
        for s in range(int(start), int(end) + 1):
            if seconds.get(s):
                return False
            hole = 0 if s in seconds else hole + 1
            if hole > HOLE_S:
                return False
    return True


def motion(next_frame):
    prev = f = None
    while True:
        t0 = time.time()
        f = next_frame(f)
        img = cv2.GaussianBlur(f.grey(), (5, 5), 0)
        if prev is not None:
            share = float(np.count_nonzero(cv2.absdiff(img, prev) > 25)) / img.size
            state["share"] = round(share, 4)
            state["moving"] = share >= MOTION_SHARE
            saw("motion", f.at, state["moving"])
        prev = img
        time.sleep(max(0.0, 1 / MOTION_FPS - (time.time() - t0)))


def written():
    """The piece being written and its size: it changes for as long as the camera sends."""
    newest = max(glob.glob(os.path.join(BUFFER, "*.ts")), default=None)
    try:
        return newest, newest and os.path.getsize(newest)
    except OSError:
        return None, None   # the keeper took it in between


def recorder(stream, log_errors):
    os.makedirs(BUFFER, exist_ok=True)
    while True:
        p = subprocess.Popen(["ffmpeg", "-nostdin", "-loglevel", "error", "-rtsp_transport", "tcp", "-i", stream,
                              "-map", "0:v:0", "-map", "0:a:0?", "-c:v", "copy",
                              "-af", "asetpts=N/SR/TB", "-c:a", "aac", "-b:a", "32k",
                              "-f", "tee", f"[f=segment:segment_time={PIECE_S}:reset_timestamps=1:strftime=1]"
                                           + os.path.join(BUFFER, "%Y%m%d-%H%M%S.ts")], stderr=subprocess.PIPE)
        threading.Thread(target=log_errors, args=(p.stderr,), daemon=True).start()
        last, since = written(), time.time()
        while p.poll() is None and time.time() - since < SILENCE_S:
            time.sleep(1)
            now = written()
            if now != last:
                last, since = now, time.time()
                state["writing"] = True
        state["writing"] = False
        p.kill()
        p.wait()
        print("[scratch] the recording stream ended or went silent; again in 5 s", flush=True)
        time.sleep(5)


def start_of(piece):
    return datetime.strptime(os.path.basename(piece)[:15], "%Y%m%d-%H%M%S").timestamp()


def end_of(piece):
    """When it was last written; held near its length, in case something else touched the file."""
    s = start_of(piece)
    return min(max(os.path.getmtime(piece), s + 1), s + 2 * PIECE_S)


def frames_in(path):
    """How many video frames can be read from a file; 0 when it cannot be read."""
    p = subprocess.run(["ffprobe", "-v", "quiet", "-select_streams", "v:0", "-count_packets",
                        "-show_entries", "stream=nb_read_packets", "-of", "csv=p=0", path],
                       capture_output=True, text=True)
    first = p.stdout.split("\n")[0].strip(" ,\r")
    return int(first) if first.isdigit() else 0


def set_aside(pieces, why):
    keep = os.path.join(UNJOINED, os.path.basename(pieces[0])[:15])
    os.makedirs(keep, exist_ok=True)
    for q in pieces:
        os.replace(q, os.path.join(keep, os.path.basename(q)))
    print(f"[scratch] {len(pieces)} pieces {why}; they are in {keep}", flush=True)


def join(pieces, frames):
    """Pieces that follow each other -> one clip. They are deleted only once it was read back whole."""
    first = os.path.basename(pieces[0])
    day = f"{first[:4]}-{first[4:6]}-{first[6:8]}"
    os.makedirs(os.path.join(CLIPS, day), exist_ok=True)
    out = os.path.join(CLIPS, day, first[9:15] + ".mp4")
    part, listing = out + ".part", os.path.join(PENDING, "pieces.txt")
    with open(listing, "w") as f:
        f.writelines(f"file '{os.path.abspath(p)}'\n" for p in pieces)
    subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0", "-i", listing,
                    "-c", "copy", "-bsf:a", "aac_adtstoasc", "-movflags", "+faststart", "-f", "mp4", part])
    os.remove(listing)
    if os.path.exists(part) and frames_in(part) >= frames:
        os.replace(part, out)
        for q in pieces:
            os.remove(q)
        state["last_clip"] = os.path.relpath(out, DATA)
        print(f"[scratch] clip {state['last_clip']}: {len(pieces)} pieces", flush=True)
    else:
        if os.path.exists(part):
            os.remove(part)
        set_aside(pieces, "not joined")


def close_clip():
    """Join the pending pieces: one clip for each run of them with no hole and no unreadable piece in it."""
    run, frames = [], 0
    for piece in sorted(glob.glob(os.path.join(PENDING, "*.ts"))):
        n = frames_in(piece)
        if run and (not n or start_of(piece) - end_of(run[-1]) > HOLE_S):
            join(run, frames)
            run, frames = [], 0
        if n:
            run.append(piece)
            frames += n
        else:
            set_aside([piece], "not readable")
    if run:
        join(run, frames)


def step(now):
    """One pass of the keeper: decide the finished pieces, refresh the numbers."""
    for seconds in looks.values():
        for s in [s for s in list(seconds) if s < now - 600]:
            del seconds[s]
    for piece in sorted(glob.glob(os.path.join(BUFFER, "*.ts")))[:-1]:   # the newest is still being written
        s, e = start_of(piece), end_of(piece)
        if now < e + BEFORE_S + 2:
            break   # something seen within BEFORE_S after it would still keep it
        if quiet(s - AFTER_S, e + BEFORE_S):
            close_clip()
            os.remove(piece)
        else:
            os.replace(piece, os.path.join(PENDING, os.path.basename(piece)))
    pending = sorted(glob.glob(os.path.join(PENDING, "*.ts")))
    if pending and now - end_of(pending[-1]) > BEFORE_S + 60:
        close_clip()   # the recording stopped here: nothing is coming to follow these
        pending = []
    if not any(s in looks["motion"] for s in range(int(now) - HOLE_S, int(now) + 1)):
        state["share"], state["moving"] = 0.0, False   # no live view
    state["recording"] = bool(pending) or not quiet(now - AFTER_S, now)
    state["clips_today"] = len(glob.glob(os.path.join(CLIPS, datetime.now().strftime("%Y-%m-%d"), "*.mp4")))
    free = shutil.disk_usage(DATA).free / 1e9
    if free < LOW_DISK_GB and not state["low_disk"]:
        print(f"[scratch] LOW DISK: {free:.0f} GB free; clips are never deleted", flush=True)
    state["free_gb"], state["low_disk"] = round(free, 1), free < LOW_DISK_GB


def keeper():
    while True:
        try:
            for d in (BUFFER, PENDING, CLIPS):
                os.makedirs(d, exist_ok=True)
            step(time.time())
            time.sleep(2)
        except OSError as e:   # a full disk, most likely: the pieces stay where they are
            print(f"[scratch] keeper: {e}; again in 30 s", flush=True)
            time.sleep(30)


def start(part, watcher, next_frame, stream, log_errors):
    """`part` runs a recording thread and ends the process if it fails; `watcher` runs the movement, which starts again
    on its own when it fails (nobody watching keeps everything); `log_errors` prints ffmpeg's, without the password."""
    watcher(lambda: motion(next_frame))
    part(lambda: recorder(stream, log_errors))
    part(keeper)
    print(f"[scratch] recording when a person is seen or {MOTION_SHARE:.1%} of the picture moves, "
          f"{BEFORE_S:g} s before, {AFTER_S:g} s after, into {DATA}", flush=True)
