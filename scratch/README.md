# vision scratch

The vision service started again from zero, beside the old one (`app/`), to be built a piece at a time.

Today it records the kitchen camera when something moves, and shows it (Tapo C110 `c110-6946`) in a page, `http://192.168.1.232:8131/`, with a box around
each person in it.

- **The video:** ffmpeg reads the camera's RTSP sub-stream (1280×720) and cuts it into JPEGs at 10 a second;
  `serve.py` sends the newest one to every open page as an MJPEG stream, which a plain `<img>` plays.
- **The people:** a second thread gives the newest frame to YOLO `s` at 960 on GPU 1, 5 times a second, on its own
  clock so the video never waits for it. `GET /people` gives the last look: `{at, ms, width, height, people: [{box:
  [x1, y1, x2, y2], score}]}`; the page draws it over the video, with the count and the milliseconds a look took.
  Measured 2026-12-18: 17–22 ms a look. Model `s` and not `n`: the old service found a seated person in 3 of 12 frames
  with `n`, 12 of 12 with `s`.
- **Recording on movement, kept forever** (`record.py`): each live frame is compared with the one before (small,
  grey); when 1% of the picture or more changed, the room is moving. ffmpeg records the camera's full stream
  (2304×1296, video copied as sent through `-f tee`, sound to AAC re-timed from its sample count; see `record.py`
  for why both) all the time into 10-second pieces in a buffer; each piece is kept
  when movement was seen from 20 s before it to 30 s after it, and deleted otherwise. Kept pieces that follow each
  other are joined, without re-encoding, into one clip: `data/scratch/c110-6946/clips/<day>/<HHMMSS>.mp4`. Nothing
  deletes a clip; a join that fails leaves its pieces in `unjoined/`. The page shows the movement, whether it is
  recording, the clips today and the free disk (red under 50 GB, and a `LOW DISK` line in the log). `GET /record`
  gives the same. Measured 2026-12-18: the empty kitchen changes by at most 9 of 255 between frames, so the motion
  share is 0; a test with real pieces and one moment of movement joined 6 pieces into one clip with sound. The first two real clips (11:47, 12:04) stutter: they were written
  before the timing fix and are kept as they are.

| File | What |
|---|---|
| `serve.py` | the camera thread, the people thread and the page |
| `record.py` | recording on movement: the motion, recorder and keeper threads |
| `vision-scratch.service` | its user unit, `systemctl --user restart vision-scratch`; GPU 1, and the old service's `.venv` for YOLO, torch and OpenCV |
| `.env` | `SCRATCH_CAMERA=rtsp://…` with the camera's password; never committed (write it on the box) |

Knobs: `SCRATCH_PORT` (8131), `SCRATCH_FPS` (10), `SCRATCH_MODEL` (`../yolov8s.pt`), `SCRATCH_SIZE` (960),
`SCRATCH_DETECT_FPS` (5), `SCRATCH_MIN_SCORE` (0.35), `SCRATCH_DEVICE` (cuda), `SCRATCH_RECORD_STREAM` (the camera's
`stream1`), `SCRATCH_CAMERA_ID` (c110-6946), `SCRATCH_DATA` (`../data/scratch`), `SCRATCH_MOTION_SHARE` (0.01),
`SCRATCH_BEFORE_S` (20), `SCRATCH_AFTER_S` (30), `SCRATCH_LOW_DISK_GB` (50).
