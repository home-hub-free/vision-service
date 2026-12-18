# vision scratch

The vision service started again from zero, beside the old one (`app/`), to be built a piece at a time.

Today it records the kitchen camera when somebody is there or something moves, and shows it (Tapo C110 `c110-6946`) in a page, `http://192.168.1.232:8131/`, with a box around
each person in it.

- **The video:** ffmpeg decodes the camera's RTSP sub-stream (1280×720) once and hands `serve.py` raw frames, 10 a
  second; only the newest is kept. A frame becomes a JPEG only while a page is open, once for all of them, and goes out
  as an MJPEG stream, which a plain `<img>` plays.
- **The people:** a second thread gives the newest frame to YOLO `s` at 960 on GPU 1, 5 times a second, on its own
  clock so the video never waits for it. `GET /people` gives the last look: `{at, age, ms, width, height, people: [{box:
  [x1, y1, x2, y2], score}]}`; `at` is when its frame arrived and `age` how many seconds ago that was, so a reader can
  tell an empty room from a camera that stopped (`age` is null before the first look). The page draws it over the video.
  Measured 2026-12-18: 17–22 ms a look. Model `s` and not `n`: the old service found a seated person in 3 of 12 frames
  with `n`, 12 of 12 with `s`.
- **Recording, kept forever** (`record.py`): ffmpeg records the camera's full stream (2304×1296, video copied as sent
  through `-f tee`, sound to AAC re-timed from its sample count; see `record.py` for why both) all the time into 10-second pieces in a buffer. A piece is deleted only when, from 30 s before it to
  20 s after it, both watchers looked and saw nothing: no person, and under 0.3% of the picture changed between one
  live frame and the next (small, grey). A time nobody watched (a restart, the live view down) counts as not quiet, so
  its pieces are kept. Kept pieces that follow each other are joined, without re-encoding, into one clip:
  `data/scratch/c110-6946/clips/<day>/<HHMMSS>.mp4`; a hole in the recording ends one clip and starts another. Nothing
  deletes a clip, and pieces go only once their clip was read back with every frame in it; what cannot be read or
  joined is left in `unjoined/`. The page shows the movement, whether it is recording (`sin señal` when the full stream
  sends nothing), the clips today and the free disk (red under 50 GB, and a `LOW DISK` line in the log). `GET /record`
  gives the same. Why people too, and 0.3%: on 165 minutes of kitchen video (2026-12-17, daytime), movement of 1%
  alone would have deleted 227 of the 884 pieces with a person in them, 0.3% alone 12. The first two real clips
  (11:47, 12:04) stutter: they were written before the timing fix and are kept as they are.
- **When something fails:** a camera that ends or sends nothing (10 s for the live view, 15 s for the
  recording) is connected to again. Any other failure in the recorder or the keeper ends the process, and systemd
  starts it again. The parts that only watch (the live camera, the people finder, the movement) start themselves
  again 30 s after a failure and the rest goes on: while nobody watches, the recording keeps everything, so a broken
  GPU never stops the recording (tested 2026-12-18 with a missing model file: no restart, pieces written throughout).
  A page whose camera went quiet gets the last frame again every 5 s, so a closed page's thread ends. ffmpeg's
  errors are logged without the camera's user and password. Measured with no page open: the service at 14–15% of
  one core, its two ffmpeg at under 2% each.

| File | What |
|---|---|
| `serve.py` | the camera thread, the people thread and the page |
| `record.py` | recording: the motion, recorder and keeper threads |
| `vision-scratch.service` | its user unit, `systemctl --user restart vision-scratch`; GPU 1, and the old service's `.venv` for YOLO, torch and OpenCV |
| `.env` | `SCRATCH_CAMERA=rtsp://…` with the camera's password; never committed (write it on the box) |

Knobs: `SCRATCH_PORT` (8131), `SCRATCH_FPS` (10), `SCRATCH_MODEL` (`../yolov8s.pt`), `SCRATCH_SIZE` (960),
`SCRATCH_DETECT_FPS` (5), `SCRATCH_MIN_SCORE` (0.35), `SCRATCH_DEVICE` (cuda), `SCRATCH_RECORD_STREAM` (the camera's
`stream1`), `SCRATCH_CAMERA_ID` (c110-6946), `SCRATCH_DATA` (`../data/scratch`), `SCRATCH_MOTION_SHARE` (0.003),
`SCRATCH_BEFORE_S` (20), `SCRATCH_AFTER_S` (30), `SCRATCH_LOW_DISK_GB` (50).
