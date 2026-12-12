# How to record the real demo video (this is the part only you can do)

**Surface:** a treadmill belt, a pulled cloth/bedsheet, a rolling mat, or a long paper strip.
Any surface that moves steadily works ("any moving surface and any objects").

**Camera:** a phone on a tripod / stack of books, fixed, looking from above at an angle
(not straight down), 720p or 480p, 25-30 FPS. Not 4K. No hand-holding.

**Belt needs texture:** draw dashed lines / ticks with a marker or tape strips every ~10 cm.
That is what the belt-speed estimate tracks.

**Objects:** 8-15 small items with colours different from the belt (caps, small boxes, packets).

**Measure once:** put a ruler on the belt and note the real width and length of the area you
will click in `calibrate.py`.

**Record these situations in ONE video (1.5-3 min), they are exactly what the task asks about:**
1. Objects with different gaps (close, far)
2. Some objects touching each other
3. Belt slows down, stops for a few seconds, restarts
4. Light changes (switch a lamp or cover a window for a few seconds)

**Ground truth:** count the objects by hand while recording (or watch the clip once) and note
the number. Put "system counted X, I counted Y" in your plan. Honest numbers matter.

**After running:** upload `output_mine/annotated.mp4` as the demo video, plus the code.
Optionally the original raw clip under "other files".

If counts are wrong: look at the small top-down picture in the corner of the video.
Green boxes = what the detector sees. Missing boxes -> lower `thr`. Extra boxes -> raise it.
