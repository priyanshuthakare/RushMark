"""Render with the real FFmpeg, including a custom layout and SFX after a seek."""
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, ".")

with tempfile.TemporaryDirectory(prefix="pc-render-") as data:
    os.environ.update(PEAKCUT_DATA=data, DATABASE_URL="")
    from studio import config, jobs, render

    for value in (float("inf"), 10 ** 400):
        try:
            jobs.clean_options({"quality": value})
        except ValueError:
            print("PASS a quality setting that cannot be counted is rejected")
        else:
            raise AssertionError(value)
    for start, end in ((9, 8), (10, 10), (0, math.inf)):
        try:
            render.clip_times(start, end)
        except ValueError:
            print("PASS invalid clip timestamps are refused before rendering")
        else:
            raise AssertionError((start, end))
    for layout in render.LAYOUTS:
        graph = render._filter(layout, 1000, [0, 0, 160, 90])
        assert graph.startswith(f"[0:v]setpts=PTS-STARTPTS,fps={config.OUT_FPS}"), graph
    print("PASS every Rushmark layout resets its video clock")
    root = Path(data)
    src = root / "example.mp4"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=30:duration=6",
                    "-f", "lavfi", "-i", "sine=frequency=450:sample_rate=48000:duration=6",
                    "-c:v", "libx264", "-g", "180", "-c:a", "aac", str(src)], check=True)
    render.W, render.H, render.PIP_W = 320, 568, 80
    render._qsv_ok = False
    clip = {"start": 0.9, "end": 4.1, "hook": "Here we go", "layout": "custom", "facecam": [4, 4, 80, 64],
            "custom_layout": {"cam_pos": "pip_br"}, "sfx": "impact", "music": "chill"}
    out = root / "result"
    result = render.render_clip(src, out, "clip01", clip, [], 320, 180)
    info = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(out / result["file"])]))
    video, audio = info["streams"]
    assert (video["width"], video["height"]) == (320, 568)
    assert abs(int(video["nb_frames"]) - round(3.2 * config.OUT_FPS)) <= 1
    assert abs(float(video["duration"]) - float(audio["duration"])) < 0.07
    assert out.joinpath("clip01.ass").is_file()
    print("PASS a captioned custom PiP render keeps its frame count and audio sync with sound effects")
