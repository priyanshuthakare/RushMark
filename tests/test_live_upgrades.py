"""Recording recovery, crop settings, and buffered review without a live stream or AI account."""
import json
import os
import sys
import tempfile
from contextlib import ExitStack
from unittest.mock import patch

sys.path.insert(0, ".")


def check(name, ok):
    assert ok, name
    print("PASS " + name)


with tempfile.TemporaryDirectory(prefix="pc-live-upgrades-") as data, ExitStack() as cleanup:
    os.environ.update(PEAKCUT_DATA=data, DATABASE_URL="", PEAKCUT_ACCOUNTS="0")
    from studio import auth, brain, config, creators, ctx, db, jobs, live, review, tools

    cleanup.callback(db.engine.dispose)
    db.init()

    with ctx.as_user(auth.local_user().id):
        url = "https://www.twitch.tv/tester"
        creator = creators.create({"name": "Tester", "channel": url})
        cid = creator["id"]
        check("buffered review is off by default", creator["live_review"] is False)
        creator = creators.update(cid, {"custom_layout": {"gameplay_box": [40, 60, 480, 800]}})
        creator = creators.update(cid, {"custom_layout": {"split_ratio": 60}})
        check("changing the split keeps the saved gameplay crop",
              creator["custom_layout"] == {"gameplay_box": [40, 60, 480, 800], "split_ratio": 60})
        creator = creators.update(cid, {"live_review": True, "live_review_min": 12, "live_review_focus": "funny plays"})
        check("review settings round-trip", creators.get(cid)["live_review_min"] == 12)

        job = jobs.create({"type": "live", "url": url, "name": "Tester live"}, {}, enqueue=False, creator=cid, kind="live")
        session = live.Session(job, creator)
        job.update(status="live", duration=40, stream_id="broadcast-1", title="Example", uploader="Tester")
        session.part, session.samples, session.t_done = 3, 40 * live.SR, 39
        session.part_base = {1: 0, 3: 27}
        session.part_starts = {1: 0, 3: 27}
        session.n, session.review_end = 5, 25
        session._save_state()
        session.dir.joinpath("words.json").write_text(json.dumps([{"s": 31, "e": 32, "w": "hello"}]), encoding="utf-8")
        session.buf.joinpath("p01.csv").write_text("p01_00000.ts,0,6\n", encoding="utf-8")
        session.buf.joinpath("p03.csv").write_text("p03_00000.ts,0,6\np03_00001.ts,6,12\n", encoding="utf-8")
        for name in ("p01_00000.ts", "p03_00000.ts", "p03_00001.ts", "p04_00000.ts"):
            session.buf.joinpath(name).touch()
        job["clips"] = [{"id": "clip005", "status": "rendering", "start": 28, "end": 33}]
        jobs.save(job)
        jobs._load_file(session.dir / "job.json", job["user"])
        restored_job = jobs.get(job["id"])
        check("a live recording is queued for recovery after reloading", restored_job["was_live"] and restored_job["recover"])
        resumed = []
        info = {"urls": ["https://example.test/test.m3u8"], "stream_id": "broadcast-1"}
        with patch.object(live, "resolve", return_value={**info, "stream_id": "different"}), patch.object(tools, "missing", return_value=[]):
            check("a different broadcast cannot resume an old recording", not live._resume_recording(restored_job))
        with patch.object(live, "resolve", return_value=info), patch.object(tools, "missing", return_value=[]), \
                patch.object(live.Session, "start", lambda s, _: resumed.append(s)), patch.object(jobs, "submit_live") as queued:
            check("the existing recording resumes", live._resume_recording(restored_job))
            check("the interrupted clip is requeued once", queued.call_count == 1)
        s = resumed[0]
        check("the resumed job keeps its identifier and clip numbering", s.job["id"] == job["id"] and s.n == 5)
        check("the next part cannot overwrite an unfinished segment", s.part == 4)
        check("the old transcript and clock are retained", s.words[0]["w"] == "hello" and s.samples == 40 * live.SR)
        check("the previous video pieces keep their positions", [(a, b) for _, a, b in s.segments] == [(0, 6), (27, 33), (33, 39)])
        check("the buffered review keeps its progress", s.review_end == 25)

        s = live.Session(restored_job, creator)
        s.job["clips"] = []
        s.t_done = s.seg_clock = 720
        s.samples = 720 * live.SR
        s._triggers([{"s": 700, "e": 701, "w": "clip it"}])
        check("speech triggers are suppressed in buffered mode", not s.said and not s.manual)
        s.clip_last(30)
        check("manual clipping remains available", len(s.manual) == 1)
        with patch.object(s, "_ask_ai") as ask:
            s._review_step()
            check("the configured batch schedules a review", ask.call_args.args == ((0.0, 720), "review"))

        pick = {"start": 620, "end": 645, "score": 94, "reason": "Great play"}
        with patch.object(config, "ai_ready", return_value=True), patch.object(review, "sheets", return_value=[b"jpeg"]), \
                patch.object(brain, "review_buffer", return_value=(pick, 12)) as wide, \
                patch.object(brain, "check_buffer_clip", return_value=({"approved": False, "reason": "Still weak"}, 15)) as close, \
                patch.object(s, "_add_clip") as add:
            s._review_check(0, 720)
            check("a moment rejected on the close look is not queued", wide.called and close.called and not add.called)
            pick = {**pick, "start": 740, "end": 765}
            wide.return_value = (pick, 12)
            close.return_value = ({"approved": True, "score": 90}, 15)
            s._review_check(660, 1440)
            check("a moment that passes both looks makes one clip", add.call_count == 1 and add.call_args.args[0]["score"] == 90)
            check("completed reviews advance the batch", s.review_end == 1440)

        with patch.object(brain, "ask_ai", return_value=([{"approved": True, "score": 90}], "vision", 5)) as answer:
            checked, _ = brain.check_buffer_clip([], pick, [b"sample"])
            check("the second review sends frames to the vision model",
                  checked["approved"] and answer.call_args.kwargs["images"] == [(b"sample", "image/jpeg")])
        check("reversed live timestamps are rejected", live._clip_span({"start": 8, "end": 7}, 1, 10) is None)
