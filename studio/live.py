"""Live sessions: record a stream into a rolling buffer, transcribe as it goes, let the AI pick clips."""
import collections
import json
import re
import socket
import ssl
import subprocess
import threading
import time
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np

from . import adskip, alerts, auth, brain, config, creators, ctx, facecam, games, hashtags, jobs, load, media, review, transcribe, usage

# ":username!user@host PRIVMSG #channel :the message"
_NICK = re.compile(r"(?m)^:([A-Za-z0-9_]{2,25})!")

SESSIONS: dict = {}
_recording_lock = threading.RLock()
SEG_SEC = 6           # length of each buffer piece
STALL_SEC = 90        # sound arriving but no picture for this long: start the recorder again
PAD = 8               # seconds kept either side of a clip so it can be re-trimmed later
CHECK_EVERY = 180     # look at the stream every 3 minutes...
QUIET_MAX = 600       # ...but only ask the AI when something happened, or at most every 10 minutes when calm
WINDOW = 240          # seconds of transcript shown to the AI per check
CHAT_KEEP = 600       # seconds of chat names kept: only the last few minutes are ever read
SR = 16000
RESUME_WITHIN = 30 * 60
REVIEW_OVERLAP = 60
REVIEW_TRIES = 3
REVIEW_RETRY = 60
REVIEW_STEP, CHECK_STEP = 10, 2


class NotLive(Exception):
    pass


def _trim_names(users: dict, second: int, kept: int) -> int:
    """Drop the chat names older than CHAT_KEEP, and say when this was last done.

    Only the last few minutes are ever read, and a stream that runs for eight hours would otherwise hold
    a name for every second of it. Called under the session's lock, from the chat reader thread."""
    if second - kept < 60:
        return kept              # walking the whole dict on every message would cost more than it saves
    for t in [t for t in users if t < second - CHAT_KEEP]:
        del users[t]
    return second


def media_safe(e) -> str:
    from . import safe
    return safe.friendly(e, 300)


def normalize(url: str) -> str:
    url = url.strip()
    if not re.match(r"^https?://", url):
        url = "https://" + url
    m = re.match(r"^(https?://(?:www\.)?youtube\.com/(?:@[^/?#]+|channel/[^/?#]+|c/[^/?#]+))/?(?:[?#].*)?$", url)
    return m.group(1) + "/live" if m else url


class _Quiet:
    def debug(self, m): pass
    def info(self, m): pass
    def warning(self, m): pass
    def error(self, m): pass


def resolve(url: str) -> dict:
    """Ask yt-dlp for the stream's playable address. Raises NotLive if the channel is offline."""
    import yt_dlp
    opts = {"quiet": True, "no_warnings": True, "noplaylist": True, "logger": _Quiet(),
            "format": "b[height<=720]/bv*[height<=720]+ba/b", **media.cookie_opts()}
    if media.is_youtube(url) and media.youtube_paused():
        raise NotLive(media.YT_BLOCKED)
    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(url, download=False)
    except Exception as e:  # noqa: BLE001
        if media.note_refusal(url, e):
            raise NotLive(media.YT_BLOCKED) from e
        raise NotLive(str(e)[-200:]) from e
    if not info or not info.get("is_live"):
        raise NotLive("This channel is not live right now.")
    fmts = info.get("requested_formats") or [info]
    title = info.get("title") or ""
    if "(live)" in title and info.get("description"):  # Twitch puts the real stream title here
        title = str(info["description"]).splitlines()[0][:120]
    urls = [f["url"] for f in fmts if isinstance(f, dict) and f.get("url")]
    if not urls:
        raise NotLive("Could not open the live stream.")
    return {"urls": urls, "title": title, "stream_id": str(info.get("id") or ""),
            "uploader": info.get("uploader") or info.get("channel") or ""}


def active():
    return [s for s in SESSIONS.values() if not s.finished and not s.user_stopped]


def active_mine():
    u = ctx.uid()
    return [s for s in active() if s.job["user"] == u]


def active_for(cid):
    return next((s for s in active_mine() if s.job["creator"] == cid), None)


def mine(jid):
    """The signed-in user's recording with this id, or None."""
    s = SESSIONS.get(jid)
    return s if s and s.job["user"] == ctx.uid() else None


class Session:
    def __init__(self, job, settings):
        self.job, self.settings = job, settings
        self.dir = Path(job["dir"])
        self.buf = self.dir / "buffer"
        self.buf.mkdir(exist_ok=True)
        (self.dir / "clips").mkdir(exist_ok=True)
        self.lock = threading.RLock()
        self.stop_flag = threading.Event()
        self.ended = False            # recording has stopped (stream over, stopped, or failed)
        self.finished = False         # everything is wrapped up
        self.end_note = "Stream ended"
        self.user_stopped = False     # Stop pressed: wrap up at once, no last AI check
        self.proc = None
        self.pending = bytearray()    # audio received but not yet transcribed
        self.clock_fix = 0.0          # how far the video-piece clock is behind the audio clock, last measured
        self.pending_base = 0         # sample index where `pending` starts
        self.samples = 0              # total audio samples received
        self.db = []                  # loudness per second
        self.words = []
        self.t_done = 0.0             # transcript is complete up to this second
        self.segments = []            # (path, start, end) on the session clock
        self.seg_clock = 0.0
        self.part_starts = {}        # part -> saved starting second on the recording clock
        self.part_base = {}           # part -> the stream second that part's own list starts at
        self.csv_seen = {}
        self.listed = set()           # every piece ffmpeg's own list has named (the rest are unfinished)
        self.swept = 0.0              # when the buffer was last searched for unfinished pieces
        self.part = 0
        self.chat = collections.Counter()   # second -> messages
        self.chat_users = {}                 # second -> the people who talked, when it can be told
        self.chat_kept = 0                   # the second this was last pruned at
        self.chat_total = 0
        self.chat_on = False
        self.last_check = 0.0
        self.words_at_check = 0
        self.checks = 0
        self.rejected = 0
        self.verdicts = []
        self.last_trigger = -999.0
        self.started_at = time.time()
        self.skipped = 0
        self.last_ai = 0.0
        self.tokens = 0
        self.manual = []
        self.n = 0
        self.spike = None             # a jump in loudness or chat waiting for its transcript
        self.said = None              # someone said "clip": that moment, waiting for its transcript
        self.last_said = -999.0
        self.last_spike = -999.0      # when the last jump was sent to the AI (stream seconds)
        self.base = {}                # running averages the jumps are measured against, shown on the card
        self.spikes = 0
        self.stalled = 0              # times the picture stopped while the sound went on, and the recorder restarted
        self.game = ""                # which game this stream is, when it can be told
        self.facecam_box = None       # where the webcam is, found once the first clip is made
        self.facecam_checked = False  # the look is made once, even when it finds nothing
        self.ai_busy = 0.0            # when the AI check now running was started, 0 when none is
        self.review_end = 0.0
        self.review_tries = 0
        self.review_after = 0.0
        self.review_pick = None
        self.review_gen = 0
        self.review_pics = {}
        self.review_no = []

    def update_settings(self, settings):
        with self.lock:
            if bool(settings.get("live_review")) != bool(self.settings.get("live_review")):
                self.review_end = self.t_done
                self.review_gen += 1
                self.review_tries, self.review_after, self.review_pick = 0, 0.0, None
                self.review_pics, self.review_no = {}, []
                self.spike = self.said = None
            self.settings = settings

    def _ask_ai(self, window=None, why=None):
        """Ask the AI on its own thread, so a slow answer never stops the recording.

        While the AI thinks, the speech keeps being written and a "clip that" still works. One check
        runs at a time so that each batch keeps the footage it needs.
        """
        with self.lock:
            if self.ai_busy:
                return
            self.ai_busy = time.time()

        def work():
            try:
                self._ai_check(window, why)
            except Exception as e:  # noqa: BLE001
                self.job["ai"]["last_error"] = str(e)[-200:]
            finally:
                with self.lock:
                    self.ai_busy = 0.0
        threading.Thread(target=ctx.bind(work), daemon=True, name="ai_check").start()

    def _find_facecam(self, src):
        """Where the webcam is in the stream, once. Only a sure answer is used.

        One frame goes to the AI as well, and whatever it says is measured again on the
        picture. A stream where the webcam is a square picture along the right edge, or
        one where there is no webcam at all and the game has panels of its own, is told
        apart from a real camera by what moves: a person sits still, the game does not."""
        try:
            box = facecam.detect(src, ask=brain.look_for_facecam)
        except Exception:  # noqa: BLE001 - a missing facecam is not a failure
            return None
        if not box or box.get("conf") != "high":
            return None
        self.job["facecam"] = [box["x"], box["y"], box["w"], box["h"]]
        return self.job["facecam"]

    # ---------------------------------------------------------------- the game this stream is
    def _game(self):
        """The game, from what the creator set or from what the stream's title says.

        The stream title is the best place to look: on launch night it says the game."""
        if self.game:
            return self.game
        found = games.detect(self.settings.get("game"), self.job.get("title"), self.job.get("uploader"),
                             self.job.get("source", {}).get("name"))
        self.game = found[0] or ""
        if self.game:
            try:
                self.job["game"] = self.game
            except Exception:  # noqa: BLE001
                pass
        return self.game

    # ---------------------------------------------------------------- recording
    def start(self, info=None):
        SESSIONS[self.job["id"]] = self
        threading.Thread(target=ctx.bind(self._ingest), args=(info,), daemon=True).start()
        threading.Thread(target=ctx.bind(self._analyze), daemon=True).start()
        m = re.match(r"^https?://(?:www\.)?twitch\.tv/([A-Za-z0-9_]+)", self.job["source"]["url"])
        if m:
            threading.Thread(target=ctx.bind(self._chat), args=(m.group(1).lower(),), daemon=True).start()

    def stop(self, note="Stopped by you"):
        """Instant for the user: the card and the creator show as stopped straight away. Clips already being made
        still finish in the background, but nothing new is transcribed or sent to the AI."""
        self.end_note = note
        self.user_stopped = True
        self.stop_flag.set()
        with self.lock:
            self.job.update(status="done", stage=note)
            proc = self.proc
        jobs.save(self.job)
        if proc and proc.poll() is None:
            proc.terminate()

    def _ingest(self, info=None):
        """Record the stream. However this ends, even when ffmpeg cannot start at all, the session is marked as
        ended, so it stops showing as recording and gives its place to the next one."""
        try:
            self._ingest_loop(info)
        except Exception as e:  # noqa: BLE001
            self.job["error"] = f"Recording stopped: {media_safe(e)}"
        finally:
            self.ended = True

    def _ingest_loop(self, first_info=None):
        fails = 0
        url = self.job["source"]["url"]
        while not self.stop_flag.is_set():
            try:
                info = first_info or resolve(url)
                first_info = None
            except NotLive as e:
                fails += 1
                if self.samples == 0 or fails >= 3:
                    if self.samples == 0:
                        self.job["error"] = f"Could not start recording: {e}"
                    break
                self.stop_flag.wait(10)
                continue
            if self.stop_flag.is_set():     # stop() came while the stream address was being looked up
                break
            if self.job.get("stream_id") and info.get("stream_id") and self.job["stream_id"] != info["stream_id"]:
                break
            with self.lock:
                if not self.job.get("uploader"):
                    self.job.update(title=info["title"], uploader=info["uploader"])
                if info.get("stream_id"):
                    self.job["stream_id"] = info["stream_id"]
                self.part += 1
                self.part_starts[self.part] = max(self.seg_clock, self.samples / SR)
                self._save_state()
            jobs.save(self.job)
            p = f"p{self.part:02d}"
            cmd = ["ffmpeg", "-v", "error", "-reconnect", "1", "-reconnect_streamed", "1",
                   "-reconnect_delay_max", "10"]
            twitch = (urlsplit(url).hostname or "").lower() in ("twitch.tv", "www.twitch.tv", "m.twitch.tv")
            for u in info["urls"]:
                relay = adskip.url(u) if twitch else u
                if relay != u:
                    cmd += ["-live_start_index", "-1"]
                cmd += ["-i", relay]
            cmd = adskip.prepare(cmd)
            a_in = "1:a:0" if len(info["urls"]) > 1 else "0:a:0"
            cmd += ["-map", "0:v:0", "-map", a_in, "-c", "copy", "-f", "segment", "-segment_time", str(SEG_SEC),
                    "-reset_timestamps", "1", "-segment_format", "mpegts", "-segment_list", f"{p}.csv",
                    "-segment_list_type", "csv", f"{p}_%05d.ts",
                    "-map", a_in, "-vn", "-ac", "1", "-ar", str(SR), "-f", "s16le", "pipe:1"]
            with open(self.dir / "ffmpeg.log", "ab") as errlog:
                proc = subprocess.Popen(cmd, cwd=self.buf, stdout=subprocess.PIPE, stderr=errlog,
                                        creationflags=media.NO_WINDOW)
                with self.lock:               # same lock stop() takes, so stop() always sees this process
                    self.proc = proc
                    stopped = self.stop_flag.is_set()
                if stopped:
                    proc.terminate()
                got = 0
                while True:
                    if self.stop_flag.is_set():
                        if proc.poll() is None:
                            proc.terminate()
                        break
                    data = proc.stdout.read(SR * 2)  # one second of 16-bit mono
                    if not data:
                        break
                    data = data[: len(data) // 2 * 2]
                    got += len(data)
                    x = np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0
                    level = float(20 * np.log10(np.sqrt((x ** 2).mean() + 1e-10))) if len(x) else -100.0
                    with self.lock:
                        self.pending += data
                        self.samples += len(data) // 2
                        self.db.append(level)
                    if self.samples / SR - max(self.seg_clock, self.part_starts[self.part]) > STALL_SEC:
                        # The sound is still arriving but no picture has been written for a while: Twitch
                        # does this around an ad break or a stream hiccup, and ffmpeg can stay stuck on it
                        # for the rest of the stream, leaving a recording with sound and no video. Start
                        # again from the live edge; the break in the picture shows up as a gap in the buffer.
                        self.stalled += 1
                        proc.terminate()
                        break
                proc.stdout.close()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            fails = 0 if got > SR * 2 * 20 else fails + 1
            if fails >= 3:
                break
            self.stop_flag.wait(3)

    def _scan_segments(self, prune=True):
        """Pick up buffer pieces ffmpeg has finished writing."""
        with self.lock:
            for i in range(1, self.part + 1):
                f = self.buf / f"p{i:02d}.csv"
                if not f.exists():
                    continue
                rows = [r.split(",") for r in f.read_text(encoding="utf-8", errors="ignore").splitlines() if r.count(",") >= 2]
                fresh = rows[self.csv_seen.get(i, 0):]
                if fresh and i not in self.part_base:
                    # Where this part's own list starts: a list that carries on from where the last one
                    # stopped needs no shift, one that begins again at zero is shifted to the stream clock.
                    first = fresh[0]
                    try:
                        second = float(first[1])
                        if i in self.part_starts:
                            self.part_base[i] = self.part_starts[i] - second
                        else:
                            self.part_base[i] = 0.0 if second >= self.seg_clock - 5 else self.seg_clock
                    except (IndexError, ValueError):
                        self.part_base[i] = 0.0
                base = self.part_base.get(i, 0.0)
                for name, a, b in (r[:3] for r in fresh):
                    try:
                        start, end = base + float(a), base + float(b)
                    except ValueError:
                        continue
                    if end <= start:
                        continue
                    # The list ffmpeg writes says where in the stream each piece sits. Adding the lengths
                    # up instead loses the whole of every piece that went missing (a Twitch stream drops
                    # some), so the buffer slowly fell behind the clock clips ask for, until a moment still
                    # in the buffer looked long gone.
                    self.segments.append((self.buf / name, start, end))
                    self.seg_clock = max(self.seg_clock, end)
                self.listed.update(r[0] for r in rows if len(r) > 2)
                self.csv_seen[i] = len(rows)
            if not prune:
                return
            self._trim_buffer(self._keep_from())
            if time.time() - self.swept > 60:
                # A recording that is stopped in the middle of a piece leaves that piece behind with no line
                # in ffmpeg's list: no clip is ever cut from it, and it would sit in the buffer for ever. Every
                # restart of the recorder used to leave one behind: about forty megabytes each time.
                self.swept = time.time()
                now = time.time()
                for p in self.buf.glob("p*.ts"):
                    try:
                        if p.name not in self.listed and now - p.stat().st_mtime > 60:
                            p.unlink(missing_ok=True)
                    except OSError:          # already gone: a finished recording clears the buffer
                        pass

    def _trim_buffer(self, keep_from):
        """Trim old pieces, keeping any that are still open for the next pass.
        Called under the lock."""
        old = 0
        while old < len(self.segments) and self.segments[old][2] < keep_from:
            old += 1
        stuck = []
        for piece in self.segments[:old]:
            try:
                piece[0].unlink(missing_ok=True)
            except OSError:      # Windows: still being read. It stays listed and goes on a later pass.
                stuck.append(piece)
        self.segments[:old] = stuck

    def _keep_from(self):
        start = self.seg_clock - self.settings["buffer_min"] * 60
        if self.settings.get("live_review"):
            unreviewed = self.review_end - self._overlap() - self.clock_fix - 30
            start = min(start, max(unreviewed, start - 2 * self._batch()))
        waiting = [c["start"] - self.clock_fix - PAD - 30 for c in self.job.get("clips", [])
                   if c.get("status") == "queued" and not c.get("src")]
        return min([start, *waiting])

    def _overlap(self):
        return max(REVIEW_OVERLAP, int(self.settings.get("max_len", 60)))

    def _batch(self):
        return int(self.settings.get("live_review_min", 10)) * 60

    # ---------------------------------------------------------------- chat (Twitch only)
    def _chat(self, channel):
        while not self.stop_flag.is_set() and not self.ended:
            try:
                raw = socket.create_connection(("irc.chat.twitch.tv", 6697), timeout=20)
                s = ssl.create_default_context().wrap_socket(raw, server_hostname="irc.chat.twitch.tv")
                s.sendall(f"NICK justinfan{int(time.time()) % 90000 + 10000}\r\nJOIN #{channel}\r\n".encode())
                s.settimeout(30)
                rest = b""
                self.chat_on = True
                while not self.stop_flag.is_set() and not self.ended:
                    try:
                        data = s.recv(8192)
                    except socket.timeout:
                        continue
                    if not data:
                        break
                    *lines, rest = (rest + data).split(b"\r\n")
                    for line in lines:
                        if line.startswith(b"PING"):
                            s.sendall(b"PONG :tmi.twitch.tv\r\n")
                        elif b" PRIVMSG #" in line:
                            with self.lock:
                                second = int(self.samples / SR)
                                self.chat[second] += 1
                                self.chat_total += 1
                                # how many different people, not how many messages: a wave of the same
                                # emotes is not a crowd getting excited
                                who = _NICK.findall(line.decode("utf-8", "replace"))
                                if who:
                                    self.chat_users.setdefault(second, set()).add(who[0].lower())
                                    self.chat_kept = _trim_names(self.chat_users, second, self.chat_kept)
                s.close()
            except Exception:  # noqa: BLE001
                pass
            self.chat_on = False
            self.stop_flag.wait(5)

    def _chat_spike(self, s, e):
        """True if chat was at least 3x busier than usual during (and just after) these seconds.

        The crowd is counted as people, not messages: ten people saying "GG" is a reaction, one
        person saying "GG" ten times is a bot."""
        elapsed = self.samples / SR
        if not self.chat_total or elapsed < 60:
            return False
        avg = self.chat_total / elapsed
        a, b = int(s), int(e) + 6
        rate = sum(self.chat.get(t, 0) for t in range(a, b + 1)) / (b - a + 1)
        if rate <= max(3 * avg, 1.0):
            return False
        people = self.chat_people()
        if not people:
            return True
        p_avg = sum(len(v) for v in people.values()) / max(1, len(people))
        p_rate = sum(len(people.get(t, ())) for t in range(a, b + 1)) / (b - a + 1)
        return p_rate >= max(2.0, 1.5 * p_avg)

    def chat_people(self):
        """Second -> how many different people were talking, where that is known.

        A copy is taken under the lock: the chat reader thread adds to it as it goes."""
        with self.lock:
            return {t: set(names) for t, names in self.chat_users.items()}

    # ---------------------------------------------------------------- analysis
    def _transcribe_step(self):
        with self.lock:
            n = len(self.pending) // 2
            hurry = self.ended or bool(self.manual)
            if n < (SR if hurry else SR * 7):   # about every 7 s, so "what was just said" really is live
                return False
            audio = np.frombuffer(bytes(self.pending[: n * 2]), dtype=np.int16)
            base = self.pending_base
        cut = n
        if not hurry or n > SR * 24:
            # cut at the quietest moment between 4 and 6.5 s, so no word is split; the rest waits for the next pass
            _, cut = next(transcribe._chunks(audio, 4.0, 6.5))
        words = transcribe.transcribe(audio[:cut], lang=self.job.get("lang") or "en")
        off = base / SR
        for w in words:
            w["s"], w["e"] = round(w["s"] + off, 2), round(w["e"] + off, 2)
        with self.lock:
            del self.pending[: cut * 2]
            self.pending_base += cut
            self.words += words
            self.t_done = self.pending_base / SR
        self._triggers(words)
        pending_words = self.dir / "words.json.tmp"
        pending_words.write_text(json.dumps(self.words), encoding="utf-8")
        jobs._put_in_place(pending_words, self.dir / "words.json")
        return True

    AUTO_BEFORE, AUTO_AFTER, AUTO_GAP = 30, 20, 60   # seconds of stream sent around a jump; least time between jumps
    JUMP = 0.6                                        # 60% louder or busier than the last three minutes

    def _watch_spikes(self):
        """Always on. Keep a running average of loudness and chat over the last three minutes (leaving out the
        last few seconds), and mark a moment when the last five seconds jump a set percentage above it. Nothing is
        sent yet: the AI gets that moment once its transcript is ready, with the half minute before it."""
        with self.lock:
            n = len(self.db)
            if n < 60:
                self.base = {"warming": True}
                return
            db = np.array(self.db[max(0, n - 190):], dtype=np.float32)
            people = self.chat_people()
            if people:
                chat = [len(people.get(t, ())) for t in range(max(0, n - 190), n)]
            else:
                chat = [self.chat.get(t, 0) for t in range(max(0, n - 190), n)] if (self.chat_on or self.chat_total) else None
        amp = 10 ** (db / 20)                       # loudness as plain level, so a percentage means something
        base, cur = float(amp[:-10].mean()), float(amp[-5:].mean())
        loud_jump = cur / max(base, 1e-6) - 1
        pct = self.JUMP
        why = []
        if loud_jump >= pct:
            why.append(f"loudness +{round(loud_jump * 100)}%")
        chat_base = chat_now = None
        if chat is not None:
            chat_base = sum(chat[:-10]) / max(1, len(chat) - 10)
            chat_now = sum(chat[-8:]) / 8          # chat is bursty, so look at a slightly longer stretch
            if chat_now >= max(1.5, chat_base * (1 + pct)):
                why.append(f"chat +{round((chat_now / max(chat_base, 0.01) - 1) * 100)}%")
        self.base = {"loud_db": round(20 * np.log10(max(base, 1e-6)), 1), "loud_now": round(loud_jump * 100),
                     "chat": round(chat_base, 2) if chat_base is not None else None,
                     "chat_now": round(chat_now, 2) if chat_now is not None else None, "pct": round(pct * 100)}
        if why and not self.spike and n - self.last_spike >= self.AUTO_GAP:
            self.spike = {"t": float(n - 3), "why": ", ".join(why)}
            self.last_spike = n
            self.spikes += 1

    def _ai_check(self, window=None, why=None):
        """Judge 1 reads only the words. If it finds a moment, judge 2 reads only the loudness and chat activity
        for the same stretch, without seeing the words. A clip is made when both say yes (or as set in Setup)."""
        if self.settings.get("live_review"):
            if window and why == "review":
                self._review_check(*window)
            return
        if why == "review":
            return
        st, generation = self.settings, self.review_gen
        every = int(st.get("ai_every_min", 3)) or 3
        if window:                    # just the stretch around a jump, or around someone saying "clip"
            ws, now = max(0.0, window[0]), window[1]
        else:
            now = self.t_done
            ws = max(0.0, now - max(every, 3) * 60 - 90)  # each check overlaps the last by 90 s, so nothing falls between
        self.last_check = self.t_done
        win = [w for w in self.words if ws <= w["s"] <= now]
        recent = [c for c in self.job["clips"] if c.get("score", 0) > 0 and time.time() - c.get("made_at", 0) < 3600]
        last_clip = max((c.get("made_at", 0) for c in self.job["clips"]), default=self.started_at)
        must = st["must_clip_min"] > 0 and time.time() - last_clip >= st["must_clip_min"] * 60
        verdict = {"t": round(now), "transcript": None, "reaction": None, "trigger": why}
        if len(win) < 8:
            self.skipped += 1
            return self._verdict(verdict, "Skipped: nobody talking")
        if len(recent) >= st["live_per_hour"] and not must:
            self.skipped += 1
            return self._verdict(verdict, f"Skipped: {st['live_per_hour']} clips this hour already")
        usage.set_context(self.job["creator"], self.job["title"] or "Live stream")
        title, up = self.job["title"], self.job["uploader"]
        try:
            cands, tok = brain.judge_transcript(win, ws, now, title, up, st["min_len"], st["max_len"], self.job["clips"],
                                                n=1 if every <= 2 else 2, must=must, game=self._game(),
                                                timeout=config.LIVE_AI_TIMEOUT)  # Auto (0) asks for one
        except Exception as e:  # noqa: BLE001
            self.job["ai"]["last_error"] = str(e)[-200:]
            return self._verdict(verdict, "AI error: " + str(e)[-80:])
        self.checks += 1
        self.tokens += tok
        keep = [c for c in cands if c["score"] >= (40 if must else st["min_score"])]
        verdict["transcript"] = max((c["score"] for c in cands), default=0)
        if not keep:
            return self._verdict(verdict, "Words judge: nothing clip-worthy")
        z = brain.loud_zscore(np.array(self.db, dtype=np.float32))
        lo, hi = int(ws), int(now) + 1
        people = self.chat_people()
        if people:
            chat = [len(people.get(t, ())) for t in range(lo, hi)]
            unit = "people"
        else:
            chat = [self.chat.get(t, 0) for t in range(lo, hi)] if (self.chat_on or self.chat_total) else None
            unit = "messages"
        try:
            sig, tok2 = brain.judge_signals(z[lo:hi], chat, lo, now, unit=unit, timeout=config.LIVE_AI_TIMEOUT)
            self.checks += 1
            self.tokens += tok2
        except Exception as e:  # noqa: BLE001
            sig = []
            self.job["ai"]["last_error"] = str(e)[-200:]
        added = 0
        for c in keep:
            if self.user_stopped or generation != self.review_gen:
                return
            # Match reaction signals with transcript candidates (accounting for 3-15s CDN/chat reaction delay)
            match = [m for m in sig if m["end"] >= c["start"] - 8 and m["start"] <= c["end"] + 16 and m["score"] >= 45]
            rs = max((m["score"] for m in match), default=0)
            verdict["reaction"] = rs
            both = bool(match)
            ok = both or (st["decide_mode"] == "either" and c["score"] >= 90) or (must and added == 0)
            if not ok:
                self.rejected += 1
                self._verdict(verdict, "Reaction judge said no, not clipped")
                continue
            if any(abs(c["start"] - k["start"]) < st["min_gap_min"] * 60 for k in self.job["clips"]):
                self._verdict(verdict, "Too close to the last clip")
                continue
            why = "Both judges agreed" if both else ("Words judge was very sure" if c["score"] >= 90 and
                                                     st["decide_mode"] == "either" else "Forced: no clip for a while")
            c["judges"] = {"words": c["score"], "reaction": rs or None, "why": why}
            c["reason"] = f"{c['reason']} ({why.lower()}.)"
            self._add_clip(c)
            self._verdict(verdict, "Clipped: " + why.lower())
            added += 1
            must = False
            if added >= (1 if every <= 2 else 2):
                break

    def _review_step(self, busy=False):
        """Buffered quality review: wait for a whole batch of stream, then have it looked at. `busy`: speech was
        written just now, so there may be more to come."""
        self.spike = self.said = None           # loudness, chat and "clip it" start no clips in this mode
        if self.user_stopped or self.ai_busy or (not self.ended and time.time() < self.review_after):
            return
        end = self.review_end + self._batch()
        if self.t_done < end:
            # the last batch waits until all of the stream's speech has been written
            if not self.ended or busy or len(self.pending) >= SR * 2 or not self._review_left():
                return
            end = self.t_done
        elif not self.ended and self.seg_clock < end - self.clock_fix and self.t_done - end < 120:
            return                              # the picture runs a little behind the sound: wait for it
        self._ask_ai((max(0.0, self.review_end - self._overlap()), end), "review")

    def _review_left(self) -> bool:
        """Whether a buffered review still has enough unreviewed stream for one more batch."""
        return bool(self.settings.get("live_review")) and self.t_done - self.review_end >= self.settings["min_len"]

    def _review_done(self, end):
        self.review_end = max(self.review_end, end)
        self.review_tries, self.review_after, self.review_pick = 0, 0.0, None
        self.review_pics = {}

    def _review_dropped(self, gen) -> bool:
        """Stop was pressed, or the review was turned off, since this check began: it goes no further."""
        return self.user_stopped or not self.settings.get("live_review") or gen != self.review_gen

    def _review_check(self, start, end):
        """Look over one batch (pictures and words), then look closely at the one moment picked. A clip is made
        only when both looks approve it. Nothing else makes one: no loudness fallback and no forced clip."""
        st, gen = dict(self.settings), self.review_gen
        if self._review_dropped(gen):
            return
        verdict = {"t": round(end), "transcript": None, "reaction": None, "trigger": "Buffered review"}
        self.last_check = end
        recent = [c for c in self.job["clips"] if c.get("reviewed") and c.get("status") not in ("dropped", "error", "cancelled")
                  and time.time() - c.get("made_at", 0) < 3600]
        if len(recent) >= st["live_per_hour"]:
            self.skipped += 1
            self._review_done(end)
            return self._verdict(verdict, f"Skipped: {st['live_per_hour']} clips this hour already")

        def usable(s, e):       # not clipped or turned down already, and not too close to another clip
            return not brain._overlaps(s, e, self.job["clips"] + self.review_no) and not any(
                abs(s - k["start"]) < st["min_gap_min"] * 60 for k in self.job["clips"])

        usage.set_context(self.job["creator"], self.job["title"] or "Live stream")
        title, up = self.job["title"], self.job["uploader"]
        focus = (st.get("live_review_focus"), st.get("focus"))
        timeout = config.LIVE_AI_TIMEOUT * 2      # many pictures take longer to read than words
        said = None

        def pictures_of(a, b, step, need=0.6):
            key = (a, b, step)
            with self.lock:
                cached = self.review_pics.get(key)
            if cached is not None:
                return cached
            pictures = review.sheets(segs, a, b, step, shift, need=need)
            with self.lock:
                if not self._review_dropped(gen):
                    self.review_pics[key] = pictures
            return pictures

        try:
            if not config.ai_ready():             # said before any pictures are made for nothing
                raise RuntimeError("The AI is not set up on this server.")
            game = self._game()
            with self.lock:
                segs, shift = list(self.segments), self.clock_fix
                words = [dict(w) for w in self.words if start <= w["s"] <= end]
            if segs and not self.review_pics:
                start = max(start, segs[0][1] + shift)      # footage from before this can't be looked at any more
            # a moment already picked whose close check failed is not looked for again: that look is paid for
            clip = self.review_pick[1] if self.review_pick and self.review_pick[0] == end else None
            if clip is None:
                if end - start < st["min_len"]:
                    self.skipped += 1
                    self._review_done(end)
                    return self._verdict(verdict, "Skipped: that part is no longer in the buffer")
                pictures = pictures_of(start, end, REVIEW_STEP)
                if self._review_dropped(gen):
                    return
                clip, tok = brain.review_buffer(words, start, end, pictures, title, up, st["min_len"], st["max_len"],
                                                st["min_score"], game, focus, timeout,
                                                taken=self.job["clips"] + self.review_no, usable=usable)
                self.checks += 1
                self.tokens += tok
                with self.lock:
                    if self._review_dropped(gen):
                        return
                    if clip:
                        self.review_pick = (end, clip)
            if clip and usable(clip["start"], clip["end"]):
                verdict["transcript"] = clip["score"]
                close = pictures_of(clip["start"], clip["end"], CHECK_STEP, need=0.9)
                if self._review_dropped(gen):
                    return
                said, tok = brain.check_buffer_clip(words, clip, close, title, up, st["min_score"], game, focus, timeout)
                self.checks += 1
                self.tokens += tok
        except Exception as e:  # noqa: BLE001 - a review that fails makes no clip
            if self._review_dropped(gen):
                return
            self.job["ai"]["last_error"] = str(e)[-200:]
            self.review_tries += 1
            if self.review_tries >= REVIEW_TRIES or self.ended:
                self._review_done(end)
                return self._verdict(verdict, "Review failed, no clip: " + str(e)[-80:])
            self.review_after = time.time() + REVIEW_RETRY
            return self._verdict(verdict, "Review waiting, trying again: " + str(e)[-80:])
        if self._review_dropped(gen):
            return
        self.job["ai"].pop("last_error", None)
        if said is None:
            self.skipped += 1
            result = "Skipped: no strong new moment in this batch"
        elif not said["approved"]:
            self.rejected += 1
            self.review_no = (self.review_no + [{"start": clip["start"], "end": clip["end"]}])[-20:]
            result = "Close check said no: " + said["reason"]
        else:
            clip = dict(clip, score=min(clip["score"], said["score"]), reviewed=True,
                        reason=f"{clip['reason']} (Passed both picture reviews.)")
            with self.lock:
                if self._review_dropped(gen):
                    return
                self._add_clip(clip)      # a waiting clip now holds its own footage
            result = "Clipped: both picture reviews agreed"
        self._review_done(end)            # only then is the batch's footage let go
        self._verdict(verdict, result)

    def _verdict(self, v, result):
        self.verdicts.append(dict(v, result=result))
        del self.verdicts[:-6]

    CLIP_WORDS = re.compile(r"\bclip(\s+(it|that|this))?\b", re.I)
    SAID_BEFORE, SAID_AFTER, SAID_GAP = 60, 15, 45

    def _triggers(self, new_words):
        """Built in: when someone says "clip" ("clip it", "clip that"), the AI looks at that moment as soon as its
        transcript is ready; people say it right after something worth clipping. Then the creator's own trigger
        phrases from Setup, which clip straight away with no AI check."""
        if self.settings.get("live_review"):
            return
        for w in new_words or []:
            if self.CLIP_WORDS.search(re.sub(r"[^a-z' ]", "", w["w"].lower())) and w["s"] - self.last_said > self.SAID_GAP \
                    and not self.said:
                self.said = {"t": w["s"], "why": 'Someone said "clip"'}
                self.last_said = w["s"]
        phrases = [p.strip().lower() for p in self.settings.get("trigger_words", "").split(",") if p.strip()]
        if not phrases or not new_words:
            return
        key = [_plain(w["w"]) for w in new_words]
        for p in phrases:
            parts = [_plain(x) for x in p.split()]
            for i in range(len(key) - len(parts) + 1):
                if key[i:i + len(parts)] == parts:
                    t = new_words[i]["s"]
                    if t - self.last_trigger > 45:
                        self.last_trigger = t
                        self.manual.append({"start": max(0.0, t - 30), "end": t + 2, "why": f'Someone said "{p}"'})

    def _manual_step(self):
        for req in [m for m in self.manual if m["end"] <= self.t_done or self.ended]:
            text = " ".join(w["w"] for w in self.words if req["start"] <= w["s"] <= req["end"])
            usage.set_context(self.job["creator"], self.job["title"] or "Live stream")
            try:
                c = brain.describe(text, self.job["title"], self.job["uploader"], game=self._game(),
                                   timeout=config.LIVE_AI_TIMEOUT)
            except Exception as e:  # noqa: BLE001
                # Someone asked for this clip by hand. A slow or broken AI costs it its hook, not the clip.
                self.job["ai"]["last_error"] = str(e)[-200:]
                c = {"score": 0, "category": "other", "hook": "", "title": self.job["title"],
                     "description": "", "hashtags": [], "highlight_words": []}
            self.manual.remove(req)
            c.update(start=round(req["start"], 2), end=round(min(req["end"], self.samples / SR), 2), score=0)
            if req.get("why"):
                c["reason"] = req["why"]
            self._add_clip(c)

    def _add_clip(self, c):
        self.n += 1
        c.update(id=f"clip{self.n:03d}", style=self.settings["style"], layout=self.settings["layout"],
                 captions=self.job["options"].get("captions", True), status="queued", version=0, made_at=time.time())
        if self.settings.get("handle"):
            c["handle"] = self.settings["handle"]
        if self.settings.get("handle_pos"):
            c["handle_pos"] = self.settings["handle_pos"]
        if self.settings.get("custom_layout"):
            c["custom_layout"] = self.settings["custom_layout"]
        if self.settings.get("facecam"):
            c["facecam"] = self.settings["facecam"]
        if self.job["options"].get("hook_text"):      # the person's own big text, in place of the AI's
            c["hook"] = self.job["options"]["hook_text"]
        if self.job["options"].get("description_text"):
            c["description"], c["fixed_description"] = self.job["options"]["description_text"], True
        else:
            hashtags.apply(c, self.words, self.job.get("title", ""), self.job.get("uploader", ""), self._game())
        with self.lock:
            self.job["clips"].append(c)
        jobs.save(self.job)
        jobs.submit_live(lambda: self._render(c))

    def _render(self, clip):
        """Runs on the render worker: copy the needed buffer pieces, then make the clip."""
        # The picture comes a few seconds behind the sound, and after a hiccup on the stream it can be a
        # minute behind. Wait for it while it is still being written: a clip is never cut down to a stub.
        began, moved_at = time.time(), time.time()
        with self.lock:
            seen = self.seg_clock
            video_start = clip["start"] - self.clock_fix
            video_end = clip["end"] - self.clock_fix
        while time.time() - began < 150:
            self._scan_segments()
            if self.ended or (self.segments and self.segments[-1][2] >= video_end + 1):
                break
            with self.lock:
                clock = self.seg_clock
            if clock > seen + 0.5:
                moved_at, seen = time.time(), clock       # the picture is still arriving: it will get there
            elif time.time() - moved_at > 20:
                break               # the picture has stopped arriving: waiting will not help
            time.sleep(1)
        with self.lock:
            segs = [s for s in self.segments if s[2] > video_start - PAD and s[1] < video_end + PAD and s[0].exists()]
        if not segs or segs[0][1] > video_start + 2:
            clip.update(status="error", error="That part of the stream is no longer in the buffer.")
            jobs.save(self.job)
            return
        if any(b[1] > a[2] + 2 for a, b in zip(segs, segs[1:])):
            # Pieces are missing in the middle: the clip would come out short, with its captions early.
            clip.update(status="error", error="That part of the stream was not recorded: the recording dropped out there.")
            jobs.save(self.job)
            return
        if "width" not in self.job:
            meta = media.probe(segs[0][0])
            self.job.update(width=meta["width"], height=meta["height"])
        lst = self.dir / "clips" / f"{clip['id']}.txt"
        lst.write_text("".join(f"file '{s[0].as_posix()}'\n" for s in segs), encoding="utf-8")
        src = self.dir / "clips" / f"{clip['id']}.src.ts"
        try:
            media.run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(lst),
                       "-c", "copy", str(src)])
        except Exception as e:  # noqa: BLE001
            clip.update(status="error", error=media_safe(e))
            jobs.save(self.job)
            return
        finally:
            lst.unlink(missing_ok=True)
        # Look for facecam in gameplay, splitscreen and custom layouts
        if clip.get("layout") in ("gameplay", "splitscreen", "custom"):
            if not clip.get("facecam"):
                if not self.facecam_checked:
                    self.facecam_box = self._find_facecam(src)
                    self.facecam_checked = True
                if self.facecam_box:
                    clip["facecam"] = self.facecam_box
        dur = segs[-1][2] - segs[0][1]
        offset = self._align(src, segs[0][1] + self.clock_fix, dur)
        self.clock_fix = offset - segs[0][1]  # the two clocks drift ~4 s an hour; start the next clip from here
        src_offset, src_end = round(offset, 2), round(offset + dur, 2)
        span = _clip_span(clip, src_offset, src_end)
        if span is None:
            # The end of the moment is not in the recorded picture: the picture can stop for a while on a
            # stream hiccup, and everything said meanwhile sits on the sound clock only. Cutting what is
            # there would make a clip that stops before its payoff, so this one is not made at all.
            src.unlink(missing_ok=True)
            clip.update(status="error", error="That part of the stream was not recorded: the picture stopped "
                                              "before the end of it.")
            jobs.save(self.job)
            return
        clip.update(src=str(src), src_offset=src_offset, src_end=src_end)
        clip["start"], clip["end"] = span
        jobs.render_one(self.job, clip, list(self.words))

    def _align(self, src, guess, dur):
        """Where `src` really starts on the transcript clock. The video pieces and the audio feed keep separate
        clocks that drift apart, so transcribe the clip's own audio and line its words up with the live words.
        Local speech model only: no AI calls."""
        key = lambda w: _plain(w).replace("'", "")
        try:
            wav = src.with_suffix(".wav")
            media.extract_audio(src, wav)
            heard = transcribe.transcribe(media.load_audio(wav), lang=self.job.get("lang") or "en")
            wav.unlink(missing_ok=True)
            with self.lock:
                near = [w for w in self.words if guess - 15 <= w["s"] <= guess + dur + 15]
            diffs = []
            for h in heard:
                k = key(h["w"])
                if len(k) < 3:
                    continue
                m = [w["s"] for w in near if key(w["w"]) == k and abs(w["s"] - (guess + h["s"])) < 8]
                if m:
                    diffs.append(min(m, key=lambda s: abs(s - (guess + h["s"]))) - h["s"])
            if len(diffs) >= 4:
                return float(np.median(diffs))
        except Exception:  # noqa: BLE001 - fall back to the piece clock
            pass
        return guess

    def clip_last(self, seconds):
        end = self.samples / SR
        if self.seg_clock and self.seg_clock + self.clock_fix < end:
            end = self.seg_clock + self.clock_fix        # the picture has not caught up with the sound: clip what was recorded
        if end < 5:
            raise ValueError("Nothing has been recorded yet.")
        self.manual.append({"start": max(0.0, end - seconds), "end": end})

    def _save_state(self):
        """Keep the recording clock across restarts. The caller holds the session lock."""
        self.job["live_state"] = {
            "saved_at": time.time(), "part": self.part, "part_starts": dict(self.part_starts),
            "part_base": dict(self.part_base), "started_at": self.started_at, "clock_fix": self.clock_fix,
            "samples": self.samples, "t_done": self.t_done, "last_check": self.last_check,
            "review_end": self.review_end, "n": self.n, "checks": self.checks, "tokens": self.tokens,
            "skipped": self.skipped, "rejected": self.rejected,
        }

    def _publish(self):
        elapsed = self.samples / SR
        lines = brain.make_lines([w for w in self.words if w["s"] >= self.t_done - 45])[-5:]
        with self.lock:
            self._save_state()
            sec = int(elapsed)
            self.job.update(
                duration=elapsed,
                live={"elapsed": round(elapsed), "buffer_sec": round(self.segments[-1][2] - self.segments[0][1]) if self.segments else 0,
                      "lines": [l["text"] for l in lines], "level": [round(x) for x in self.db[-60:]],
                      "chat": [self.chat.get(t, 0) for t in range(max(0, sec - 60), sec)] if self.chat_on or self.chat_total else None,
                      "checks": self.checks, "skipped": self.skipped, "tokens": self.tokens, "words": len(self.words),
                      "rejected": self.rejected, "verdicts": list(reversed(self.verdicts)),
                      "every_min": int(self.settings.get("ai_every_min", 3)) or 3,
                      "review_min": self._batch() // 60 if self.settings.get("live_review") else 0,
                      "auto": None,
                      "pending_clips": len(self.manual)})
        jobs.save(self.job)

    def _analyze(self):
        cid = self.job["creator"]
        started = False
        while True:
            busy = False
            try:
                if not self.user_stopped and not self.ended:      # a recording cannot run for ever
                    if time.time() - self.started_at > config.MAX_LIVE_HOURS * 3600:
                        self.stop(f"Stopped after {config.MAX_LIVE_HOURS:g} hours, the longest one recording can run")
                self._scan_segments()
                busy = self._transcribe_step()
                if not started and self.samples:
                    started = True
                    self.job.update(status="live", stage="Recording")
                    creators.log(cid, f"Recording started: {self.job['title']}")
                self._manual_step()
                # Three ways the AI is asked: on the creator's schedule (every N minutes), and always, when the
                # stream suddenly gets louder or chat busier, or when someone says "clip".
                every = int(self.settings.get("ai_every_min", 3)) or 3
                reviewing = self.settings.get("live_review")
                if not reviewing:
                    self._watch_spikes()
                sp, said = self.spike, self.said
                if self.user_stopped:
                    pass
                elif reviewing:
                    self._review_step(busy)
                elif said and (self.t_done >= said["t"] + self.SAID_AFTER or (self.ended and not busy)):
                    self.said = None
                    self._ask_ai((said["t"] - self.SAID_BEFORE, said["t"] + self.SAID_AFTER), said["why"])
                elif sp and (self.t_done >= sp["t"] + self.AUTO_AFTER or (self.ended and not busy)):
                    self.spike = None
                    self._ask_ai((sp["t"] - self.AUTO_BEFORE, sp["t"] + self.AUTO_AFTER), "Jump: " + sp["why"])
                elif self.t_done - self.last_check >= every * 60 or (self.ended and not busy and self.t_done > self.last_check):
                    self._ask_ai()
                self._publish()
            except Exception as e:  # noqa: BLE001
                self.job["ai"]["last_error"] = str(e)[-200:]
            # Leaving here must not happen while an AI check is still running: it may still be adding a
            # clip, and cleanup() deletes the buffer that clip is cut from. That is true after a stop as
            # well as at the end of a stream, so both wait for it. Stopping is still instant on the page:
            # stop() has already written the status.
            if ((self.user_stopped and not self.manual and not self.ai_busy)
                    or (self.ended and not busy and not self.ai_busy and not self._review_left()
                        and len(self.pending) < SR * 2 and not self.manual)):
                break
            if not busy:
                time.sleep(2)
        failed = bool(self.job.get("error")) and not started
        self.job.update(status="error" if failed else "done", stage="Could not record" if failed else self.end_note)
        jobs.save(self.job)
        creators.log(cid, f"Recording finished ({self.end_note.lower()}): {len(self.job['clips'])} clips, "
                          f"{round(self.samples / SR / 60)} min" if not failed else f"Recording failed: {self.job['error']}")

        if failed:
            alerts.notify(f"recording failed for {self.job['source']['name']}: {self.job['error']}")
        else:
            alerts.notify(f"recording finished for {self.job['source']['name']}: {len(self.job['clips'])} clips, "
                          f"{round(self.samples / SR / 60)} min.")

        def cleanup():  # runs after any queued renders, then frees the buffer
            for f in self.buf.glob("*"):
                f.unlink(missing_ok=True)
            self.finished = True
            SESSIONS.pop(self.job["id"], None)

        jobs.submit_live(cleanup)


def _clip_span(clip, src_offset, src_end):
    """The part of a clip the recorded picture really holds, or None when the end of it was never recorded.

    The clip's own times are on the transcript clock; the source file starts at `src_offset` and covers up to
    `src_end`. A second of give is allowed at the edges, because the picture stops between two frames."""
    if clip["end"] > src_end + 1:
        return None
    start, end = max(clip["start"], src_offset), min(clip["end"], src_end)
    return (start, end) if start < end else None


def _pieces_on_disk(s):
    """Rebuild the buffer index without reusing part numbers, including unfinished parts."""
    for f in s.buf.glob("p*"):
        m = re.fullmatch(r"p(\d+)(?:\.csv|_\d+\.ts)", f.name)
        if m:
            s.part = max(s.part, int(m[1]))
    s._scan_segments(prune=False)
    s.segments = [piece for piece in s.segments if piece[0].is_file()]


def _restore_session(job, creator):
    s = Session(job, creator)
    state = job.get("live_state") or {}
    s.part = int(state.get("part") or 0)
    s.part_starts = {int(k): v for k, v in state.get("part_starts", {}).items()}
    s.part_base = {int(k): v for k, v in state.get("part_base", {}).items()}
    for field in ("last_check", "started_at", "clock_fix", "review_end", "checks", "tokens", "skipped", "rejected"):
        if field in state:
            setattr(s, field, state[field])
    _pieces_on_disk(s)
    try:
        s.words = json.loads((s.dir / "words.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        pass
    spoken_end = max((w["e"] for w in s.words), default=0.0)
    elapsed = max(job.get("duration") or 0, state.get("samples", 0) / SR, s.seg_clock, spoken_end)
    s.samples = s.pending_base = round(elapsed * SR)
    s.t_done = elapsed
    if not state:
        s.last_check = elapsed
    s.db = [-100.0] * int(elapsed)
    s.n = max([state.get("n", 0), *[int(m[1]) for c in job["clips"]
                                   if (m := re.fullmatch(r"clip(\d+)", c["id"]))]])
    return s


def _finish_queued(s):
    todo = [c for c in s.job["clips"] if c.get("status") == "queued"]
    for clip in todo:
        if clip.get("src") and Path(clip["src"]).is_file():
            jobs.submit_live(lambda clip=clip: jobs.render_one(s.job, clip, list(s.words)))
        else:
            jobs.submit_live(lambda clip=clip: s._render(clip))
    return len(todo)


def recover(job):
    """Finish clips from a recording that could not continue."""
    c = creators.get(job["creator"]) or dict(creators.DEFAULTS)
    s = _restore_session(job, c)
    s.ended = True
    if job.get("was_live"):
        job.update(status="done", stage="Recording ended while Rushmark was closed")
    todo = _finish_queued(s)
    job.pop("was_live", None)
    jobs.save(job)

    def cleanup():
        for f in s.buf.glob("*"):
            f.unlink(missing_ok=True)
        job.pop("recover", None)
        jobs.save(job)
        if todo:
            creators.log(job["creator"], f"Recovered {todo} queued clip(s) after a restart")

    jobs.submit_live(cleanup)



def _plain(word: str) -> str:
    """A word reduced to its letters and digits, in any alphabet (no Arabic vowel marks), for matching words up."""
    return re.sub(r"[^\w']|_", "", transcribe.ARABIC_MARKS.sub("", word.lower()))


def start_session(creator: dict, url=None) -> dict:
    with _recording_lock:
        return _start_session(creator, url)


def _start_session(creator: dict, url=None) -> dict:
    url = normalize(url or creator.get("channel") or "")
    if not re.match(r"^https?://[^/]+\.[^/]+/", url + "/"):
        raise ValueError("Add this creator's channel link first.")
    if active_for(creator["id"]):
        raise ValueError("This creator is already being recorded.")
    if not media.site_allowed(url):
        raise ValueError("Channel links must be from YouTube, Twitch or Kick.")
    if media.is_youtube(url) and media.youtube_paused():
        raise ValueError(media.YT_BLOCKED.replace("download videos", "record YouTube streams")
                         .replace("Upload the video file instead, or use a Twitch or Kick link. YouTube links",
                                  "Twitch and Kick streams still work. YouTube"))
    if len(active_mine()) >= config.MAX_LIVE_PER_USER:
        raise ValueError(f"You're already recording {len(active_mine())} streams, the most this server allows at once. Stop one first.")
    if len(active()) >= config.MAX_LIVE_TOTAL or (active() and load.busy()):
        raise ValueError("Rushmark is recording as many streams as it can right now. Try again in a little while.")
    from . import fetch_model, tools
    if tools.missing():
        raise ValueError(tools.HELP)
    lang = creator.get("lang") if fetch_model.known(creator.get("lang")) else fetch_model.DEFAULT
    if lang != fetch_model.DEFAULT and not transcribe.REMOTE and not fetch_model.ready(lang):
        raise ValueError(f"This creator speaks {fetch_model.label(lang)}, and its speech model isn't on this computer "
                         "yet. Add it in Settings → Speech models (an admin can do this), then start recording again.")
    job = jobs.create({"type": "live", "url": url, "name": f"{creator['name']} live"}, {}, enqueue=False,
                      creator=creator["id"], kind="live")
    job.update(status="live", stage="Connecting to the stream", lang=lang)
    jobs.save(job)
    Session(job, creator).start()
    return job


def _watch_user(uid):
    """Start recording any of this user's auto-record creators who have gone live."""
    from . import profiles
    with ctx.as_user(uid):
        try:
            todo = [c for c in creators.all_creators() if c["auto_watch"] and c["channel"]]
            if not todo:
                return
        except Exception:  # noqa: BLE001
            return
        for c in todo:
            _watch_one(c)


def check_now(cid):
    """Auto-record was just turned on: look now, on a thread, instead of waiting for the next round."""
    uid = ctx.uid()

    def run():
        from . import profiles
        with ctx.as_user(uid):
            c = creators.get(cid)
            if not c or not c["auto_watch"] or not c["channel"]:
                return
            for url in c.get("channels", {}).values():
                profiles._live.pop(url.rstrip("/").lower(), None)     # a fresh answer, not one from two minutes ago
            _watch_one(c)
            profiles.refresh(cid, force=True)
    threading.Thread(target=run, daemon=True).start()


def _watch_one(c):
    """Start recording this auto-record creator if they are live on any of their channels."""
    from . import profiles
    try:
        if active_for(c["id"]) or len(active_mine()) >= config.MAX_LIVE_PER_USER or len(active()) >= config.MAX_LIVE_TOTAL or (active() and load.busy()):
            return
        # the chosen channel first, then their other platforms
        urls = [c["channel"]] + [u for u in c.get("channels", {}).values() if u != c["channel"]]
        for url in urls:
            # one shared "are they live?" answer per channel, however many people follow it
            if not profiles.live_shared(profiles.platform_of(url), url).get("live"):
                continue
            if media.is_youtube(url):
                # check YouTube will hand over the stream before making a recording that could only fail
                if media.youtube_paused():
                    continue
                try:
                    resolve(normalize(url))
                except NotLive:
                    continue
            start_session(c, url)
            where = creators.platform_key(url).title()
            creators.log(c["id"], f"Went live on {where}: recording started automatically")
            alerts.notify(f"{c['name']} went live on {where}, recording started.")
            break
    except NotLive:
        pass
    except Exception as e:  # noqa: BLE001
        creators.log(c["id"], f"Auto-record check failed: {str(e)[-150:]}")


def watch_loop():
    """Every two minutes, start recording any creator set to auto-record who has gone live. Covers every user,
    several at a time, so the round stays short however many accounts there are."""
    from concurrent.futures import ThreadPoolExecutor
    time.sleep(20)
    pool = ThreadPoolExecutor(max_workers=8, thread_name_prefix="watch")
    while True:
        t0 = time.time()
        try:
            list(pool.map(_watch_user, auth.user_ids()))
        except Exception:  # noqa: BLE001
            pass
        time.sleep(max(15, 120 - (time.time() - t0)))


def _resume_recording(job):
    from . import tools
    creator = creators.get(job["creator"])
    if not creator or active_for(job["creator"]):
        return False
    if not media.site_allowed(job["source"]["url"]) or tools.missing():
        return False
    if len(active_mine()) >= config.MAX_LIVE_PER_USER or len(active()) >= config.MAX_LIVE_TOTAL or (active() and load.busy()):
        raise RuntimeError("No recording slot available yet.")
    try:
        info = resolve(job["source"]["url"])
    except NotLive as e:
        if e.__cause__ is not None:
            raise
        return False
    if job.get("stream_id") and info.get("stream_id") and job["stream_id"] != info["stream_id"]:
        return False
    with _recording_lock:
        if jobs.get(job["id"]) is not job or active_for(job["creator"]):
            return False
        if len(active_mine()) >= config.MAX_LIVE_PER_USER or len(active()) >= config.MAX_LIVE_TOTAL:
            raise RuntimeError("No recording slot available yet.")
        s = _restore_session(job, creator)
        job.update(status="live", stage="Resuming the recording", duration=s.samples / SR, error=None)
        job.pop("was_live", None)
        job.pop("recover", None)
        jobs.save(job)
        _finish_queued(s)
        s.start(info)
    creators.log(job["creator"], "Recording picked up again after a server update")
    return True


def _resume_recordings(paused):
    for attempt in range(6):
        left = []
        for job in paused:
            with ctx.as_user(job["user"]):
                if jobs.get(job["id"]) is not job:
                    continue
                try:
                    if _resume_recording(job):
                        continue
                except (NotLive, RuntimeError, OSError):
                    if attempt < 5:
                        left.append(job)
                        continue
                recover(job)
        if not left:
            return
        paused = left
        time.sleep(30)


def start():
    paused = []
    for job in jobs.all_jobs():
        with ctx.as_user(job["user"]):
            saved_at = (job.get("live_state") or {}).get("saved_at") or job.get("was_live")
            if job.get("creator") and saved_at and time.time() - saved_at < RESUME_WITHIN and job.get("was_live"):
                paused.append(job)
            elif job.get("was_live") or job.get("recover"):
                recover(job)
    if paused:
        threading.Thread(target=_resume_recordings, args=(paused,), daemon=True).start()
    threading.Thread(target=watch_loop, daemon=True).start()
