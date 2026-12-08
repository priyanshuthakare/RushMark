"""One clip out of a long HLS video (Twitch VODs): the playlist is cut down to the few pieces the clip needs.

A long Twitch video is HLS: one init piece, then thousands of ten-second pieces. Asking ffmpeg to seek into that
whole playlist came back as a file with no streams in it at all, which the app reported as "This file has no video
track". These checks cover the shortcut that replaced it, and the fallback that keeps other services working.
Runs against the code directly; nothing leaves this machine."""
import os
import sys
import tempfile
from pathlib import Path

os.environ["PEAKCUT_DATA"] = tempfile.mkdtemp(prefix="pc-hls-")
os.environ["DATABASE_URL"] = ""
sys.path.insert(0, ".")
from studio import media  # noqa: E402

fails = []


def check(name, ok, extra=""):
    print(("PASS " if ok else "FAIL ") + name + (f"  {extra}" if extra and not ok else ""))
    ok or fails.append(name)


# a playlist shaped like Twitch's: an init piece, then 30 ten-second pieces with relative addresses
PIECES = 30
PLAYLIST = "\n".join(["#EXTM3U", "#EXT-X-VERSION:6", "#EXT-X-TARGETDURATION:10", "#EXT-X-PLAYLIST-TYPE:EVENT",
                      "#EXT-X-MEDIA-SEQUENCE:0", '#EXT-X-MAP:URI="init-0.mp4"']
                     + [line for i in range(PIECES) for line in ("#EXTINF:10.000,", f"{i}.mp4")]
                     + ["#EXT-X-ENDLIST"]) + "\n"
MANIFEST = "https://cdn.example/abcdef_720p60/index-muted-ABC123.m3u8"
HEADERS = {"User-Agent": "TwitchClient/1.0", "Referer": "https://www.twitch.tv/"}

read = media._read_playlist(PLAYLIST)
check("every piece is read", read is not None and len(read[0]) == PIECES, str(read and len(read[0])))
check("the init piece is found", read is not None and read[1] == "init-0.mp4", str(read and read[1]))
check("pieces know where they start", read is not None and read[0][0][0] == 0.0 and read[0][7][0] == 70.0,
      str(read and read[0][7][0]))
check("a playlist of byte ranges is left alone", media._read_playlist("#EXTM3U\n#EXT-X-BYTERANGE:100@0\n0.ts\n") is None)
check("a playlist with nothing in it is left alone", media._read_playlist("#EXTM3U\n#EXT-X-ENDLIST\n") is None)


# ---- the real lookup: yt-dlp says what the video is, and what to ask its playlist with
class FakeYdlInfo:
    """yt-dlp, as the real lookup uses it. Only the two calls it makes are answered."""

    def __init__(self, opts=None):
        self.opts = opts or {}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def extract_info(self, url, download=False):
        check("the lookup downloads nothing", download is False)
        return {"formats": [{"protocol": "m3u8_native", "url": MANIFEST, "http_headers": dict(HEADERS)}]}

    def build_format_selector(self, spec):
        return lambda formats, data=None: (formats["formats"] if isinstance(formats, dict) else formats)


real_ydl = media._ydl
media._ydl = FakeYdlInfo
try:
    address, headers = media._hls_playlist("https://www.twitch.tv/videos/1", 720)
finally:
    media._ydl = real_ydl
check("the lookup finds the playlist", address == MANIFEST, address)
check("and keeps the headers the service wants", headers == HEADERS, str(headers))


class FakeAnswer:
    def __init__(self, text):
        self._bytes = text.encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def geturl(self):
        return MANIFEST

    def read(self, size=-1):
        return self._bytes[:size] if size >= 0 else self._bytes


asked = []
real_urlopen = media.urllib.request.urlopen


def fake_urlopen(request, timeout=None):
    asked.append((getattr(request, "full_url", str(request)), dict(request.header_items())))
    return FakeAnswer(PLAYLIST)


media.urllib.request.urlopen = fake_urlopen
try:
    where = Path(tempfile.mkdtemp(prefix="pc-hls-small-")) / "_pieces_clip01.m3u8"
    # a 20 second clip at 131s, padded 20s either side: pieces 11 to 17 are enough
    small, began = media._small_playlist(MANIFEST, 131.0, 151.0, where, headers=headers)
    check("the playlist is asked for once", [a[0] for a in asked] == [MANIFEST], str(asked))
    check("and asked for with the headers the service wants",
          asked and asked[0][1].get("User-agent") == HEADERS["User-Agent"], str(asked[:1]))
    check("a playlist is written", small is not None and Path(small).is_file())
    text = Path(small).read_text(encoding="utf-8") if small else ""
    check("only the pieces the clip needs", text.count("#EXTINF:") == 7, str(text.count("#EXTINF:")))
    check("it begins where the app is told it begins", began == 110.0, str(began))
    check("the init piece is kept and made a full address",
          '#EXT-X-MAP:URI="https://cdn.example/abcdef_720p60/init-0.mp4"' in text, text[:400])
    check("piece addresses are made full", "https://cdn.example/abcdef_720p60/11.mp4" in text, text[:600])
    check("the piece numbers carry on from the original", "#EXT-X-MEDIA-SEQUENCE:11" in text, text[:400])
    check("it ends, so ffmpeg stops asking", text.rstrip().endswith("#EXT-X-ENDLIST"))

    # a clip near the very end must not run past the playlist
    last, last_began = media._small_playlist(MANIFEST, 295.0, 320.0, where)
    last_text = Path(last).read_text(encoding="utf-8") if last else ""
    check("a clip at the end stops at the end", last is not None and "30.mp4" not in last_text, last_text[-300:])

    # ---- addresses ffmpeg must not be sent to: the playlist comes from outside, and it will open local files
    media.urllib.request.urlopen = lambda request, timeout=None: FakeAnswer(
        "#EXTM3U\n#EXTINF:10.000,\nfile:///etc/passwd\n#EXT-X-ENDLIST\n")
    check("a piece pointing at a local file is refused", media._small_playlist(MANIFEST, 0.0, 5.0, where) == (None, 0.0))
    media.urllib.request.urlopen = lambda request, timeout=None: FakeAnswer(
        '#EXTM3U\n#EXT-X-MAP:URI="file:///etc/passwd"\n#EXTINF:10.000,\n0.mp4\n#EXT-X-ENDLIST\n')
    check("an init piece pointing at a local file is refused", media._small_playlist(MANIFEST, 0.0, 5.0, where) == (None, 0.0))
    media.urllib.request.urlopen = lambda request, timeout=None: FakeAnswer(
        "#EXTM3U\n#EXTINF:10.000,\ndata:text/plain,hello\n#EXT-X-ENDLIST\n")
    check("a piece that is not a web address is refused", media._small_playlist(MANIFEST, 0.0, 5.0, where) == (None, 0.0))
    check("a playlist that is not a web address is refused", media._small_playlist("file:///tmp/x.m3u8", 0.0, 5.0, where) == (None, 0.0))
finally:
    media.urllib.request.urlopen = real_urlopen


# ---- which way download_section goes
real_hls, real_part = media._hls_playlist, media._fetch_hls_part
calls = []


class FakeYdl:
    def __init__(self, opts=None):
        calls.append(opts or {})

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def download(self, urls):
        calls.append({"downloaded": list(urls)})


out = Path(tempfile.mkdtemp(prefix="pc-hls-out-"))
try:
    # 1. HLS: the shortcut is used and yt-dlp is never asked for a range
    calls.clear()
    media._hls_playlist = lambda url, height: (MANIFEST, HEADERS)
    media._fetch_hls_part = lambda m3u8, headers, d, stem, a, b, exact: out / "clip01.mp4"
    (out / "clip01.mp4").write_bytes(b"x" * 8192)
    media._ydl = FakeYdl
    got = media.download_section("https://www.twitch.tv/videos/1", out, "clip01", 10.0, 20.0)
    check("an HLS video uses the shortcut", Path(got).name == "clip01.mp4")
    check("yt-dlp is not asked for a range download", calls == [], str(calls))

    # 2. HLS but a playlist the shortcut does not understand: the old way still runs
    calls.clear()
    media._fetch_hls_part = lambda *a, **k: None
    try:
        media.download_section("https://www.twitch.tv/videos/1", out, "clip02", 10.0, 20.0)
        check("an unusual playlist falls back to yt-dlp", False, "no error raised")
    except RuntimeError:
        check("an unusual playlist falls back to yt-dlp", any("download_ranges" in c for c in calls if isinstance(c, dict)))

    # 3. not HLS at all (YouTube and friends): unchanged behaviour
    calls.clear()
    media._hls_playlist = lambda url, height: ("", {})
    try:
        media.download_section("https://www.youtube.com/watch?v=x", out, "clip03", 10.0, 20.0)
    except RuntimeError:
        pass
    check("a video that is not HLS is left to yt-dlp", any("download_ranges" in c for c in calls if isinstance(c, dict)))

    # 4. the service refusing to say what it is must not break the download
    calls.clear()

    def boom(url, height):
        raise ValueError("not today")

    media._hls_playlist = boom
    try:
        media.download_section("https://www.twitch.tv/videos/1", out, "clip04", 10.0, 20.0)
    except RuntimeError:
        pass
    check("a service that will not say is handled", any("download_ranges" in c for c in calls if isinstance(c, dict)))
finally:
    media._hls_playlist, media._fetch_hls_part, media._ydl = real_hls, real_part, real_ydl

# A real fragmented playlist needs its initialization file before FFmpeg can read a range.
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread


class QuietFiles(SimpleHTTPRequestHandler):
    def log_message(self, *_):
        pass


with tempfile.TemporaryDirectory(prefix="pc-hls-fragmented-") as work:
    root = Path(work)
    media.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=25:duration=8",
               "-f", "lavfi", "-i", "sine=frequency=450:sample_rate=48000:duration=8",
               "-c:v", "libx264", "-g", "25", "-c:a", "aac", "-hls_time", "1", "-hls_list_size", "0",
               "-hls_segment_type", "fmp4", "-hls_segment_filename", "part%02d.m4s", "vod.m3u8"], cwd=root)
    with ThreadingHTTPServer(("127.0.0.1", 0), partial(QuietFiles, directory=work)) as server:
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            address = f"http://127.0.0.1:{server.server_port}/vod.m3u8"
            part = media._fetch_hls_part(address, {}, root, "sample", 3.0, 5.0, exact=True)
            info = media.probe(part)
            check("a fragmented range opens with picture and audio",
                  info["width"] == 320 and abs(info["duration"] - 2.0) < 0.15, info)
        finally:
            server.shutdown()
            worker.join()

print("ALL PASSED" if not fails else f"{len(fails)} failed")
sys.exit(1 if fails else 0)
