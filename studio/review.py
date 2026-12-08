"""Pictures from the live buffer, for the buffered quality review (see Session._review_check in live.py).

Single frames are read from the buffer pieces and laid out on a few sheets, each frame with its second printed
above it. Reading frame by frame means a gap in the recording, or a stream that changes size halfway, never
shifts the times printed on the pictures."""
import io
import subprocess

from PIL import Image, ImageDraw, ImageFont

from . import media

W, H, LABEL = 320, 180, 24
COLS, ROWS = 4, 5           # frames on one sheet: small enough that a model still sees each of them
MAX_FRAMES = 100


def _frame(piece, at):
    """One frame of a buffer piece, `at` seconds into it, or None when it can't be read."""
    try:
        out = subprocess.run(
            # -ss after -i: seeking inside a short piece with one keyframe finds nothing, so it is read from its start
            ["ffmpeg", "-nostdin", "-v", "error", "-i", piece.name, "-ss", f"{max(0.0, at):.2f}", "-frames:v", "1",
             "-vf", f"scale={W}:{H}:force_original_aspect_ratio=decrease,pad={W}:{H}:(ow-iw)/2:(oh-ih)/2",
             "-pix_fmt", "rgb24", "-f", "rawvideo", "-"],
            # run inside the buffer folder: a short name keeps very deep folders working on Windows
            cwd=piece.parent, capture_output=True, timeout=30, creationflags=media.NO_WINDOW)
    except (OSError, subprocess.SubprocessError):
        return None
    return Image.frombytes("RGB", (W, H), out.stdout) if len(out.stdout) == W * H * 3 else None


def sheets(segments, start, end, step, shift=0.0, need=0.6):
    """JPEG contact sheets of the stretch `start` to `end`, one frame every `step` seconds.

    `segments` are (file, start, end) on the video pieces' clock; `shift` is how far that clock is behind the
    transcript's (as last measured), so the second printed on a frame lines up with the transcript, give or take a
    few seconds on a very long stream. Raises ValueError when
    less than `need` (a share from 0 to 1) of the frames could be read: a review never passes on pictures it
    did not see."""
    times, t = [], float(start)
    while t < end and len(times) < MAX_FRAMES:
        times.append(t)
        t += step
    frames = []
    for t in times:
        v = t - shift
        hit = next((s for s in segments if s[1] <= v < s[2]), None)
        # never ask for the very end of a piece: there is no frame left there to read
        img = _frame(hit[0], min(v - hit[1], hit[2] - hit[1] - 0.2)) if hit else None
        if img:
            frames.append((t, img))
    if not frames or len(frames) < need * len(times):
        raise ValueError("Not enough of the video could be read for a visual review.")
    font = ImageFont.load_default(size=18)
    out = []
    for first in range(0, len(frames), COLS * ROWS):
        group = frames[first:first + COLS * ROWS]
        sheet = Image.new("RGB", (COLS * W, -(-len(group) // COLS) * (H + LABEL)), "#121214")
        draw = ImageDraw.Draw(sheet)
        for i, (t, img) in enumerate(group):
            x, y = (i % COLS) * W, (i // COLS) * (H + LABEL)
            draw.text((x + 6, y + 2), f"{t:.0f}s", font=font, fill="white")
            sheet.paste(img, (x, y + LABEL))
        buf = io.BytesIO()
        sheet.save(buf, format="JPEG", quality=85)
        out.append(buf.getvalue())
    return out
