"""Cut the person out of a video, for "text behind your head" and similar layering.

Runs the U2-Net human-segmentation model (via rembg + onnxruntime) on every
frame and writes the person on a transparent background as a QuickTime
Animation (qtrle) .mov with alpha. Stack it on top of your text layer:

    background (source)  ->  text / graphics  ->  person cutout (this output)

Usage:
    python helpers/segment_person.py <input> -o <edit>/person.mov
    python helpers/segment_person.py <input> -o person.mov --start 2.0 --end 6.5
    python helpers/segment_person.py <input> -o matte.mp4 --mask-only   # white-on-black matte

Example composite (title behind the speaker; title.mov rendered with alpha
by Remotion/HyperFrames/PIL; trim source with the same --start/--end):

    ffmpeg -i source.mp4 -i title.mov -i person.mov -filter_complex \
      "[0:v][1:v]overlay=0:0[bg];[bg][2:v]overlay=0:0" -c:a copy out.mp4

The model downloads once (~176 MB) from GitHub releases into ~/.u2net, so
Hugging Face is not needed. On CPU expect a few frames per second, so pass
--start/--end for just the shot that needs it.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import subprocess
import sys
import urllib.request
from pathlib import Path

MODEL = "u2net_human_seg"
MODEL_URL = f"https://github.com/danielgatis/rembg/releases/download/v0.0.0/{MODEL}.onnx"


def ensure_model() -> None:
    home = Path(os.environ.get("U2NET_HOME", Path.home() / ".u2net"))
    path = home / f"{MODEL}.onnx"
    if path.exists() and path.stat().st_size > 100_000_000:
        return
    home.mkdir(parents=True, exist_ok=True)
    print(f"downloading {MODEL} model (~176 MB)...", file=sys.stderr)
    urllib.request.urlretrieve(MODEL_URL, path)


def frame_rate(path: Path) -> str:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=r_frame_rate", "-of", "json", str(path)],
        capture_output=True, text=True, check=True,
    ).stdout
    return json.loads(out)["streams"][0]["r_frame_rate"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", type=Path)
    ap.add_argument("-o", "--output", type=Path, required=True)
    ap.add_argument("--start", type=float, default=None, help="seconds")
    ap.add_argument("--end", type=float, default=None, help="seconds")
    ap.add_argument("--mask-only", action="store_true", help="write a white-on-black matte (H.264) instead")
    args = ap.parse_args()

    try:
        import numpy as np
        from PIL import Image
        from rembg import new_session, remove
    except ImportError:
        sys.exit("needs rembg + onnxruntime: pip install rembg onnxruntime")

    ensure_model()
    session = new_session(MODEL)

    trim: list[str] = []
    if args.start is not None:
        trim += ["-ss", str(args.start)]
    if args.end is not None:
        trim += ["-to", str(args.end)]
    fps = frame_rate(args.input)

    # ffmpeg auto-rotates on decode, so take the size from a decoded frame, not metadata.
    first = subprocess.run(
        ["ffmpeg", "-v", "error", *trim, "-i", str(args.input), "-frames:v", "1",
         "-f", "image2pipe", "-vcodec", "png", "-"],
        capture_output=True, check=True,
    ).stdout
    w, h = Image.open(io.BytesIO(first)).size

    dec = subprocess.Popen(
        ["ffmpeg", "-v", "error", *trim, "-i", str(args.input),
         "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        stdout=subprocess.PIPE,
    )
    if args.mask_only:
        in_fmt, enc_args = "gray", ["-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p"]
    else:
        in_fmt, enc_args = "rgba", ["-c:v", "qtrle", "-pix_fmt", "argb"]
    enc = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", in_fmt,
         "-s", f"{w}x{h}", "-r", fps, "-i", "-", *enc_args, str(args.output)],
        stdin=subprocess.PIPE,
    )

    n = 0
    frame_bytes = w * h * 3
    while True:
        buf = dec.stdout.read(frame_bytes)
        if len(buf) < frame_bytes:
            break
        rgb = np.frombuffer(buf, np.uint8).reshape(h, w, 3)
        mask = np.asarray(remove(Image.fromarray(rgb), session=session, only_mask=True))
        enc.stdin.write(mask.tobytes() if args.mask_only else np.dstack([rgb, mask]).tobytes())
        n += 1
        if n % 25 == 0:
            print(f"  {n} frames", file=sys.stderr)
    enc.stdin.close()
    dec.wait()
    if enc.wait() != 0:
        sys.exit("ffmpeg encode failed")
    print(f"wrote {args.output} ({n} frames)")


if __name__ == "__main__":
    main()
