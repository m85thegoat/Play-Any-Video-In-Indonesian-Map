import argparse
import os
import subprocess
import sys
import tempfile
from contextlib import closing
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np

from coast import Coastlines
from panel import Panel

CREDIT = (
    "Sentinel-2 cloudless by EOX IT Services GmbH (Contains modified Copernicus Sentinel data 2016). "
    "Cropped and color graded. https://s2maps.eu/ | https://creativecommons.org/licenses/by-sa/4.0/ | "
    "Province boundaries: BIG via wilayah-id."
)


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render a video with Indonesian satellite tiles.")
    parser.add_argument("input", type=Path, nargs="?", help="Local video file. Omit to open a file picker.")
    parser.add_argument("output", type=Path, nargs="?", help="New MP4 filename")
    parser.add_argument("--mode", choices=["auto", "coast", "tone"], default="auto")
    parser.add_argument("--grid", type=int, default=9, help="Grid density from 4 to 24")
    parser.add_argument("--fps", type=int, default=30, help="Output frame rate from 1 to 60")
    parser.add_argument("--threshold", type=int, default=128, help="Luminance cutoff from 1 to 254")
    parser.add_argument("--seconds", type=float, help="Convert just the first N seconds")
    parser.add_argument("--plain", action="store_true", help="Hide the information panel and tile labels")
    parser.add_argument("--play", action="store_true", help="Open the finished MP4 in your video player")
    options = parser.parse_args()
    if not 4 <= options.grid <= 24 or not 1 <= options.fps <= 60 or not 1 <= options.threshold <= 254:
        parser.error("Use grid 4–24, fps 1–60, and threshold 1–254.")
    if options.seconds is not None and not (0 < options.seconds < float("inf")):
        parser.error("The duration must be a positive number.")
    return options


def pick_file() -> Path:
    try:
        import tkinter
        from tkinter.filedialog import askopenfilename

        root = tkinter.Tk()
        root.withdraw()
        path = askopenfilename(title="Choose a video")
        root.destroy()
    except Exception as error:
        raise RuntimeError("No file picker available. Run python nusantara.py input.mp4") from error
    if not path:
        raise SystemExit(0)
    return Path(path)


def dimensions(width: int, height: int) -> tuple[int, int]:
    ratio = width / height
    if not 0.20 <= ratio <= 5:
        raise ValueError("Use a video with a display aspect ratio between 1:5 and 5:1.")
    if width >= height:
        return 2 * round(360 * ratio), 720
    return 720, 2 * round(360 / ratio)


def encode_command(source: Path, target: Path, size: tuple[int, int], fps: int, audio: str) -> list[str]:
    w, h = size
    command = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-hide_banner",
        "-loglevel",
        "error",
        "-nostdin",
        "-f",
        "rawvideo",
        "-pixel_format",
        "bgr24",
        "-video_size",
        f"{w}x{h}",
        "-framerate",
        str(fps),
        "-i",
        "pipe:0",
    ]
    if audio:
        command += ["-i", str(source), "-map", "0:v:0", "-map", "1:a:0?", "-c:a", "copy" if audio == "aac" else "aac"]
        if audio != "aac":
            command += ["-b:a", "160k"]
    return command + [
        "-map_metadata",
        "-1",
        "-metadata",
        f"comment={CREDIT}",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-threads",
        "4",
        "-crf",
        "22",
        "-maxrate",
        "2400k",
        "-bufsize",
        "4600k",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(target),
    ]


def render(source: Path, target: Path, options: argparse.Namespace) -> None:
    filters = f"fps={options.fps},scale=w='min(640,iw)':h='max(1,round(ow/dar))':flags=area"
    read_params = ["-vf", filters]
    if options.seconds is not None:
        read_params += ["-t", str(options.seconds)]
    stream = imageio_ffmpeg.read_frames(str(source), pix_fmt="gray", bits_per_pixel=8, output_params=read_params)
    with closing(stream):
        metadata = next(stream)
        width, height = metadata["size"]
        size = dimensions(width, height)
        coast = Coastlines(*size, options.grid, not options.plain)
        panel = None if options.plain else Panel(coast, width < height)
        out_width, out_height = size
        if panel:
            if width < height:
                out_height += 320
            else:
                out_width += 320
        audio = metadata.get("audio_codec", "")
        command = encode_command(source, target, (out_width, out_height), options.fps, audio)
        if options.seconds is not None:
            command[-1:-1] = ["-t", str(options.seconds)]
        print(f"{source.name}  |  {out_width}x{out_height}  |  {options.fps} fps  |  {coast.count} tiles", flush=True)
        tone = options.mode == "tone"
        count = 0
        with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
            try:
                for number, raw in enumerate(stream):
                    gray = np.frombuffer(raw, np.uint8).reshape(height, width)
                    if options.mode == "auto" and number % max(1, options.fps // 3) == 0:
                        sample = gray[::5, ::5]
                        midtones = np.mean((sample > 24) & (sample < 231))
                        tone = midtones > (0.08 if tone else 0.25)
                    indices, mask, score = coast.match(gray, options.threshold)
                    frame = coast.paint(indices, gray, tone)
                    if panel:
                        frame = panel.draw(frame, gray, indices, mask, score, number, options.fps)
                    encoder.stdin.write(memoryview(frame))
                    count = number + 1
                    if count % options.fps == 0:
                        print(
                            f"\r{count / options.fps:6.1f}s  |  {count:6d} frames  |  {score:.1f}% mask match",
                            end="",
                            flush=True,
                        )
            finally:
                encoder.stdin.close()
        if encoder.returncode or not count:
            raise RuntimeError("No complete output. Check the input video and the FFmpeg error above.")
        print(f"\nRendered {count} frames.")


def play(path: Path) -> None:
    if os.name == "nt":
        os.startfile(str(path))
    else:
        subprocess.run(["open" if sys.platform == "darwin" else "xdg-open", str(path)], check=True)


def main() -> None:
    args = arguments()
    source = (args.input or pick_file()).expanduser().resolve()
    output = (args.output or source.with_name(source.stem + "-Indonesia.mp4")).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"Missing input: {source}")
    if output.suffix.lower() != ".mp4":
        raise ValueError("The output filename must end in .mp4")
    if output.exists():
        raise FileExistsError(f"File already exists. Choose another name: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    with tempfile.TemporaryDirectory(dir=output.parent) as folder:
        temp = Path(folder) / "video.mp4"
        render(source, temp, args)
        temp.rename(output)
    print(output)
    if args.play or args.input is None:
        play(output)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit("Cancelled.")
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError, cv2.error) as exc:
        sys.exit(f"Error: {exc}")
