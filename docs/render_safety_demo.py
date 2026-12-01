"""Render a full camera review at a reduced analysis rate and native playback rate."""

from __future__ import annotations

import argparse
import subprocess
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2

from shopfloor import ppe
from shopfloor.gui_worker import _write_workbook
from shopfloor.pipeline import Pipeline
from shopfloor.preset import load_preset
from shopfloor.report import build_report


@dataclass(frozen=True)
class Video:
    path: Path
    fps: float
    width: int
    height: int
    frames: int

    @classmethod
    def read(cls, path: Path) -> Video:
        cap = cv2.VideoCapture(str(path))
        try:
            fps = cap.get(cv2.CAP_PROP_FPS)
            frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if not cap.isOpened() or not fps or not frames:
                raise OSError(f"Could not read video metadata from {path}")
            return cls(path, fps, int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                       int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), frames)
        finally:
            cap.release()


@contextmanager
def encoder(args, target: Path, video: Video):
    """Write a seekable MP4 and publish its filename after the encoder exits."""
    staged = target.with_suffix(".partial.mp4")
    quality = (["-c:v", "h264_nvenc", "-preset", "p4", "-rc", "vbr", "-cq", "22",
                "-b:v", "0", "-maxrate", "8M", "-bufsize", "16M"] if args.nvenc
               else ["-c:v", "libx264", "-preset", "veryfast", "-crf", "21"])
    process = subprocess.Popen(
        [args.ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
         "-f", "rawvideo", "-pixel_format", "bgr24",
         "-video_size", f"{video.width}x{video.height}", "-framerate", str(video.fps),
         "-i", "pipe:0", "-an", *quality, "-pix_fmt", "yuv420p", "-movflags",
         "+faststart", str(staged)],
        stdin=subprocess.PIPE,
    )
    try:
        def write(frame):
            process.stdin.write(memoryview(frame).cast("B"))

        yield write
    except BaseException:
        process.kill()
        process.wait()
        raise
    else:
        process.stdin.close()
        if process.wait():
            raise RuntimeError(f"FFmpeg could not finish {target}")
        staged.replace(target)
    finally:
        process.stdin.close()


def make_proxy(args, source: Video, path: Path) -> Video:
    rate = round(source.fps / args.stride, 6)
    quality = (["-c:v", "h264_nvenc", "-preset", "p5", "-rc", "constqp", "-qp", "15"]
               if args.nvenc else ["-c:v", "libx264", "-preset", "veryfast", "-crf", "15"])
    subprocess.run(
        [args.ffmpeg, "-hide_banner", "-loglevel", "error", "-i", str(source.path),
         "-an", "-vf", f"select='not(mod(n,{args.stride}))',setpts=N/({rate}*TB)",
         "-r", str(rate), *quality, "-pix_fmt", "yuv420p", str(path)],
        check=True,
    )
    proxy = Video.read(path)
    if proxy.frames != (source.frames + args.stride - 1) // args.stride:
        raise RuntimeError("The analysis proxy does not cover the complete source.")
    return proxy


def render_stabilized(args, pipe: Pipeline, source: Video, target: Path):
    index = pipe._stable_frame_index()
    scene = pipe._stable_scene_index()
    capture = cv2.VideoCapture(str(source.path))
    try:
        with encoder(args, target, source) as write:
            for frame_index in range(source.frames):
                ok, frame = capture.read()
                if not ok:
                    raise OSError(f"The source ended at frame {frame_index} of {source.frames}.")
                current, remainder = divmod(frame_index, args.stride)
                weight = remainder / args.stride
                following = index.get(current + 1, {})
                tracks = {}
                for tid, (box, activity, status, regions) in index.get(current, {}).items():
                    if weight and tid in following:
                        box = tuple(a + (b - a) * weight for a, b in zip(box, following[tid][0]))
                    info = {"box": tuple(map(int, box)), "state": activity, "keypoints": None}
                    if status is not None:
                        info.update(ppe=status, ppe_regions=regions)
                    tracks[tid] = info
                pipe._annotate(frame, tracks)
                if current in scene:
                    pipe._annotate_scene(frame, (frame_index, *scene[current]))
                write(frame)
                if (frame_index + 1) % max(1, round(source.fps * 60)) == 0:
                    print(f"Stabilized video {100 * (frame_index + 1) / source.frames:.0f}%", flush=True)
    finally:
        capture.release()


def run(args, source: Video, proxy: Video, output: Path):
    profile, _ = load_preset(args.preset)
    profile.video_path = str(proxy.path)
    profile.fps, profile.width, profile.height = proxy.fps, proxy.width, proxy.height
    profile.process_range.start_frame = 0
    profile.process_range.end_frame = -1
    profile.ppe.enabled = True
    if args.stride > 1:
        profile.thresholds.track_buffer = max(1, round(profile.thresholds.track_buffer / args.stride))
        profile.thresholds.tile_every = min(profile.thresholds.tile_every, 2)

    pipe = Pipeline(profile)
    started = time.monotonic()
    with encoder(args, output / "annotated.mp4", proxy) as write:
        for frame in pipe.run():
            write(frame.frame)
            done = frame.frame_index + 1
            if done % max(1, round(proxy.fps * 60)) == 0 or done == proxy.frames:
                rate = done / (time.monotonic() - started)
                print(f"Analysis {100 * done / proxy.frames:.0f}% ({rate:.1f} fps)", flush=True)

    profile.video_path = str(source.path)
    timeline = pipe.ppe_timeline_df()
    events = pipe.events_df(timeline)
    ppe.write_tables(output, profile, timeline, events)
    events.to_csv(output / "events.csv", index=False)
    pipe.timeline_df().to_csv(output / "timeline.csv", index=False)
    pipe.tracks_detail_df().to_csv(output / "tracks_detail.csv", index=False)
    pipe.summary_df().to_csv(output / "track_summary.csv", index=False)
    pipe.smoothed_summary_df().to_csv(output / "track_summary_smoothed.csv", index=False)
    if profile.scene.enabled:
        pipe.scene_timeline_df().to_csv(output / "scene_timeline.csv", index=False)
    _write_workbook(pipe, profile, output / "report.xlsx", events, timeline)
    build_report(pipe, profile, output / "report.html", events, video_name="annotated.mp4",
                 ppe_timeline=timeline)
    render_stabilized(args, pipe, source, output / "stabilized.mp4")
    build_report(pipe, profile, output / "report.html", events, video_name="annotated.mp4",
                 stabilized_name="stabilized.mp4", ppe_timeline=timeline)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("output", type=Path, help="new directory for the finished exports")
    parser.add_argument("--preset", default="demo-lite")
    parser.add_argument("--ffmpeg", default="ffmpeg", help="FFmpeg executable or path")
    parser.add_argument("--stride", type=int, default=3, help="analyse every Nth source frame")
    parser.add_argument("--nvenc", action="store_true", help="use NVIDIA video encoding")
    args = parser.parse_args()
    if args.stride < 1:
        parser.error("--stride must be at least 1")
    cv2.setNumThreads(3)
    source = Video.read(args.video.resolve())
    output = args.output.resolve()
    output.mkdir(parents=True)
    with TemporaryDirectory(prefix="analysis-", dir=output) as folder:
        proxy = source if args.stride == 1 else make_proxy(args, source, Path(folder) / source.path.name)
        run(args, source, proxy, output)
    print(output)


if __name__ == "__main__":
    main()
