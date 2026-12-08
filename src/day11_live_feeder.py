import argparse
import sys
import time
from pathlib import Path
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from day2_preprocess import assess_frame_quality, resize_with_aspect_ratio

INCOMING_DIR = Path("data/incoming_feed")
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def count_queued_frames(feed_dir: Path) -> int:
    if not feed_dir.exists():
        return 0
    return len([p for p in feed_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS])


def run_live_feeder(
    source: str = "0",
    interval_sec: float = 3.0,
    motion_threshold: float = 8.0,
    max_queue: int = 3,
    max_frames: int = 0,
) -> int:
    """
    Captures frames from a webcam index ('0'), RTSP URL, or video file,
    filters out static or blurry frames, and drops keyframes into data/incoming_feed/
    for asynchronous pickup by Day 9's Watch-Folder Telemetry Engine.
    """
    INCOMING_DIR.mkdir(parents=True, exist_ok=True)
    cap_source = int(source) if source.isdigit() else source
    cap = cv2.VideoCapture(cap_source)
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video/camera source: {source}")

    print(f"[VAJRA Feeder] Connected to source={source} | interval={interval_sec}s | max_queue={max_queue}")
    prev_small_gray = None
    last_emit_ts = 0.0
    emitted = 0

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                print("[VAJRA Feeder] End of stream or camera read failed.")
                break

            now = time.time()
            if (now - last_emit_ts) < interval_sec:
                time.sleep(0.05)
                continue

            # Backpressure guard: wait if Day 9 watcher queue is full
            queued = count_queued_frames(INCOMING_DIR)
            if queued >= max_queue:
                print(f"[VAJRA Feeder] Backpressure active ({queued}/{max_queue} queued). Waiting...")
                last_emit_ts = now
                continue

            resized = resize_with_aspect_ratio(frame, max_dim=1024)
            gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)

            # Fast blur gate before saving to disk
            quality = assess_frame_quality(gray)
            if quality["is_blurry"]:
                print(f"[VAJRA Feeder] Skipped blurry frame (sharpness={quality['sharpness_score']})")
                last_emit_ts = now
                continue

            # Scene-change gate using downsampled grayscale MAD
            small_gray = cv2.resize(gray, (160, 120))
            if prev_small_gray is not None:
                mad = float(np.mean(cv2.absdiff(small_gray, prev_small_gray)))
                if mad < motion_threshold:
                    last_emit_ts = now
                    continue

            prev_small_gray = small_gray
            last_emit_ts = now
            emitted += 1

            ts_tag = time.strftime("%Y%m%d_%H%M%S", time.gmtime())
            out_path = INCOMING_DIR / f"stream_{ts_tag}_{emitted:04d}.jpg"
            cv2.imwrite(str(out_path), resized, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
            print(f"[VAJRA Feeder] Queued keyframe #{emitted} -> {out_path.name} (sharpness={quality['sharpness_score']})")

            if max_frames > 0 and emitted >= max_frames:
                print(f"[VAJRA Feeder] Reached max_frames={max_frames}. Stopping.")
                break
    except KeyboardInterrupt:
        print("\n[VAJRA Feeder] Stopped by operator.")
    finally:
        cap.release()

    return emitted


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="VAJRA Engine 2 Motion-Gated Stream Feeder")
    parser.add_argument("--source", default="0", help="Camera index ('0'), RTSP URL, or path to .mp4 file")
    parser.add_argument("--interval", type=float, default=3.0, help="Minimum seconds between emitted frames")
    parser.add_argument("--motion", type=float, default=8.0, help="Mean pixel delta threshold (0 disables gate)")
    parser.add_argument("--max-queue", type=int, default=3, help="Pause capture when incoming_feed reaches N files")
    parser.add_argument("--max-frames", type=int, default=0, help="Stop after N emitted keyframes (0 = unlimited)")
    args = parser.parse_args()

    run_live_feeder(
        source=args.source,
        interval_sec=args.interval,
        motion_threshold=args.motion,
        max_queue=args.max_queue,
        max_frames=args.max_frames,
    )
