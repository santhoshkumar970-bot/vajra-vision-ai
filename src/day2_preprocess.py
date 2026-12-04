import cv2
import numpy as np
import json
import time
from pathlib import Path


def assess_frame_quality(gray_frame: np.ndarray, blur_threshold: float = 100.0) -> dict:
    """Evaluates sharpness using Laplacian variance and average brightness."""
    laplacian_var = float(cv2.Laplacian(gray_frame, cv2.CV_64F).var())
    mean_brightness = float(np.mean(gray_frame))
    
    return {
        "sharpness_score": round(laplacian_var, 2),
        "is_blurry": laplacian_var < blur_threshold,
        "mean_brightness": round(mean_brightness, 2),
        "is_low_light": mean_brightness < 50.0
    }


def resize_with_aspect_ratio(image: np.ndarray, max_dim: int = 1024) -> np.ndarray:
    """Downscales image cleanly if either dimension exceeds max_dim."""
    h, w = image.shape[:2]
    if max(h, w) <= max_dim:
        return image
    
    scale = max_dim / float(max(h, w))
    new_w, new_h = int(w * scale), int(h * scale)
    return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)


def enhance_low_visibility(bgr_image: np.ndarray) -> np.ndarray:
    """Applies CLAHE on the L-channel (LAB color space) to cut through smoke/haze."""
    lab = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced_l = clahe.apply(l_channel)
    
    merged_lab = cv2.merge((enhanced_l, a_channel, b_channel))
    return cv2.cvtColor(merged_lab, cv2.COLOR_LAB2BGR)


def run_day2_pipeline(image_path: str, output_dir: str = "outputs"):
    start_time = time.perf_counter()
    path = Path(image_path)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # 1. Load BGR image
    raw_bgr = cv2.imread(str(path))
    if raw_bgr is None:
        raise FileNotFoundError(f"Could not load image at: {path}")

    # 2. Resize to protect CPU/RAM budget
    resized_bgr = resize_with_aspect_ratio(raw_bgr, max_dim=1024)

    # 3. Grayscale conversion & Quality Gate
    gray = cv2.cvtColor(resized_bgr, cv2.COLOR_BGR2GRAY)
    quality_metrics = assess_frame_quality(gray)

    # 4. Contrast enhancement for hazy/dark disaster frames
    enhanced_bgr = enhance_low_visibility(resized_bgr)

    # 5. Convert BGR -> RGB (Ready for OWLv2 / Hugging Face tensor conversion)
    model_ready_rgb = cv2.cvtColor(enhanced_bgr, cv2.COLOR_BGR2RGB)

    elapsed_ms = round((time.perf_counter() - start_time) * 1000, 2)

    # Save visual comparison & metadata JSON
    cv2.imwrite(str(out_path / "day2_enhanced.jpg"), enhanced_bgr)
    
    telemetry = {
        "source_file": path.name,
        "original_shape": list(raw_bgr.shape),
        "processed_shape": list(model_ready_rgb.shape),
        "preprocessing_latency_ms": elapsed_ms,
        "quality_gate": quality_metrics,
        "route_to_owlv2": not quality_metrics["is_blurry"]
    }

    with open(out_path / "day2_telemetry.json", "w") as f:
        json.dump(telemetry, f, indent=2)

    print(json.dumps(telemetry, indent=2))


if __name__ == "__main__":
    run_day2_pipeline("data/sample_frames/test.jpg")
