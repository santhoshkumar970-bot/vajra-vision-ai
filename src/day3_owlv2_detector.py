import cv2
import json
import time
import torch
from PIL import Image
from pathlib import Path
from transformers import Owlv2Processor, Owlv2ForObjectDetection

from day2_preprocess import (
    assess_frame_quality,
    resize_with_aspect_ratio,
    enhance_low_visibility,
)

# Optimize PyTorch CPU thread scheduling for Intel i5-7300U (2 cores / 4 threads)
torch.set_num_threads(4)

MODEL_ID = "google/owlv2-base-patch16"

DEFAULT_HAZARD_PROMPTS = [
    "fire flames",
    "thick smoke",
    "flood water",
    "collapsed debris",
    "person",
    "vehicle",
]


class VajraZeroShotDetector:
    def __init__(self, model_id: str = MODEL_ID):
        print(f"[VAJRA] Loading {model_id} onto CPU...")
        t0 = time.perf_counter()
        self.processor = Owlv2Processor.from_pretrained(model_id)
        self.model = Owlv2ForObjectDetection.from_pretrained(model_id)
        self.model.eval()
        self.load_time_s = round(time.perf_counter() - t0, 2)
        print(f"[VAJRA] Model ready in {self.load_time_s}s")

    def analyze_frame(
        self,
        image_path: str,
        prompts: list[str] = DEFAULT_HAZARD_PROMPTS,
        score_threshold: float = 0.15,
        output_dir: str = "outputs",
    ) -> dict:
        total_start = time.perf_counter()
        path = Path(image_path)
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)

        # --- Stage 1: Day 2 Deterministic OpenCV Gatekeeper ---
        raw_bgr = cv2.imread(str(path))
        if raw_bgr is None:
            raise FileNotFoundError(f"Could not load image at: {path}")

        resized_bgr = resize_with_aspect_ratio(raw_bgr, max_dim=1024)
        gray = cv2.cvtColor(resized_bgr, cv2.COLOR_BGR2GRAY)
        quality = assess_frame_quality(gray)

        if quality["is_blurry"]:
            return {
                "status": "SKIPPED_LOW_QUALITY",
                "source_file": path.name,
                "quality_gate": quality,
                "detections": [],
            }

        enhanced_bgr = enhance_low_visibility(resized_bgr)
        rgb_array = cv2.cvtColor(enhanced_bgr, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(rgb_array)
        orig_h, orig_w = rgb_array.shape[:2]

        # --- Stage 2: OWLv2 Zero-Shot Inference ---
        inf_start = time.perf_counter()
        text_queries = [prompts]
        inputs = self.processor(text=text_queries, images=pil_image, return_tensors="pt")

        with torch.no_grad():
            outputs = self.model(**inputs)

        # Rescale normalized boxes from padded 960x960 back to (orig_h, orig_w)
        target_sizes = torch.tensor([[orig_h, orig_w]])
        results = self.processor.post_process_grounded_object_detection(
            outputs=outputs,
            target_sizes=target_sizes,
            threshold=score_threshold,
            text_labels=text_queries,
        )[0]
        inference_ms = round((time.perf_counter() - inf_start) * 1000, 2)

        # --- Stage 3: Format Detections & Annotate Visual Output ---
        annotated_bgr = enhanced_bgr.copy()
        detections = []

        for box, score, label in zip(
            results["boxes"], results["scores"], results["text_labels"]
        ):
            x1, y1, x2, y2 = [round(float(coord), 1) for coord in box.tolist()]
            conf = round(float(score.item()), 3)

            detections.append(
                {
                    "label": label,
                    "confidence": conf,
                    "bbox_xyxy": [x1, y1, x2, y2],
                }
            )

            pt1, pt2 = (int(x1), int(y1)), (int(x2), int(y2))
            cv2.rectangle(annotated_bgr, pt1, pt2, (0, 140, 255), 2)
            cv2.putText(
                annotated_bgr,
                f"{label}: {conf:.2f}",
                (pt1[0], max(pt1[1] - 8, 15)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 140, 255),
                2,
            )

        cv2.imwrite(str(out_path / "day3_annotated.jpg"), annotated_bgr)

        payload = {
            "status": "ANALYZED",
            "model": MODEL_ID,
            "source_file": path.name,
            "frame_dimensions": [orig_h, orig_w],
            "quality_gate": quality,
            "inference_latency_ms": inference_ms,
            "total_pipeline_ms": round((time.perf_counter() - total_start) * 1000, 2),
            "detection_count": len(detections),
            "detections": detections,
        }

        with open(out_path / "day3_detections.json", "w") as f:
            json.dump(payload, f, indent=2)

        return payload


if __name__ == "__main__":
    detector = VajraZeroShotDetector()
    result = detector.analyze_frame("data/sample_frames/test.jpg")
    print(json.dumps(result, indent=2))
