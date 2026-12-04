import cv2
import json
import sqlite3
import sys
import time
import torch
from datetime import datetime, timezone
from pathlib import Path
from PIL import Image
from torchvision.ops import batched_nms
from transformers import Owlv2ForObjectDetection, Owlv2Processor

from day2_preprocess import (
    assess_frame_quality,
    enhance_low_visibility,
    resize_with_aspect_ratio,
)

# Pin PyTorch to all 4 logical threads on Intel i5-7300U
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

HIGH_SEVERITY_LABELS = {"fire flames", "thick smoke", "flood water", "collapsed debris"}


class VajraAlertStore:
    """Lightweight offline SQLite persistence layer for VAJRA Engine 2."""

    def __init__(self, db_path: str = "outputs/vajra_alerts.db"):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _init_schema(self) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS frame_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp_utc TEXT NOT NULL,
                    source_file TEXT NOT NULL,
                    status TEXT NOT NULL,
                    sharpness_score REAL,
                    mean_brightness REAL,
                    inference_ms REAL,
                    detection_count INTEGER NOT NULL,
                    max_severity TEXT NOT NULL,
                    detections_json TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def log_event(self, payload: dict) -> int:
        quality = payload.get("quality_gate", {})
        detections = payload.get("detections", [])
        has_critical = any(d["label"] in HIGH_SEVERITY_LABELS for d in detections)
        severity = "CRITICAL" if has_critical else ("ADVISORY" if detections else "CLEAR")

        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute(
                """
                INSERT INTO frame_events (
                    timestamp_utc, source_file, status, sharpness_score,
                    mean_brightness, inference_ms, detection_count,
                    max_severity, detections_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    datetime.now(timezone.utc).isoformat(),
                    payload["source_file"],
                    payload["status"],
                    quality.get("sharpness_score"),
                    quality.get("mean_brightness"),
                    payload.get("inference_latency_ms", 0.0),
                    len(detections),
                    severity,
                    json.dumps(detections),
                ),
            )
            conn.commit()
            return cursor.lastrowid


class VajraProductionEngine:
    def __init__(
        self,
        model_id: str = MODEL_ID,
        prompts: list[str] = DEFAULT_HAZARD_PROMPTS,
        db_path: str = "outputs/vajra_alerts.db",
    ):
        print(f"[VAJRA] Initializing Engine 2 ({model_id})...")
        t0 = time.perf_counter()
        self.prompts = prompts
        self.processor = Owlv2Processor.from_pretrained(model_id)
        self.model = Owlv2ForObjectDetection.from_pretrained(model_id)
        self.model.eval()

        # Pre-tokenize text queries once to avoid per-frame tokenizer overhead
        self.cached_text_inputs = self.processor(
            text=[self.prompts], return_tensors="pt"
        )
        self.store = VajraAlertStore(db_path=db_path)
        self.init_seconds = round(time.perf_counter() - t0, 2)
        print(f"[VAJRA] Engine ready in {self.init_seconds}s")

    def process_frame(
        self,
        image_path: str,
        score_threshold: float = 0.18,
        nms_iou_threshold: float = 0.45,
        output_dir: str = "outputs",
    ) -> dict:
        t_start = time.perf_counter()
        path = Path(image_path)
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)

        # Stage 1: Day 2 OpenCV Quality Gate & CLAHE Enhancement
        raw_bgr = cv2.imread(str(path))
        if raw_bgr is None:
            raise FileNotFoundError(f"Could not load image at: {path}")

        resized_bgr = resize_with_aspect_ratio(raw_bgr, max_dim=1024)
        gray = cv2.cvtColor(resized_bgr, cv2.COLOR_BGR2GRAY)
        quality = assess_frame_quality(gray)

        if quality["is_blurry"]:
            payload = {
                "status": "SKIPPED_BLURRY",
                "source_file": path.name,
                "quality_gate": quality,
                "detections": [],
            }
            payload["event_id"] = self.store.log_event(payload)
            return payload

        enhanced_bgr = enhance_low_visibility(resized_bgr)
        rgb_array = cv2.cvtColor(enhanced_bgr, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(rgb_array)
        orig_h, orig_w = rgb_array.shape[:2]

        # Stage 2: OWLv2 Inference using cached text tokens
        t_inf = time.perf_counter()
        image_inputs = self.processor(images=pil_image, return_tensors="pt")
        model_inputs = {**self.cached_text_inputs, **image_inputs}

        with torch.no_grad():
            outputs = self.model(**model_inputs)

        target_sizes = torch.tensor([[orig_h, orig_w]])
        raw_results = self.processor.post_process_grounded_object_detection(
            outputs=outputs,
            target_sizes=target_sizes,
            threshold=score_threshold,
            text_labels=[self.prompts],
        )[0]
        inference_ms = round((time.perf_counter() - t_inf) * 1000, 2)

        # Stage 3: Class-Aware NMS Deduplication
        boxes = raw_results["boxes"]
        scores = raw_results["scores"]
        labels = raw_results["text_labels"]

        detections = []
        annotated_bgr = enhanced_bgr.copy()

        if len(boxes) > 0:
            label_to_id = {name: idx for idx, name in enumerate(self.prompts)}
            class_ids = torch.tensor([label_to_id[lbl] for lbl in labels])
            keep_indices = batched_nms(boxes, scores, class_ids, nms_iou_threshold)

            for idx in keep_indices.tolist():
                x1, y1, x2, y2 = [round(float(c), 1) for c in boxes[idx].tolist()]
                conf = round(float(scores[idx].item()), 3)
                label = labels[idx]

                detections.append(
                    {
                        "label": label,
                        "confidence": conf,
                        "bbox_xyxy": [x1, y1, x2, y2],
                    }
                )

                color = (0, 69, 255) if label in HIGH_SEVERITY_LABELS else (255, 180, 0)
                pt1, pt2 = (int(x1), int(y1)), (int(x2), int(y2))
                cv2.rectangle(annotated_bgr, pt1, pt2, color, 2)
                cv2.putText(
                    annotated_bgr,
                    f"{label}: {conf:.2f}",
                    (pt1[0], max(pt1[1] - 8, 15)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    color,
                    2,
                )

        annotated_file = out_path / f"day4_{path.stem}_annotated.jpg"
        cv2.imwrite(str(annotated_file), annotated_bgr)

        payload = {
            "status": "ANALYZED",
            "model": MODEL_ID,
            "source_file": path.name,
            "frame_dimensions": [orig_h, orig_w],
            "quality_gate": quality,
            "raw_proposals": len(boxes),
            "deduplicated_detections": len(detections),
            "inference_latency_ms": inference_ms,
            "total_pipeline_ms": round((time.perf_counter() - t_start) * 1000, 2),
            "detections": detections,
        }
        payload["event_id"] = self.store.log_event(payload)

        with open(out_path / "day4_latest.json", "w") as f:
            json.dump(payload, f, indent=2)

        return payload


if __name__ == "__main__":
    target = sys.argv[1] if len(sys.argv) > 1 else "data/sample_frames/realflood.jpg"
    engine = VajraProductionEngine()
    result = engine.process_frame(target)
    print(json.dumps(result, indent=2))
