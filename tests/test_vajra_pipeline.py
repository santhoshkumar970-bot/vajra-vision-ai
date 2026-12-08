import csv
import json
import sqlite3
import sys
from pathlib import Path
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from day2_preprocess import (
    assess_frame_quality,
    enhance_low_visibility,
    resize_with_aspect_ratio,
)
from day4_vajra_engine import VajraAlertStore
from day7_shift_export import export_shift_csv


def test_preprocess_quality_gate_and_clahe():
    # Flat uniform image should fail the Laplacian sharpness threshold
    blurry = np.full((240, 320), 128, dtype=np.uint8)
    q_blur = assess_frame_quality(blurry)
    assert q_blur["is_blurry"] is True
    assert q_blur["sharpness_score"] == 0.0

    # High-contrast checkerboard should pass sharpness gate
    sharp = np.zeros((240, 320), dtype=np.uint8)
    sharp[::2, ::2] = 255
    q_sharp = assess_frame_quality(sharp)
    assert q_sharp["is_blurry"] is False
    assert q_sharp["sharpness_score"] > 100.0

    # Resize & CLAHE enhancement preserve aspect ratio and output shape
    bgr = np.random.randint(0, 255, (1200, 1600, 3), dtype=np.uint8)
    resized = resize_with_aspect_ratio(bgr, max_dim=800)
    assert max(resized.shape[:2]) == 800
    enhanced = enhance_low_visibility(resized)
    assert enhanced.shape == resized.shape


def test_sqlite_alert_store_and_csv_export(tmp_path: Path):
    db_file = tmp_path / "test_alerts.db"
    csv_file = tmp_path / "test_shift.csv"
    store = VajraAlertStore(db_path=str(db_file))

    event_id = store.log_event(
        {
            "source_file": "sector_north.jpg",
            "status": "ANALYZED",
            "quality_gate": {"sharpness_score": 1420.5, "mean_brightness": 118.2},
            "inference_latency_ms": 9520.0,
            "detections": [
                {"label": "flood water", "confidence": 0.42, "bbox_xyxy": [10, 20, 300, 400]}
            ],
        }
    )
    assert event_id == 1

    # Verify CRITICAL severity classification from high-severity label
    with sqlite3.connect(db_file) as conn:
        row = conn.execute(
            "SELECT source_file, max_severity, detection_count FROM frame_events WHERE id = ?",
            (event_id,),
        ).fetchone()
    assert row == ("sector_north.jpg", "CRITICAL", 1)

    # Export to CSV and verify column structure
    exported = export_shift_csv(db_path=db_file, csv_out=csv_file)
    assert exported == 1
    with open(csv_file, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1
    assert rows[0]["source_file"] == "sector_north.jpg"
    assert rows[0]["severity"] == "CRITICAL"
    assert "flood water:0.42" in rows[0]["detected_hazards"]
