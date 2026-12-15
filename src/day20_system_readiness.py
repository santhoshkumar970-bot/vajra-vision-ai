import argparse
import json
import os
import platform
import sqlite3
import sys
import time
from pathlib import Path
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from day4_vajra_engine import VajraAlertStore
from day6_stream_engine import DB_PATH, OUTPUT_DIR
from day12_production_router import enable_sqlite_wal
import day13_spatial_command as day13
import day17_command_briefing as day17
import day18_secure_command as day18
import day19_resilient_bundle as day19


def run_readiness_audit(
    db_path: Path = DB_PATH,
    output_dir: Path = OUTPUT_DIR,
    report_path: Path | None = None,
) -> dict:
    """
    Execute an offline end-to-end system readiness and CPU pipeline benchmark.
    Verifies SQLite WAL, schema migrations, bundled Leaflet GIS assets,
    LAN authentication key, synthetic frame preprocessing, and ZIP bundle generation.
    """
    t_start = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)
    db_path.parent.mkdir(parents=True, exist_ok=True)

    # 1. Database + WAL + Schema Checks
    VajraAlertStore(db_path=str(db_path))
    enable_sqlite_wal(db_path)
    day13.ensure_spatial_schema(db_path)
    day17.ensure_node_registry_table(db_path)
    day18.ensure_audit_table(db_path)

    with sqlite3.connect(db_path) as conn:
        journal_mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
        total_events = conn.execute("SELECT COUNT(*) FROM frame_events").fetchone()[0]

    # 2. Synthetic OpenCV Quality Gate + CLAHE CPU Benchmark (640x480)
    t_cv = time.perf_counter()
    synthetic = np.random.default_rng(42).integers(40, 220, size=(480, 640, 3), dtype=np.uint8)
    gray = cv2.cvtColor(synthetic, cv2.COLOR_BGR2GRAY)
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    lab = cv2.cvtColor(synthetic, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced_bgr = cv2.cvtColor(cv2.merge([clahe.apply(l_chan), a_chan, b_chan]), cv2.COLOR_LAB2BGR)
    cv_ms = round((time.perf_counter() - t_cv) * 1000.0, 2)

    # 3. Offline Asset & Security Checks
    leaflet_js_ok = Path("static/vendor/leaflet.js").exists()
    leaflet_css_ok = Path("static/vendor/leaflet.css").exists()
    active_key = day18.load_or_create_node_key()

    # 4. Offline Evidence Bundle Verification
    t_zip = time.perf_counter()
    zip_bytes = day19.build_offline_evidence_zip(db_path, output_dir, sector_filter="ALL")
    zip_ms = round((time.perf_counter() - t_zip) * 1000.0, 2)

    total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
    report = {
        "engine": "VAJRA-Engine-2",
        "release": "v13.0.0-day20",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "host": {
            "platform": platform.platform(),
            "python_version": platform.python_version(),
            "cpu_count": os.cpu_count(),
        },
        "checks": {
            "sqlite_wal_active": journal_mode.lower() == "wal",
            "offline_leaflet_bundled": leaflet_js_ok and leaflet_css_ok,
            "lan_key_configured": bool(active_key),
            "evidence_zip_bytes": len(zip_bytes),
            "recorded_events": int(total_events),
        },
        "benchmarks_ms": {
            "opencv_gate_and_clahe_640x480_ms": cv_ms,
            "evidence_zip_build_ms": zip_ms,
            "total_audit_ms": total_ms,
        },
        "status": "PASS" if (journal_mode.lower() == "wal" and len(zip_bytes) > 0) else "WARN",
    }

    target = report_path or (output_dir / "vajra_readiness_report.json")
    target.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="VAJRA Engine 2 — System Readiness & CPU Benchmark CLI")
    parser.add_argument("--db", default=str(DB_PATH), help="Path to SQLite database")
    parser.add_argument("--out", default=str(OUTPUT_DIR), help="Directory for readiness JSON output")
    args = parser.parse_args()

    result = run_readiness_audit(db_path=Path(args.db), output_dir=Path(args.out))
    print(json.dumps(result, indent=2))
