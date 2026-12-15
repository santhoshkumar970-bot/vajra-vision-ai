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

def test_live_feeder_synthetic_video(tmp_path: Path, monkeypatch):
    import day11_live_feeder as feeder

    # Create a tiny synthetic 4-frame MP4 with sharp alternating patterns
    video_path = tmp_path / "synthetic_drone.mp4"
    writer = cv2.VideoWriter(
        str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (320, 240)
    )
    for i in range(4):
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        cv2.rectangle(frame, (20 + i * 40, 30), (120 + i * 40, 180), (255, 255, 255), -1)
        cv2.line(frame, (0, i * 50), (319, 239), (0, 200, 255), 3)
        writer.write(frame)
    writer.release()

    feed_out = tmp_path / "incoming_feed"
    monkeypatch.setattr(feeder, "INCOMING_DIR", feed_out)

    emitted = feeder.run_live_feeder(
        source=str(video_path),
        interval_sec=0.0,
        motion_threshold=1.0,
        max_queue=5,
        max_frames=2,
    )
    assert emitted == 2
    assert len(list(feed_out.glob("stream_*.jpg"))) == 2

def test_sqlite_wal_and_processed_feed_retention(tmp_path: Path):
    import os
    import time
    from day12_production_router import enable_sqlite_wal, purge_old_processed_files

    db_file = tmp_path / "wal_test.db"
    VajraAlertStore(db_path=str(db_file))
    enable_sqlite_wal(db_file)

    with sqlite3.connect(db_file) as conn:
        mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
    assert mode.lower() == "wal"

    feed_dir = tmp_path / "processed_feed"
    feed_dir.mkdir()
    old_file = feed_dir / "old_frame.jpg"
    fresh_file = feed_dir / "fresh_frame.jpg"
    old_file.write_bytes(b"old")
    fresh_file.write_bytes(b"fresh")

    # Backdate old_file by 48 hours
    old_ts = time.time() - (48 * 3600)
    os.utime(old_file, (old_ts, old_ts))

    removed = purge_old_processed_files(feed_dir, max_age_hours=24.0)
    assert removed == 1
    assert not old_file.exists()
    assert fresh_file.exists()

def test_spatial_sector_inference_and_geojson_export(tmp_path: Path):
    from day13_spatial_command import (
        attach_spatial_metadata,
        build_geojson_feature_collection,
        infer_sector_from_filename,
    )

    assert infer_sector_from_filename("drone_sector_north_04.jpg") == "SECTOR-NORTH"
    assert infer_sector_from_filename("cam-sector-east.png") == "SECTOR-EAST"
    assert infer_sector_from_filename("random_capture.jpg") == "UNASSIGNED"

    db_file = tmp_path / "spatial_test.db"
    store = VajraAlertStore(db_path=str(db_file))
    ev_id = store.log_event(
        {
            "source_file": "drone_sector_north_04.jpg",
            "status": "ANALYZED",
            "quality_gate": {"sharpness_score": 980.0, "mean_brightness": 110.0},
            "inference_latency_ms": 9400.0,
            "detections": [{"label": "collapsed debris", "confidence": 0.39, "bbox_xyxy": [5, 5, 100, 100]}],
        }
    )
    attach_spatial_metadata(db_file, ev_id, sector_id="SECTOR-NORTH")

    fc = build_geojson_feature_collection(db_file, sector_filter="SECTOR-NORTH")
    assert fc["type"] == "FeatureCollection"
    assert len(fc["features"]) == 1
    feat = fc["features"][0]
    assert feat["geometry"]["type"] == "Point"
    assert feat["properties"]["sector_id"] == "SECTOR-NORTH"
    assert feat["properties"]["severity"] == "CRITICAL"

def test_day14_tactical_map_assets_and_routes():
    from fastapi.testclient import TestClient
    import day14_tactical_map as day14

    assert Path("static/vendor/leaflet.js").exists()
    assert Path("static/vendor/leaflet.css").exists()

    client = TestClient(day14.app)
    res = client.get("/healthz")
    assert res.status_code == 200
    body = res.json()
    assert body["engine"] == "VajraTacticalMap-v7"
    assert body["offline_leaflet_bundled"] is True

def test_day15_node_ingest_bridge(tmp_path: Path, monkeypatch):
    import base64
    from fastapi.testclient import TestClient
    import day13_spatial_command as day13
    import day15_team_bridge as day15

    db_file = tmp_path / "team_bridge.db"
    store = VajraAlertStore(db_path=str(db_file))
    monkeypatch.setattr(day13, "DB_PATH", db_file)
    monkeypatch.setattr(day15, "DB_PATH", db_file)
    monkeypatch.setattr(day15, "UPLOAD_DIR", tmp_path)

    class StubRouter:
        def __init__(self):
            self.store = store
            self.fast_model_path = "yolo11n.pt"

        def route_and_analyze(self, image_path, prompts=None, route_mode="AUTO_HYBRID"):
            ev_id = self.store.log_event(
                {
                    "source_file": Path(image_path).name,
                    "status": "ANALYZED",
                    "quality_gate": {"sharpness_score": 850.0, "mean_brightness": 115.0},
                    "inference_latency_ms": 95.0,
                    "detections": [],
                }
            )
            return {"event_id": ev_id, "status": "ANALYZED", "max_severity": "CLEAR"}

    monkeypatch.setattr(day13, "router_engine", StubRouter())

    img = np.zeros((120, 160, 3), dtype=np.uint8)
    _, buf = cv2.imencode(".jpg", img)
    b64_str = base64.b64encode(buf.tobytes()).decode("ascii")

    client = TestClient(day15.app)
    res = client.post(
        "/api/ingest/node",
        json={
            "node_id": "INTERN1-DRONE-01",
            "filename": "north_pass.jpg",
            "image_base64": b64_str,
            "sector_id": "SECTOR-NORTH",
            "latitude": 13.1701,
            "longitude": 80.2590,
        },
    )
    assert res.status_code == 200
    body = res.json()
    assert body["node_id"] == "INTERN1-DRONE-01"
    assert body["sector_id"] == "SECTOR-NORTH"

    nodes_res = client.get("/api/nodes").json()
    assert len(nodes_res["nodes"]) == 1
    assert nodes_res["nodes"][0]["node_id"] == "INTERN1-DRONE-01"

def test_day16_fleet_heartbeat_and_sync_daemon(tmp_path: Path, monkeypatch):
    from fastapi.testclient import TestClient
    import day15_team_bridge as day15
    import day16_fleet_command as day16
    import day16_intern1_daemon as daemon

    day15.node_registry.clear()
    client = TestClient(day16.app)

    hb_res = client.post(
        "/api/nodes/heartbeat",
        json={"node_id": "INTERN1-CAM-SOUTH", "sector_id": "SECTOR-SOUTH", "source_type": "WEBCAM"},
    )
    assert hb_res.status_code == 200

    nodes = client.get("/api/nodes").json()["nodes"]
    assert len(nodes) == 1
    assert nodes[0]["node_id"] == "INTERN1-CAM-SOUTH"
    assert nodes[0]["online"] is True

    # Verify Intern 1 sync daemon moves pushed files to sent/
    outbox = tmp_path / "intern1_outbox"
    sent = tmp_path / "sent"
    outbox.mkdir()
    sample = outbox / "sector_south_01.jpg"
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    cv2.imwrite(str(sample), img)

    monkeypatch.setattr(
        daemon,
        "post_json",
        lambda url, payload, timeout=60: {"event_id": 99, "max_severity": "ADVISORY"},
    )
    count = daemon.sync_folder_once("http://127.0.0.1:8000", outbox, sent, "INTERN1-CAM-SOUTH", "SECTOR-SOUTH")
    assert count == 1
    assert not sample.exists()
    assert len(list(sent.glob("*sector_south_01.jpg"))) == 1

def test_day17_persistent_nodes_and_markdown_briefing(tmp_path: Path, monkeypatch):
    from fastapi.testclient import TestClient
    import day13_spatial_command as day13
    import day17_command_briefing as day17

    db_file = tmp_path / "briefing_test.db"
    store = VajraAlertStore(db_path=str(db_file))
    ev_id = store.log_event(
        {
            "source_file": "sector_west_fire.jpg",
            "status": "ANALYZED",
            "quality_gate": {"sharpness_score": 910.0, "mean_brightness": 105.0},
            "inference_latency_ms": 115.0,
            "detections": [{"label": "fire flames", "confidence": 0.62, "bbox_xyxy": [10, 10, 90, 90]}],
        }
    )
    day13.attach_spatial_metadata(db_file, ev_id, sector_id="SECTOR-WEST")

    monkeypatch.setattr(day13, "DB_PATH", db_file)
    monkeypatch.setattr(day17, "DB_PATH", db_file)

    client = TestClient(day17.app)
    hb = client.post(
        "/api/nodes/heartbeat",
        json={"node_id": "INTERN1-DRONE-WEST", "sector_id": "SECTOR-WEST", "source_type": "RTSP"},
    )
    assert hb.status_code == 200

    # Verify persisted SQLite node query
    nodes = day17.get_persisted_nodes(db_file)
    assert len(nodes) == 1
    assert nodes[0]["node_id"] == "INTERN1-DRONE-WEST"

    # Verify Markdown shift briefing generation
    brief_res = client.get("/api/report/briefing?sector=ALL")
    assert brief_res.status_code == 200
    md = brief_res.text
    assert "VAJRA Engine 2 — Offline Tactical Shift Briefing" in md
    assert "SECTOR-WEST" in md
    assert "INTERN1-DRONE-WEST" in md

def test_day18_lan_api_key_guard_and_audit_log(tmp_path: Path, monkeypatch):
    from fastapi.testclient import TestClient
    import day13_spatial_command as day13
    import day17_command_briefing as day17
    import day18_secure_command as day18

    db_file = tmp_path / "secure_test.db"
    VajraAlertStore(db_path=str(db_file))
    monkeypatch.setattr(day13, "DB_PATH", db_file)
    monkeypatch.setattr(day17, "DB_PATH", db_file)
    monkeypatch.setattr(day18, "DB_PATH", db_file)
    monkeypatch.setattr(day18, "ACTIVE_NODE_KEY", "vajra_test_secret_key")

    client = TestClient(day18.app)

    # Wrong key must be rejected with 401
    bad_res = client.post(
        "/api/nodes/heartbeat",
        headers={"X-VAJRA-Key": "wrong_key"},
        json={"node_id": "ROGUE-NODE", "sector_id": "SECTOR-NORTH"},
    )
    assert bad_res.status_code == 401

    # Valid key succeeds and records an entry in audit_log
    ok_res = client.post(
        "/api/nodes/heartbeat",
        headers={"X-VAJRA-Key": "vajra_test_secret_key"},
        json={"node_id": "INTERN1-SECURE-01", "sector_id": "SECTOR-NORTH"},
    )
    assert ok_res.status_code == 200

    audit_entries = client.get("/api/audit").json()["audit"]
    assert len(audit_entries) >= 1
    assert audit_entries[0]["actor"] == "INTERN1-SECURE-01"
    assert audit_entries[0]["action"] == "NODE_HEARTBEAT"

def test_day19_evidence_zip_and_resilient_outbox(tmp_path: Path, monkeypatch):
    import io
    import zipfile
    from fastapi.testclient import TestClient
    import day13_spatial_command as day13
    import day17_command_briefing as day17
    import day18_secure_command as day18
    import day19_resilient_bundle as day19
    import day19_intern1_daemon as rdaemon

    db_file = tmp_path / "bundle_test.db"
    out_dir = tmp_path / "outputs"
    out_dir.mkdir()

    store = VajraAlertStore(db_path=str(db_file))
    ev_id = store.log_event(
        {
            "source_file": "sector_east_flood.jpg",
            "status": "ANALYZED",
            "quality_gate": {"sharpness_score": 890.0, "mean_brightness": 112.0},
            "inference_latency_ms": 140.0,
            "detections": [{"label": "flood water", "confidence": 0.51, "bbox_xyxy": [12, 12, 88, 88]}],
        }
    )
    day13.attach_spatial_metadata(db_file, ev_id, sector_id="SECTOR-EAST")

    # Create matching annotated image
    ann_img = np.zeros((80, 80, 3), dtype=np.uint8)
    cv2.imwrite(str(out_dir / "day4_sector_east_flood_annotated.jpg"), ann_img)

    monkeypatch.setattr(day13, "DB_PATH", db_file)
    monkeypatch.setattr(day17, "DB_PATH", db_file)
    monkeypatch.setattr(day18, "DB_PATH", db_file)
    monkeypatch.setattr(day19, "DB_PATH", db_file)
    monkeypatch.setattr(day19, "OUTPUT_DIR", out_dir)

    client = TestClient(day19.app)
    zip_res = client.get("/api/export/bundle.zip?sector=ALL")
    assert zip_res.status_code == 200
    with zipfile.ZipFile(io.BytesIO(zip_res.content), "r") as zf:
        names = set(zf.namelist())
        assert "vajra_shift_briefing.md" in names
        assert "vajra_incidents.geojson" in names
        assert "vajra_shift_report.csv" in names
        assert "audit_trail.json" in names
        assert "annotated_frames/day4_sector_east_flood_annotated.jpg" in names

    # Verify resilient daemon retains buffered frames when network is down
    outbox = tmp_path / "outbox"
    sent = tmp_path / "sent"
    outbox.mkdir()
    buffered = outbox / "offline_frame.jpg"
    cv2.imwrite(str(buffered), ann_img)

    def fail_post(*args, **kwargs):
        raise ConnectionError("Simulated Wi-Fi drop")

    monkeypatch.setattr(rdaemon, "post_json", fail_post)
    pushed, healthy = rdaemon.sync_folder_resilient("http://127.0.0.1:8000", outbox, sent, "INTERN1-01", "SECTOR-EAST")
    assert pushed == 0
    assert healthy is False
    assert buffered.exists()

def test_day20_system_readiness_and_showcase_site(tmp_path: Path):
    from day20_system_readiness import run_readiness_audit

    assert Path("docs/index.html").exists()

    db_file = tmp_path / "readiness.db"
    out_dir = tmp_path / "outputs"
    report_file = out_dir / "vajra_readiness_report.json"

    report = run_readiness_audit(db_path=db_file, output_dir=out_dir, report_path=report_file)
    assert report["status"] == "PASS"
    assert report["checks"]["sqlite_wal_active"] is True
    assert report["checks"]["offline_leaflet_bundled"] is True
    assert report["checks"]["evidence_zip_bytes"] > 0
    assert report_file.exists()
