import asyncio
import io
import json
import sqlite3
import sys
import time
import zipfile
from contextlib import asynccontextmanager
from pathlib import Path
from fastapi import FastAPI, Query
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

sys.path.insert(0, str(Path(__file__).resolve().parent))
from day6_stream_engine import DB_PATH, OUTPUT_DIR
from day7_shift_export import CSV_OUT, export_shift_csv
from day12_production_router import (
    FALLBACK_YOLO_WEIGHTS,
    PROCESSED_DIR,
    VajraProductionRouterEngine,
    purge_old_processed_files,
)
import day13_spatial_command as day13
import day14_tactical_map as day14
import day15_team_bridge as day15
import day17_command_briefing as day17
import day18_secure_command as day18

STATIC_DIR = Path("static")


def build_offline_evidence_zip(
    db_path: Path,
    output_dir: Path,
    sector_filter: str = "ALL",
) -> bytes:
    """
    Build a self-contained in-memory ZIP archive containing:
      - vajra_shift_report.csv
      - vajra_incidents.geojson
      - vajra_shift_briefing.md
      - audit_trail.json
      - annotated_frames/*.jpg (all matching annotated evidence images)
    """
    day13.ensure_spatial_schema(db_path)
    day17.ensure_node_registry_table(db_path)
    day18.ensure_audit_table(db_path)

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        # 1. Markdown Shift Briefing
        briefing_md = day17.generate_markdown_briefing(db_path, sector_filter=sector_filter)
        zf.writestr("vajra_shift_briefing.md", briefing_md)

        # 2. RFC 7946 GeoJSON FeatureCollection
        geojson_fc = day13.build_geojson_feature_collection(db_path, sector_filter=sector_filter)
        zf.writestr("vajra_incidents.geojson", json.dumps(geojson_fc, indent=2))

        # 3. CSV Shift Export (if DB has rows)
        if db_path.exists():
            temp_csv = output_dir / "_tmp_bundle_export.csv"
            temp_csv.parent.mkdir(parents=True, exist_ok=True)
            export_shift_csv(db_path, temp_csv)
            if temp_csv.exists():
                zf.writestr("vajra_shift_report.csv", temp_csv.read_text(encoding="utf-8"))
                temp_csv.unlink(missing_ok=True)

        # 4. Operational Audit Trail JSON
        with sqlite3.connect(db_path) as conn:
            conn.row_factory = sqlite3.Row
            audit_rows = conn.execute(
                "SELECT id, timestamp_utc, actor, client_ip, action, detail FROM audit_log ORDER BY id DESC LIMIT 200"
            ).fetchall()
        zf.writestr("audit_trail.json", json.dumps([dict(r) for r in audit_rows], indent=2))

        # 5. Referenced Annotated Evidence Images
        seen_files: set[str] = set()
        for feat in geojson_fc.get("features", []):
            src_name = feat.get("properties", {}).get("source_file", "")
            if not src_name:
                continue
            ann_name = f"day4_{Path(src_name).stem}_annotated.jpg"
            ann_path = output_dir / ann_name
            if ann_path.exists() and ann_name not in seen_files:
                zf.write(ann_path, arcname=f"annotated_frames/{ann_name}")
                seen_files.add(ann_name)

    buf.seek(0)
    return buf.getvalue()


router_engine = VajraProductionRouterEngine(db_path=str(DB_PATH)) if __name__ == "__main__" else None
if router_engine is not None:
    day13.router_engine = router_engine
    day14.router_engine = router_engine
    day15.router_engine = router_engine
    day13.ensure_spatial_schema(DB_PATH)
    day17.ensure_node_registry_table(DB_PATH)
    day18.ensure_audit_table(DB_PATH)


@asynccontextmanager
async def lifespan(app: FastAPI):
    day13.ensure_spatial_schema(DB_PATH)
    day17.ensure_node_registry_table(DB_PATH)
    day18.ensure_audit_table(DB_PATH)
    purge_old_processed_files(PROCESSED_DIR, max_age_hours=24.0)
    print(f"[VAJRA Security] Active LAN Pre-Shared Key (X-VAJRA-Key): {day18.ACTIVE_NODE_KEY}")
    task = asyncio.create_task(day13.folder_watcher_loop())
    yield
    task.cancel()


app = FastAPI(
    title="VAJRA Engine 2 — Resilient Multi-Node & Offline Evidence Console v12",
    version="12.0.0",
    lifespan=lifespan,
)
app.mount("/outputs", StaticFiles(directory=str(OUTPUT_DIR)), name="outputs")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

# Reuse Day 13, 17 & 18 endpoints
app.add_api_route("/api/metrics", day13.get_metrics, methods=["GET"])
app.add_api_route("/api/events", day13.get_events, methods=["GET"])
app.add_api_route("/api/nodes", day17.list_persistent_fleet_nodes, methods=["GET"])
app.add_api_route("/api/audit", day18.get_audit_trail, methods=["GET"])
app.add_api_route("/api/export/csv", day13.download_shift_csv, methods=["GET"])
app.add_api_route("/api/export/geojson", day13.download_geojson, methods=["GET"])
app.add_api_route("/api/report/briefing", day17.download_command_briefing, methods=["GET"])
app.add_api_route("/api/analyze", day13.analyze_media, methods=["POST"])
app.add_api_route("/api/events/{event_id}/ack", day18.ack_with_audit, methods=["POST"])
app.add_api_route("/api/watch/toggle", day18.toggle_watcher_with_audit, methods=["POST"])
app.add_api_route("/api/watch/scan-now", day18.scan_now_with_audit, methods=["POST"])
app.add_api_route("/api/maintenance/cleanup", day18.cleanup_with_audit, methods=["POST"])
app.add_api_route("/api/nodes/heartbeat", day18.authenticated_heartbeat, methods=["POST"])
app.add_api_route("/api/ingest/node", day18.authenticated_node_ingest, methods=["POST"])


@app.get("/healthz")
def healthz():
    nodes = day17.get_persisted_nodes(DB_PATH)
    return {
        "status": "ok",
        "engine": "VajraResilientBundle-v12",
        "lan_auth_required": True,
        "persisted_nodes": len(nodes),
        "fast_model": router_engine.fast_model_path if router_engine else FALLBACK_YOLO_WEIGHTS,
        "watcher": day13.watcher_state,
    }


@app.get("/api/export/bundle.zip")
def download_evidence_bundle(sector: str = Query("ALL")):
    zip_bytes = build_offline_evidence_zip(DB_PATH, OUTPUT_DIR, sector_filter=sector)
    stamp = time.strftime("%Y%m%d_%H%M%S", time.gmtime())
    filename = f"vajra_evidence_{sector.lower()}_{stamp}.zip"
    return StreamingResponse(
        io.BytesIO(zip_bytes),
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@app.get("/", response_class=HTMLResponse)
def dashboard_ui():
    base = (
        day18.dashboard_ui()
        .replace(
            "Authenticated Fleet & Audit Command Console v11",
            "Resilient Multi-Node & Evidence Bundle Console v12",
        )
        .replace(
            "Tier-1 Fast Model: yolo11n.pt (Standard COCO YOLOv11n)",
            "Primary Vision Model: google/owlv2-base-patch16 (Engine 2 Zero-Shot)",
        )
        .replace("yolo11n.pt", "google/owlv2-base-patch16")
        .replace("YOLOv11n", "OWLv2")
        .replace("https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png", "")
    )
    return base.replace(
        '<a class="export-link" id="briefingLink" href="/api/report/briefing">↓ Briefing (.md)</a>',
        '<a class="export-link" id="briefingLink" href="/api/report/briefing">↓ Briefing (.md)</a>'
        '<a class="export-link" id="bundleLink" href="/api/export/bundle.zip" style="background:#0f766e;border-color:#14b8a6;">↓ Evidence Pack (.zip)</a>',
    ).replace(
        "document.getElementById('briefingLink').href = `/api/report/briefing?sector=${sec}`;",
        "document.getElementById('briefingLink').href = `/api/report/briefing?sector=${sec}`;\n"
        "      document.getElementById('bundleLink').href = `/api/export/bundle.zip?sector=${sec}`;",
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

