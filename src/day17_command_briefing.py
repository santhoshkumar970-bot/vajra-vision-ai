import asyncio
import json
import sqlite3
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles

sys.path.insert(0, str(Path(__file__).resolve().parent))
from day4_vajra_engine import DEFAULT_HAZARD_PROMPTS
from day6_stream_engine import DB_PATH, OUTPUT_DIR, UPLOAD_DIR
from day12_production_router import (
    FALLBACK_YOLO_WEIGHTS,
    PROCESSED_DIR,
    VajraProductionRouterEngine,
    purge_old_processed_files,
)
import day13_spatial_command as day13
import day14_tactical_map as day14
import day15_team_bridge as day15
import day16_fleet_command as day16

STATIC_DIR = Path("static")


def ensure_node_registry_table(db_path: Path) -> None:
    """Create persistent SQLite table for upstream edge nodes (Intern 1 fleet)."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS edge_nodes (
                node_id TEXT PRIMARY KEY,
                sector_id TEXT NOT NULL DEFAULT 'UNASSIGNED',
                source_type TEXT NOT NULL DEFAULT 'FOLDER_WATCH',
                frames_sent INTEGER NOT NULL DEFAULT 0,
                last_seen_utc TEXT NOT NULL,
                last_seen_epoch REAL NOT NULL,
                last_severity TEXT NOT NULL DEFAULT 'READY'
            )
            """
        )
        conn.commit()


def upsert_edge_node(
    db_path: Path,
    node_id: str,
    sector_id: str,
    source_type: str = "FOLDER_WATCH",
    increment_frames: int = 0,
    last_severity: str | None = None,
) -> dict:
    ensure_node_registry_table(db_path)
    now_epoch = time.time()
    now_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now_epoch))
    clean_sector = (sector_id or "UNASSIGNED").strip().upper()

    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        existing = conn.execute("SELECT * FROM edge_nodes WHERE node_id = ?", (node_id,)).fetchone()
        if existing:
            new_frames = int(existing["frames_sent"]) + increment_frames
            sev = last_severity if last_severity is not None else existing["last_severity"]
            stype = source_type if source_type else existing["source_type"]
            conn.execute(
                """
                UPDATE edge_nodes
                SET sector_id = ?, source_type = ?, frames_sent = ?,
                    last_seen_utc = ?, last_seen_epoch = ?, last_severity = ?
                WHERE node_id = ?
                """,
                (clean_sector, stype, new_frames, now_utc, now_epoch, sev, node_id),
            )
        else:
            new_frames = increment_frames
            sev = last_severity or "READY"
            conn.execute(
                """
                INSERT INTO edge_nodes (
                    node_id, sector_id, source_type, frames_sent,
                    last_seen_utc, last_seen_epoch, last_severity
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (node_id, clean_sector, source_type, new_frames, now_utc, now_epoch, sev),
            )
        conn.commit()

    record = {
        "node_id": node_id,
        "sector_id": clean_sector,
        "source_type": source_type,
        "frames_sent": new_frames,
        "last_seen_utc": now_utc,
        "last_seen_epoch": now_epoch,
        "last_severity": sev,
    }
    day15.node_registry[node_id] = record
    return record


def get_persisted_nodes(db_path: Path) -> list[dict]:
    ensure_node_registry_table(db_path)
    now_epoch = time.time()
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute("SELECT * FROM edge_nodes ORDER BY last_seen_epoch DESC").fetchall()

    nodes = []
    for r in rows:
        entry = dict(r)
        age_sec = round(max(0.0, now_epoch - float(entry["last_seen_epoch"])), 1)
        entry["seconds_ago"] = age_sec
        entry["online"] = age_sec <= 60.0
        nodes.append(entry)
    return nodes


def generate_markdown_briefing(db_path: Path, sector_filter: str = "ALL") -> str:
    """Synthesize an offline command shift briefing in Markdown from SQLite."""
    day13.ensure_spatial_schema(db_path)
    ensure_node_registry_table(db_path)

    where_clause = ""
    params: tuple = ()
    if sector_filter.upper() != "ALL":
        where_clause = "WHERE UPPER(COALESCE(sector_id, 'UNASSIGNED')) = ?"
        params = (sector_filter.upper(),)

    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        summary = conn.execute(
            f"""
            SELECT
                COUNT(*) AS total_frames,
                SUM(CASE WHEN max_severity = 'CRITICAL' THEN 1 ELSE 0 END) AS critical_total,
                SUM(CASE WHEN max_severity = 'CRITICAL' AND COALESCE(acknowledged, 0) = 0 THEN 1 ELSE 0 END) AS critical_unacked,
                SUM(CASE WHEN max_severity = 'ADVISORY' THEN 1 ELSE 0 END) AS advisory_total,
                ROUND(AVG(CASE WHEN inference_ms > 0 THEN inference_ms END), 1) AS avg_ms
            FROM frame_events
            {where_clause}
            """,
            params,
        ).fetchone()

        sector_rows = conn.execute(
            """
            SELECT
                COALESCE(sector_id, 'UNASSIGNED') AS sector,
                COUNT(*) AS count,
                SUM(CASE WHEN max_severity = 'CRITICAL' THEN 1 ELSE 0 END) AS criticals
            FROM frame_events
            GROUP BY COALESCE(sector_id, 'UNASSIGNED')
            ORDER BY criticals DESC, count DESC
            """
        ).fetchall()

        unacked_rows = conn.execute(
            f"""
            SELECT id, timestamp_utc, source_file, COALESCE(sector_id, 'UNASSIGNED') AS sector,
                   detections_json, inference_ms
            FROM frame_events
            {where_clause + (' AND' if where_clause else 'WHERE')} max_severity = 'CRITICAL' AND COALESCE(acknowledged, 0) = 0
            ORDER BY id DESC
            LIMIT 10
            """,
            params,
        ).fetchall()

    nodes = get_persisted_nodes(db_path)
    ts_now = time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())

    lines = [
        "# VAJRA Engine 2 — Offline Tactical Shift Briefing",
        f"- **Generated:** {ts_now}",
        f"- **Scope:** {sector_filter.upper()}",
        f"- **Total Frames Analyzed:** {summary['total_frames'] or 0}",
        f"- **Critical Alerts (Unacknowledged / Total):** {summary['critical_unacked'] or 0} / {summary['critical_total'] or 0}",
        f"- **Advisory Alerts:** {summary['advisory_total'] or 0}",
        f"- **Mean CPU Inference Latency:** {summary['avg_ms'] or 0.0} ms",
        "",
        "## Sector Breakdown",
    ]
    if sector_rows:
        for sr in sector_rows:
            lines.append(f"- **{sr['sector']}:** {sr['count']} frame(s) ({sr['criticals'] or 0} CRITICAL)")
    else:
        lines.append("- No sector telemetry recorded yet.")

    lines.append("")
    lines.append("## Unacknowledged Critical Incidents")
    if unacked_rows:
        for ur in unacked_rows:
            dets = json.loads(ur["detections_json"])
            hazards = ", ".join(f"{d['label']} ({d['confidence']:.2f})" for d in dets) or "unspecified"
            lines.append(
                f"- **Event #{ur['id']} [{ur['sector']}]** (`{ur['source_file']}`, {ur['timestamp_utc']}): "
                f"{hazards} — *{ur['inference_ms']} ms*"
            )
    else:
        lines.append("- All critical incidents acknowledged or none active.")

    lines.append("")
    lines.append("## Connected Upstream Edge Nodes (Intern 1 Fleet)")
    if nodes:
        for n in nodes:
            state = "ONLINE" if n["online"] else f"STALE ({int(n['seconds_ago'])}s ago)"
            lines.append(
                f"- **{n['node_id']}** [{n['sector_id']}] — {state} | Frames: {n['frames_sent']} | Last: {n['last_severity']}"
            )
    else:
        lines.append("- No external capture nodes registered.")

    return "\n".join(lines) + "\n"


router_engine = VajraProductionRouterEngine(db_path=str(DB_PATH)) if __name__ == "__main__" else None
if router_engine is not None:
    day13.router_engine = router_engine
    day14.router_engine = router_engine
    day15.router_engine = router_engine
    day13.ensure_spatial_schema(DB_PATH)
    ensure_node_registry_table(DB_PATH)


@asynccontextmanager
async def lifespan(app: FastAPI):
    day13.ensure_spatial_schema(DB_PATH)
    ensure_node_registry_table(DB_PATH)
    purge_old_processed_files(PROCESSED_DIR, max_age_hours=24.0)
    task = asyncio.create_task(day13.folder_watcher_loop())
    yield
    task.cancel()


app = FastAPI(
    title="VAJRA Engine 2 — Persistent Fleet & Command Briefing Console v10",
    version="10.0.0",
    lifespan=lifespan,
)
app.mount("/outputs", StaticFiles(directory=str(OUTPUT_DIR)), name="outputs")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

# Reuse Day 13 & Day 14 routes
app.add_api_route("/api/metrics", day13.get_metrics, methods=["GET"])
app.add_api_route("/api/events", day13.get_events, methods=["GET"])
app.add_api_route("/api/events/{event_id}/ack", day13.acknowledge_event, methods=["POST"])
app.add_api_route("/api/watch/toggle", day13.toggle_watcher, methods=["POST"])
app.add_api_route("/api/watch/scan-now", day13.trigger_watch_scan, methods=["POST"])
app.add_api_route("/api/maintenance/cleanup", day13.run_storage_cleanup, methods=["POST"])
app.add_api_route("/api/export/csv", day13.download_shift_csv, methods=["GET"])
app.add_api_route("/api/export/geojson", day13.download_geojson, methods=["GET"])
app.add_api_route("/api/analyze", day13.analyze_media, methods=["POST"])


@app.get("/healthz")
def healthz():
    nodes = get_persisted_nodes(DB_PATH)
    return {
        "status": "ok",
        "engine": "VajraCommandBriefing-v10",
        "persisted_nodes": len(nodes),
        "fast_model": router_engine.fast_model_path if router_engine else FALLBACK_YOLO_WEIGHTS,
        "watcher": day13.watcher_state,
    }


@app.post("/api/nodes/heartbeat")
def register_persistent_heartbeat(hb: day16.NodeHeartbeatPayload):
    record = upsert_edge_node(
        DB_PATH,
        node_id=hb.node_id,
        sector_id=hb.sector_id,
        source_type=hb.source_type,
        increment_frames=0,
    )
    return {"status": "registered", "node": record}


@app.get("/api/nodes")
def list_persistent_fleet_nodes():
    return {"nodes": get_persisted_nodes(DB_PATH)}


@app.post("/api/ingest/node")
async def ingest_persistent_node(payload: day15.NodeIngestPayload):
    result = await day15.ingest_from_upstream_node(payload)
    upsert_edge_node(
        DB_PATH,
        node_id=payload.node_id,
        sector_id=result.get("sector_id", payload.sector_id),
        source_type="API_INGEST",
        increment_frames=1,
        last_severity=result.get("max_severity", result.get("status", "ANALYZED")),
    )
    return result


@app.get("/api/report/briefing", response_class=PlainTextResponse)
def download_command_briefing(sector: str = Query("ALL")):
    md_text = generate_markdown_briefing(DB_PATH, sector_filter=sector)
    return PlainTextResponse(
        content=md_text,
        headers={"Content-Disposition": 'attachment; filename="vajra_shift_briefing.md"'},
    )


@app.get("/", response_class=HTMLResponse)
def dashboard_ui():
    base = day16.dashboard_ui().replace(
        "Multi-Node Fleet Command Console v9 (Intern 1 + Intern 2)",
        "Persistent Fleet & Command Briefing Console v10",
    )
    return base.replace(
        '<a class="export-link" id="geojsonLink" href="/api/export/geojson">↓ GeoJSON</a>',
        '<a class="export-link" id="geojsonLink" href="/api/export/geojson">↓ GeoJSON</a>'
        '<a class="export-link" id="briefingLink" href="/api/report/briefing">↓ Briefing (.md)</a>',
    ).replace(
        "document.getElementById('geojsonLink').href = `/api/export/geojson?sector=${sec}`;",
        "document.getElementById('geojsonLink').href = `/api/export/geojson?sector=${sec}`;\n"
        "      document.getElementById('briefingLink').href = `/api/report/briefing?sector=${sec}`;",
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
