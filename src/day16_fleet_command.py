import asyncio
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).resolve().parent))
from day6_stream_engine import DB_PATH, OUTPUT_DIR
from day12_production_router import (
    FALLBACK_YOLO_WEIGHTS,
    PROCESSED_DIR,
    VajraProductionRouterEngine,
    purge_old_processed_files,
)
import day13_spatial_command as day13
import day14_tactical_map as day14
import day15_team_bridge as day15

STATIC_DIR = Path("static")


class NodeHeartbeatPayload(BaseModel):
    node_id: str = Field(..., description="Upstream node ID (e.g., INTERN1-DRONE-01)")
    sector_id: str = Field(default="SECTOR-NORTH", description="Assigned sector")
    source_type: str = Field(default="FOLDER_WATCH", description="FOLDER_WATCH | WEBCAM | RTSP")


router_engine = VajraProductionRouterEngine(db_path=str(DB_PATH)) if __name__ == "__main__" else None
if router_engine is not None:
    day13.router_engine = router_engine
    day14.router_engine = router_engine
    day15.router_engine = router_engine
    day13.ensure_spatial_schema(DB_PATH)


@asynccontextmanager
async def lifespan(app: FastAPI):
    day13.ensure_spatial_schema(DB_PATH)
    purge_old_processed_files(PROCESSED_DIR, max_age_hours=24.0)
    task = asyncio.create_task(day13.folder_watcher_loop())
    yield
    task.cancel()


app = FastAPI(
    title="VAJRA Engine 2 — Multi-Node Fleet Command Console v9",
    version="9.0.0",
    lifespan=lifespan,
)
app.mount("/outputs", StaticFiles(directory=str(OUTPUT_DIR)), name="outputs")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

# Reuse all Day 13, Day 14 & Day 15 REST endpoints
app.add_api_route("/api/metrics", day13.get_metrics, methods=["GET"])
app.add_api_route("/api/events", day13.get_events, methods=["GET"])
app.add_api_route("/api/events/{event_id}/ack", day13.acknowledge_event, methods=["POST"])
app.add_api_route("/api/watch/toggle", day13.toggle_watcher, methods=["POST"])
app.add_api_route("/api/watch/scan-now", day13.trigger_watch_scan, methods=["POST"])
app.add_api_route("/api/maintenance/cleanup", day13.run_storage_cleanup, methods=["POST"])
app.add_api_route("/api/export/csv", day13.download_shift_csv, methods=["GET"])
app.add_api_route("/api/export/geojson", day13.download_geojson, methods=["GET"])
app.add_api_route("/api/analyze", day13.analyze_media, methods=["POST"])
app.add_api_route("/api/ingest/node", day15.ingest_from_upstream_node, methods=["POST"])


@app.get("/healthz")
def healthz():
    return {
        "status": "ok",
        "engine": "VajraFleetCommand-v9",
        "active_nodes": len(day15.node_registry),
        "fast_model": router_engine.fast_model_path if router_engine else FALLBACK_YOLO_WEIGHTS,
        "watcher": day13.watcher_state,
    }


@app.post("/api/nodes/heartbeat")
def register_node_heartbeat(hb: NodeHeartbeatPayload):
    existing = day15.node_registry.get(hb.node_id, {})
    now_epoch = time.time()
    day15.node_registry[hb.node_id] = {
        "node_id": hb.node_id,
        "sector_id": hb.sector_id.upper(),
        "source_type": hb.source_type,
        "frames_sent": existing.get("frames_sent", 0),
        "last_seen_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now_epoch)),
        "last_seen_epoch": now_epoch,
        "last_severity": existing.get("last_severity", "READY"),
    }
    return {"status": "registered", "node": day15.node_registry[hb.node_id]}


@app.get("/api/nodes")
def list_fleet_nodes():
    now_epoch = time.time()
    nodes = []
    for item in day15.node_registry.values():
        entry = dict(item)
        last_ep = entry.get("last_seen_epoch")
        if last_ep is not None:
            age_sec = round(now_epoch - last_ep, 1)
            entry["seconds_ago"] = age_sec
            entry["online"] = age_sec <= 60.0
        else:
            entry["seconds_ago"] = 0.0
            entry["online"] = True
        nodes.append(entry)
    return {"nodes": nodes}


@app.get("/", response_class=HTMLResponse)
def dashboard_ui():
    base_html = day14.dashboard_ui().replace(
        "Offline Tactical Map & Spatial Console v7",
        "Multi-Node Fleet Command Console v9 (Intern 1 + Intern 2)",
    )
    fleet_strip_html = """
    <div id="fleetPanel" style="background:#1e293b;border:1px solid #334155;border-radius:10px;padding:12px 16px;margin-bottom:20px;">
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">
        <span style="font-size:0.8rem;color:#94a3b8;text-transform:uppercase;letter-spacing:0.04em;font-weight:700;">Connected Edge Nodes (Intern 1 Upstream Fleet)</span>
        <span id="fleetCount" style="font-size:0.8rem;color:#cbd5e1;">0 nodes registered</span>
      </div>
      <div id="fleetChips" style="display:flex;gap:10px;flex-wrap:wrap;">
        <span style="font-size:0.82rem;color:#64748b;">Waiting for Intern 1 node check-in (POST /api/nodes/heartbeat or /api/ingest/node)...</span>
      </div>
    </div>
    <div id="mapWrap">"""

    fleet_script = """
    async function loadFleetNodes() {
      const res = await fetch('/api/nodes');
      const data = await res.json();
      const wrap = document.getElementById('fleetChips');
      document.getElementById('fleetCount').textContent = `${data.nodes.length} node(s)`;
      if (!data.nodes.length) {
        wrap.innerHTML = '<span style="font-size:0.82rem;color:#64748b;">No upstream nodes checked in yet. Share src/day16_intern1_daemon.py with Intern 1.</span>';
        return;
      }
      wrap.innerHTML = data.nodes.map(n => {
        const dotColor = n.online ? '#22c55e' : '#f59e0b';
        const stateTxt = n.online ? 'ONLINE' : `STALE (${Math.round(n.seconds_ago)}s ago)`;
        return `
          <div style="background:#0f172a;border:1px solid #475569;border-radius:8px;padding:8px 12px;font-size:0.82rem;">
            <span style="color:${dotColor};font-weight:700;">● ${stateTxt}</span>
            <strong style="margin-left:6px;color:#f8fafc;">${n.node_id}</strong>
            <span class="sector-pill">${n.sector_id}</span>
            <span style="color:#94a3b8;margin-left:8px;">Frames: ${n.frames_sent} | Last: ${n.last_severity}</span>
          </div>
        `;
      }).join('');
    }

    async function refreshAll() {"""

    return base_html.replace('<div id="mapWrap">', fleet_strip_html).replace(
        "async function refreshAll() {",
        fleet_script,
    ).replace(
        "await Promise.all([loadMetrics(), loadEvents(), loadMapMarkers()]);",
        "await Promise.all([loadMetrics(), loadEvents(), loadMapMarkers(), loadFleetNodes()]);",
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
