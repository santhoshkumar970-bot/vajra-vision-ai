import asyncio
import base64
import sqlite3
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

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

STATIC_DIR = Path("static")
node_registry: dict[str, dict] = {}


class NodeIngestPayload(BaseModel):
    node_id: str = Field(..., description="Upstream capture node ID (e.g., INTERN1-DRONE-01)")
    filename: str = Field(..., description="Frame filename (e.g., cam01_frame.jpg)")
    image_base64: str = Field(..., description="Base64-encoded JPEG/PNG image bytes")
    sector_id: str = Field(default="AUTO", description="Sector tag or AUTO to infer from filename")
    latitude: float | None = Field(default=None, description="Optional GPS latitude")
    longitude: float | None = Field(default=None, description="Optional GPS longitude")
    route_mode: str = Field(default="AUTO_HYBRID", description="AUTO_HYBRID | FAST_ONLY | DEEP_OWLV2")
    prompts: list[str] | None = Field(default=None, description="Optional custom hazard queries")


router_engine = VajraProductionRouterEngine(db_path=str(DB_PATH)) if __name__ == "__main__" else None
if router_engine is not None:
    day13.router_engine = router_engine
    day14.router_engine = router_engine
    day13.ensure_spatial_schema(DB_PATH)


@asynccontextmanager
async def lifespan(app: FastAPI):
    day13.ensure_spatial_schema(DB_PATH)
    purge_old_processed_files(PROCESSED_DIR, max_age_hours=24.0)
    task = asyncio.create_task(day13.folder_watcher_loop())
    yield
    task.cancel()


app = FastAPI(
    title="VAJRA Engine 2 — Multi-Node Team Bridge & Spatial Console v8",
    version="8.0.0",
    lifespan=lifespan,
)
app.mount("/outputs", StaticFiles(directory=str(OUTPUT_DIR)), name="outputs")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

# Reuse all Day 13 & Day 14 routes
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
    return {
        "status": "ok",
        "engine": "VajraTeamBridge-v8",
        "active_nodes": len(node_registry),
        "fast_model": router_engine.fast_model_path if router_engine else FALLBACK_YOLO_WEIGHTS,
        "watcher": day13.watcher_state,
    }


@app.get("/api/nodes")
def list_registered_nodes():
    return {"nodes": list(node_registry.values())}


@app.post("/api/ingest/node")
async def ingest_from_upstream_node(payload: NodeIngestPayload):
    """
    Cross-Engine JSON Webhook for Intern 1's capture/sensor node.
    Accepts base64 frames + GPS/sector metadata without requiring ML libraries on the sender.
    """
    if day13.router_engine is None:
        raise HTTPException(status_code=503, detail="Router engine not initialized")

    try:
        raw_bytes = base64.b64decode(payload.image_base64)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid base64 image payload: {exc}") from exc

    safe_name = f"{payload.node_id}_{Path(payload.filename).name}"
    dest_path = UPLOAD_DIR / safe_name
    dest_path.write_bytes(raw_bytes)

    chosen_sector = (
        day13.infer_sector_from_filename(payload.filename)
        if payload.sector_id.upper() == "AUTO"
        else payload.sector_id.upper()
    )
    active_prompts = payload.prompts or DEFAULT_HAZARD_PROMPTS

    result = await asyncio.to_thread(
        day13.router_engine.route_and_analyze,
        str(dest_path),
        active_prompts,
        payload.route_mode,
    )
    spatial = day13.attach_spatial_metadata(
        DB_PATH,
        result["event_id"],
        sector_id=chosen_sector,
        latitude=payload.latitude,
        longitude=payload.longitude,
    )
    result.update(spatial)
    result["node_id"] = payload.node_id
    result["annotated_url"] = f"/outputs/day4_{dest_path.stem}_annotated.jpg"

    prev_count = node_registry.get(payload.node_id, {}).get("frames_sent", 0)
    node_registry[payload.node_id] = {
        "node_id": payload.node_id,
        "sector_id": chosen_sector,
        "frames_sent": prev_count + 1,
        "last_seen_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "last_severity": result.get("max_severity", result.get("status")),
    }
    return result


@app.get("/", response_class=HTMLResponse)
def dashboard_ui():
    return day14.dashboard_ui().replace(
        "Offline Tactical Map & Spatial Console v7",
        "Multi-Node Team Bridge & Tactical Map Console v8",
    )


if __name__ == "__main__":
    import uvicorn
    # Bind to 0.0.0.0 so Intern 1's laptop on the same LAN/Wi-Fi can push frames directly
    uvicorn.run(app, host="0.0.0.0", port=8000)
