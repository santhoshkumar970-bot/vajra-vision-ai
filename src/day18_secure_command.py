import asyncio
import hmac
import os
import secrets
import sqlite3
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path
from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles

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
import day16_fleet_command as day16
import day17_command_briefing as day17

STATIC_DIR = Path("static")
KEY_FILE = Path(".vajra_node_key")
LOCALHOST_IPS = {"127.0.0.1", "::1", "testclient"}


def load_or_create_node_key(key_path: Path = KEY_FILE) -> str:
    env_key = os.getenv("VAJRA_API_KEY", "").strip()
    if env_key:
        return env_key
    if key_path.exists():
        stored = key_path.read_text(encoding="utf-8").strip()
        if stored:
            return stored
    generated = f"vajra_{secrets.token_urlsafe(20)}"
    key_path.write_text(generated, encoding="utf-8")
    return generated


ACTIVE_NODE_KEY = load_or_create_node_key()


def ensure_audit_table(db_path: Path) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS audit_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp_utc TEXT NOT NULL,
                actor TEXT NOT NULL,
                client_ip TEXT NOT NULL,
                action TEXT NOT NULL,
                detail TEXT NOT NULL
            )
            """
        )
        conn.commit()


def record_audit_event(db_path: Path, actor: str, client_ip: str, action: str, detail: str) -> None:
    ensure_audit_table(db_path)
    ts_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "INSERT INTO audit_log (timestamp_utc, actor, client_ip, action, detail) VALUES (?, ?, ?, ?, ?)",
            (ts_utc, actor, client_ip, action, detail),
        )
        conn.commit()


def verify_node_or_local_auth(
    request: Request,
    x_vajra_key: str | None = Header(default=None, alias="X-VAJRA-Key"),
) -> str:
    """
    Allow same-host browser console actions (127.0.0.1 / ::1) or authenticated LAN nodes
    presenting a valid X-VAJRA-Key header.
    """
    client_ip = request.client.host if request.client else "unknown"
    if x_vajra_key and hmac.compare_digest(x_vajra_key.strip(), ACTIVE_NODE_KEY):
        return f"authenticated-node@{client_ip}"
    if client_ip in LOCALHOST_IPS and x_vajra_key is None:
        return f"local-console@{client_ip}"
    raise HTTPException(
        status_code=401,
        detail="Unauthorized: provide valid X-VAJRA-Key header for remote LAN ingestion/control.",
    )


router_engine = VajraProductionRouterEngine(db_path=str(DB_PATH)) if __name__ == "__main__" else None
if router_engine is not None:
    day13.router_engine = router_engine
    day14.router_engine = router_engine
    day15.router_engine = router_engine
    day13.ensure_spatial_schema(DB_PATH)
    day17.ensure_node_registry_table(DB_PATH)
    ensure_audit_table(DB_PATH)


@asynccontextmanager
async def lifespan(app: FastAPI):
    day13.ensure_spatial_schema(DB_PATH)
    day17.ensure_node_registry_table(DB_PATH)
    ensure_audit_table(DB_PATH)
    purge_old_processed_files(PROCESSED_DIR, max_age_hours=24.0)
    print(f"[VAJRA Security] Active LAN Pre-Shared Key (X-VAJRA-Key): {ACTIVE_NODE_KEY}")
    task = asyncio.create_task(day13.folder_watcher_loop())
    yield
    task.cancel()


app = FastAPI(
    title="VAJRA Engine 2 — Authenticated Fleet & Audit Command Console v11",
    version="11.0.0",
    lifespan=lifespan,
)
app.mount("/outputs", StaticFiles(directory=str(OUTPUT_DIR)), name="outputs")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

# Read & local-console routes
app.add_api_route("/api/metrics", day13.get_metrics, methods=["GET"])
app.add_api_route("/api/events", day13.get_events, methods=["GET"])
app.add_api_route("/api/nodes", day17.list_persistent_fleet_nodes, methods=["GET"])
app.add_api_route("/api/export/csv", day13.download_shift_csv, methods=["GET"])
app.add_api_route("/api/export/geojson", day13.download_geojson, methods=["GET"])
app.add_api_route("/api/report/briefing", day17.download_command_briefing, methods=["GET"])
app.add_api_route("/api/analyze", day13.analyze_media, methods=["POST"])


@app.get("/healthz")
def healthz():
    nodes = day17.get_persisted_nodes(DB_PATH)
    return {
        "status": "ok",
        "engine": "VajraSecureCommand-v11",
        "lan_auth_required": True,
        "persisted_nodes": len(nodes),
        "fast_model": router_engine.fast_model_path if router_engine else FALLBACK_YOLO_WEIGHTS,
        "watcher": day13.watcher_state,
    }


@app.get("/api/audit")
def get_audit_trail(limit: int = Query(25, ge=1, le=200)):
    ensure_audit_table(DB_PATH)
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT id, timestamp_utc, actor, client_ip, action, detail FROM audit_log ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return {"audit": [dict(r) for r in rows]}


@app.post("/api/events/{event_id}/ack")
def ack_with_audit(event_id: int, request: Request, actor: str = Depends(verify_node_or_local_auth)):
    res = day13.acknowledge_event(event_id)
    client_ip = request.client.host if request.client else "unknown"
    record_audit_event(DB_PATH, actor, client_ip, "ACK_ALERT", f"event_id={event_id}")
    return res


@app.post("/api/watch/toggle")
def toggle_watcher_with_audit(request: Request, actor: str = Depends(verify_node_or_local_auth)):
    res = day13.toggle_watcher()
    client_ip = request.client.host if request.client else "unknown"
    record_audit_event(DB_PATH, actor, client_ip, "TOGGLE_WATCHER", f"enabled={res['enabled']}")
    return res


@app.post("/api/watch/scan-now")
async def scan_now_with_audit(request: Request, actor: str = Depends(verify_node_or_local_auth)):
    res = await day13.trigger_watch_scan()
    client_ip = request.client.host if request.client else "unknown"
    record_audit_event(DB_PATH, actor, client_ip, "MANUAL_FEED_FLUSH", f"processed={res['processed_now']}")
    return res


@app.post("/api/maintenance/cleanup")
def cleanup_with_audit(
    request: Request,
    max_age_hours: float = 24.0,
    actor: str = Depends(verify_node_or_local_auth),
):
    res = day13.run_storage_cleanup(max_age_hours=max_age_hours)
    client_ip = request.client.host if request.client else "unknown"
    record_audit_event(DB_PATH, actor, client_ip, "STORAGE_CLEANUP", f"removed={res['removed_files']}")
    return res


@app.post("/api/nodes/heartbeat")
def authenticated_heartbeat(
    hb: day16.NodeHeartbeatPayload,
    request: Request,
    actor: str = Depends(verify_node_or_local_auth),
):
    record = day17.upsert_edge_node(
        DB_PATH,
        node_id=hb.node_id,
        sector_id=hb.sector_id,
        source_type=hb.source_type,
        increment_frames=0,
    )
    client_ip = request.client.host if request.client else "unknown"
    record_audit_event(DB_PATH, hb.node_id, client_ip, "NODE_HEARTBEAT", f"sector={hb.sector_id}")
    return {"status": "registered", "actor": actor, "node": record}


@app.post("/api/ingest/node")
async def authenticated_node_ingest(
    payload: day15.NodeIngestPayload,
    request: Request,
    actor: str = Depends(verify_node_or_local_auth),
):
    result = await day15.ingest_from_upstream_node(payload)
    day17.upsert_edge_node(
        DB_PATH,
        node_id=payload.node_id,
        sector_id=result.get("sector_id", payload.sector_id),
        source_type="API_INGEST",
        increment_frames=1,
        last_severity=result.get("max_severity", result.get("status", "ANALYZED")),
    )
    client_ip = request.client.host if request.client else "unknown"
    record_audit_event(
        DB_PATH,
        payload.node_id,
        client_ip,
        "NODE_INGEST",
        f"event_id={result.get('event_id')} sector={result.get('sector_id')}",
    )
    return result


@app.get("/", response_class=HTMLResponse)
def dashboard_ui():
    base = day17.dashboard_ui().replace(
        "Persistent Fleet & Command Briefing Console v10",
        "Authenticated Fleet & Audit Command Console v11",
    )
    audit_section = """
    <div id="auditPanel" style="background:#1e293b;border:1px solid #334155;border-radius:10px;padding:14px 16px;margin-top:24px;">
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">
        <span style="font-size:0.8rem;color:#94a3b8;text-transform:uppercase;letter-spacing:0.04em;font-weight:700;">Operational Audit Log (LAN Auth + Responder Actions)</span>
        <span style="font-size:0.78rem;color:#34d399;">X-VAJRA-Key LAN Guard Active</span>
      </div>
      <div id="auditRows" style="font-family:ui-monospace,Consolas,monospace;font-size:0.78rem;color:#cbd5e1;max-height:150px;overflow-y:auto;">
        Loading audit trail...
      </div>
    </div>
  </div>"""

    audit_js = """
    async function loadAuditTrail() {
      const res = await fetch('/api/audit?limit=12');
      const data = await res.json();
      const box = document.getElementById('auditRows');
      if (!data.audit.length) {
        box.textContent = 'No audit events recorded yet.';
        return;
      }
      box.innerHTML = data.audit.map(a =>
        `<div style="padding:3px 0;border-bottom:1px solid #0f172a;">[${a.timestamp_utc}] <strong>${a.action}</strong> by ${a.actor} (${a.client_ip}) — ${a.detail}</div>`
      ).join('');
    }

    async function refreshAll() {"""

    return base.replace("    <div id=\"eventsGrid\" class=\"grid\"></div>\n  </div>", f"    <div id=\"eventsGrid\" class=\"grid\"></div>\n{audit_section}").replace(
        "async function refreshAll() {",
        audit_js,
    ).replace(
        "await Promise.all([loadMetrics(), loadEvents(), loadMapMarkers(), loadFleetNodes()]);",
        "await Promise.all([loadMetrics(), loadEvents(), loadMapMarkers(), loadFleetNodes(), loadAuditTrail()]);",
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
