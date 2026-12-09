import asyncio
import json
import re
import shutil
import sqlite3
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

sys.path.insert(0, str(Path(__file__).resolve().parent))
from day4_vajra_engine import DEFAULT_HAZARD_PROMPTS
from day6_stream_engine import DB_PATH, OUTPUT_DIR, UPLOAD_DIR
from day7_shift_export import CSV_OUT, export_shift_csv
from day12_production_router import (
    FALLBACK_YOLO_WEIGHTS,
    IMAGE_EXTS,
    INCOMING_DIR,
    PROCESSED_DIR,
    VajraProductionRouterEngine,
    purge_old_processed_files,
)

SECTOR_COORDS_DEFAULT = {
    "SECTOR-NORTH": (13.1685, 80.2580),
    "SECTOR-SOUTH": (12.9784, 80.2209),
    "SECTOR-EAST": (13.0500, 80.2824),
    "SECTOR-WEST": (13.0489, 80.0755),
    "UNASSIGNED": (13.0827, 80.2707),
}


def ensure_spatial_schema(db_path: Path) -> None:
    """Safely add spatial and sector columns to existing SQLite database."""
    if not db_path.exists():
        return
    with sqlite3.connect(db_path) as conn:
        cols = {row[1] for row in conn.execute("PRAGMA table_info(frame_events)").fetchall()}
        if "sector_id" not in cols:
            conn.execute("ALTER TABLE frame_events ADD COLUMN sector_id TEXT DEFAULT 'UNASSIGNED'")
        if "latitude" not in cols:
            conn.execute("ALTER TABLE frame_events ADD COLUMN latitude REAL")
        if "acknowledged" not in cols:
            conn.execute("ALTER TABLE frame_events ADD COLUMN acknowledged INTEGER NOT NULL DEFAULT 0")
        if "prompts_used" not in cols:
            conn.execute("ALTER TABLE frame_events ADD COLUMN prompts_used TEXT DEFAULT ''")
        if "longitude" not in cols:
            conn.execute("ALTER TABLE frame_events ADD COLUMN longitude REAL")
        conn.commit()


def infer_sector_from_filename(filename: str) -> str:
    """Extract sector tag from filenames like 'drone_sector_north_01.jpg' or 'sector-south.png'."""
    match = re.search(r"sector[-_]?([a-z0-9]+)", filename, flags=re.IGNORECASE)
    if match:
        return f"SECTOR-{match.group(1).upper()}"
    return "UNASSIGNED"


def attach_spatial_metadata(
    db_path: Path,
    event_id: int,
    sector_id: str,
    latitude: float | None = None,
    longitude: float | None = None,
) -> dict:
    clean_sector = (sector_id or "UNASSIGNED").strip().upper()
    default_lat, default_lon = SECTOR_COORDS_DEFAULT.get(clean_sector, SECTOR_COORDS_DEFAULT["UNASSIGNED"])
    lat = latitude if latitude is not None else default_lat
    lon = longitude if longitude is not None else default_lon

    ensure_spatial_schema(db_path)
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "UPDATE frame_events SET sector_id = ?, latitude = ?, longitude = ? WHERE id = ?",
            (clean_sector, lat, lon, event_id),
        )
        conn.commit()
    return {"sector_id": clean_sector, "latitude": lat, "longitude": lon}


def build_geojson_feature_collection(db_path: Path, sector_filter: str | None = None) -> dict:
    """Build an RFC 7946 GeoJSON FeatureCollection for offline GIS/Leaflet mapping."""
    if not db_path.exists():
        return {"type": "FeatureCollection", "features": []}

    ensure_spatial_schema(db_path)
    query = """
        SELECT id, timestamp_utc, source_file, status, max_severity,
               detection_count, inference_ms, detections_json,
               COALESCE(acknowledged, 0) AS acknowledged,
               COALESCE(sector_id, 'UNASSIGNED') AS sector_id,
               latitude, longitude
        FROM frame_events
    """
    params: tuple = ()
    if sector_filter and sector_filter.upper() != "ALL":
        query += " WHERE UPPER(COALESCE(sector_id, 'UNASSIGNED')) = ?"
        params = (sector_filter.upper(),)
    query += " ORDER BY id DESC"

    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(query, params).fetchall()

    features = []
    for r in rows:
        sector = r["sector_id"] or "UNASSIGNED"
        def_lat, def_lon = SECTOR_COORDS_DEFAULT.get(sector, SECTOR_COORDS_DEFAULT["UNASSIGNED"])
        lat = r["latitude"] if r["latitude"] is not None else def_lat
        lon = r["longitude"] if r["longitude"] is not None else def_lon
        dets = json.loads(r["detections_json"])

        features.append(
            {
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": [lon, lat]},
                "properties": {
                    "event_id": r["id"],
                    "timestamp_utc": r["timestamp_utc"],
                    "source_file": r["source_file"],
                    "sector_id": sector,
                    "severity": r["max_severity"],
                    "acknowledged": bool(r["acknowledged"]),
                    "detection_count": r["detection_count"],
                    "inference_ms": r["inference_ms"],
                    "hazards": [f"{d['label']} ({d['confidence']})" for d in dets],
                },
            }
        )
    return {"type": "FeatureCollection", "features": features}


router_engine = VajraProductionRouterEngine(db_path=str(DB_PATH)) if __name__ == "__main__" else None
if router_engine is not None:
    ensure_spatial_schema(DB_PATH)

watcher_state = {
    "enabled": True,
    "poll_interval_sec": 3.0,
    "processed_count": 0,
    "last_scan_utc": None,
    "currently_processing": None,
}


def scan_incoming_folder_once(engine_instance: VajraProductionRouterEngine | None = None) -> list[dict]:
    active_engine = engine_instance or router_engine
    if active_engine is None:
        return []
    queued = sorted(
        [p for p in INCOMING_DIR.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
    )
    if not queued:
        return []

    results = []
    for img_path in queued:
        watcher_state["currently_processing"] = img_path.name
        try:
            inferred_sector = infer_sector_from_filename(img_path.name)
            payload = active_engine.route_and_analyze(
                str(img_path),
                prompts=DEFAULT_HAZARD_PROMPTS,
                route_mode="AUTO_HYBRID",
            )
            spatial = attach_spatial_metadata(
                Path(active_engine.store.db_path),
                payload["event_id"],
                sector_id=inferred_sector,
            )
            payload.update(spatial)

            dest = PROCESSED_DIR / f"{int(time.time())}_{img_path.name}"
            shutil.move(str(img_path), str(dest))
            watcher_state["processed_count"] += 1
            watcher_state["last_scan_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            results.append(payload)
        finally:
            watcher_state["currently_processing"] = None
    return results


async def folder_watcher_loop() -> None:
    while True:
        if watcher_state["enabled"]:
            await asyncio.to_thread(scan_incoming_folder_once)
        await asyncio.sleep(watcher_state["poll_interval_sec"])


@asynccontextmanager
async def lifespan(app: FastAPI):
    ensure_spatial_schema(DB_PATH)
    purge_old_processed_files(PROCESSED_DIR, max_age_hours=24.0)
    task = asyncio.create_task(folder_watcher_loop())
    yield
    task.cancel()


app = FastAPI(
    title="VAJRA Engine 2 — Spatial Command & GIS Triage Console v6",
    version="6.0.0",
    lifespan=lifespan,
)
app.mount("/outputs", StaticFiles(directory=str(OUTPUT_DIR)), name="outputs")


@app.get("/healthz")
def healthz():
    return {
        "status": "ok",
        "engine": "VajraSpatialCommand-v6",
        "fast_model": router_engine.fast_model_path if router_engine else "uninitialized",
        "watcher": watcher_state,
    }


@app.get("/api/metrics")
def get_metrics(sector: str = Query("ALL")):
    if not DB_PATH.exists():
        return {"total_events": 0, "critical_unacked": 0, "avg_latency_ms": 0.0, "watcher": watcher_state}

    ensure_spatial_schema(DB_PATH)
    where_clause = ""
    params: tuple = ()
    if sector.upper() != "ALL":
        where_clause = "WHERE UPPER(COALESCE(sector_id, 'UNASSIGNED')) = ?"
        params = (sector.upper(),)

    with sqlite3.connect(DB_PATH, check_same_thread=False) as conn:
        row = conn.execute(
            f"""
            SELECT
                COUNT(*) AS total_events,
                SUM(CASE WHEN max_severity = 'CRITICAL' THEN 1 ELSE 0 END) AS critical_total,
                SUM(CASE WHEN max_severity = 'CRITICAL' AND COALESCE(acknowledged, 0) = 0 THEN 1 ELSE 0 END) AS critical_unacked,
                ROUND(AVG(CASE WHEN inference_ms > 0 THEN inference_ms END), 1) AS avg_latency_ms
            FROM frame_events
            {where_clause}
            """,
            params,
        ).fetchone()

    queued_files = len(
        [p for p in INCOMING_DIR.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
    )
    return {
        "total_events": row[0] or 0,
        "critical_total": row[1] or 0,
        "critical_unacked": row[2] or 0,
        "avg_latency_ms": row[3] or 0.0,
        "queued_in_feed": queued_files,
        "fast_model": router_engine.fast_model_path if router_engine else FALLBACK_YOLO_WEIGHTS,
        "custom_onnx_active": router_engine.is_custom_hazard_yolo if router_engine else False,
        "watcher": watcher_state,
    }


@app.get("/api/events")
def get_events(limit: int = 30, sector: str = Query("ALL")):
    if not DB_PATH.exists():
        return {"events": []}
    ensure_spatial_schema(DB_PATH)

    where_clause = ""
    params: list = []
    if sector.upper() != "ALL":
        where_clause = "WHERE UPPER(COALESCE(sector_id, 'UNASSIGNED')) = ?"
        params.append(sector.upper())
    params.append(limit)

    with sqlite3.connect(DB_PATH, check_same_thread=False) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            f"""
            SELECT id, timestamp_utc, source_file, status, sharpness_score,
                   mean_brightness, inference_ms, detection_count,
                   max_severity, detections_json,
                   COALESCE(acknowledged, 0) AS acknowledged,
                   COALESCE(prompts_used, '') AS prompts_used,
                   COALESCE(sector_id, 'UNASSIGNED') AS sector_id,
                   latitude, longitude
            FROM frame_events
            {where_clause}
            ORDER BY id DESC
            LIMIT ?
            """,
            tuple(params),
        ).fetchall()

    events = []
    for r in rows:
        item = dict(r)
        item["detections"] = json.loads(item.pop("detections_json"))
        stem = Path(item["source_file"]).stem
        annotated = OUTPUT_DIR / f"day4_{stem}_annotated.jpg"
        item["annotated_url"] = f"/outputs/{annotated.name}" if annotated.exists() else None
        events.append(item)
    return {"events": events}


@app.post("/api/events/{event_id}/ack")
def acknowledge_event(event_id: int):
    with sqlite3.connect(DB_PATH, check_same_thread=False) as conn:
        cur = conn.execute("UPDATE frame_events SET acknowledged = 1 WHERE id = ?", (event_id,))
        conn.commit()
        if cur.rowcount == 0:
            raise HTTPException(status_code=404, detail="Event not found")
    return {"status": "acknowledged", "event_id": event_id}


@app.post("/api/watch/toggle")
def toggle_watcher():
    watcher_state["enabled"] = not watcher_state["enabled"]
    return {"enabled": watcher_state["enabled"]}


@app.post("/api/watch/scan-now")
async def trigger_watch_scan():
    processed = await asyncio.to_thread(scan_incoming_folder_once)
    return {"processed_now": len(processed), "watcher": watcher_state}


@app.post("/api/maintenance/cleanup")
def run_storage_cleanup(max_age_hours: float = 24.0):
    removed = purge_old_processed_files(PROCESSED_DIR, max_age_hours=max_age_hours)
    return {"removed_files": removed, "max_age_hours": max_age_hours}


@app.get("/api/export/csv")
def download_shift_csv():
    export_shift_csv(DB_PATH, CSV_OUT)
    return FileResponse(
        path=str(CSV_OUT),
        media_type="text/csv",
        filename="vajra_shift_report.csv",
    )


@app.get("/api/export/geojson")
def download_geojson(sector: str = Query("ALL")):
    fc = build_geojson_feature_collection(DB_PATH, sector_filter=sector)
    return JSONResponse(
        content=fc,
        headers={"Content-Disposition": 'attachment; filename="vajra_incidents.geojson"'},
    )


@app.post("/api/analyze")
async def analyze_media(
    file: UploadFile = File(...),
    sector_id: str = Form("UNASSIGNED"),
    route_mode: str = Form("AUTO_HYBRID"),
    prompts: str = Form("fire flames, thick smoke, flood water, collapsed debris"),
    score_threshold: float = Form(0.24),
    nms_iou_threshold: float = Form(0.35),
):
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file uploaded.")
    safe_name = Path(file.filename).name
    dest_path = UPLOAD_DIR / safe_name

    with open(dest_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    chosen_sector = (
        infer_sector_from_filename(safe_name)
        if sector_id.upper() == "AUTO"
        else sector_id.upper()
    )
    prompt_list = [p.strip() for p in prompts.split(",") if p.strip()]
    payload = await asyncio.to_thread(
        router_engine.route_and_analyze,
        str(dest_path),
        prompt_list,
        route_mode,
        score_threshold,
        nms_iou_threshold,
    )
    spatial = attach_spatial_metadata(DB_PATH, payload["event_id"], sector_id=chosen_sector)
    payload.update(spatial)
    payload["annotated_url"] = f"/outputs/day4_{dest_path.stem}_annotated.jpg"
    return payload


@app.get("/", response_class=HTMLResponse)
def dashboard_ui():
    return """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>VAJRA Engine 2 — Spatial Command Console v6</title>
  <style>
    body { font-family: system-ui, -apple-system, sans-serif; background: #0f172a; color: #e2e8f0; margin: 0; padding: 24px; }
    .container { max-width: 1180px; margin: 0 auto; }
    header { display: flex; justify-content: space-between; align-items: center; border-bottom: 1px solid #334155; padding-bottom: 16px; margin-bottom: 20px; gap: 12px; flex-wrap: wrap; }
    h1 { margin: 0; font-size: 1.4rem; color: #f8fafc; }
    .header-actions { display: flex; gap: 10px; align-items: center; flex-wrap: wrap; }
    .export-link { background: #334155; color: #f8fafc; text-decoration: none; padding: 7px 13px; border-radius: 6px; font-size: 0.82rem; font-weight: 600; border: 1px solid #475569; }
    .kpi-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 14px; margin-bottom: 20px; }
    .kpi { background: #1e293b; border: 1px solid #334155; border-radius: 10px; padding: 14px 16px; }
    .kpi-label { font-size: 0.78rem; color: #94a3b8; text-transform: uppercase; letter-spacing: 0.04em; }
    .kpi-val { font-size: 1.55rem; font-weight: 700; color: #f8fafc; margin-top: 4px; }
    .kpi-crit { color: #f87171; }
    .panel { background: #1e293b; padding: 18px; border-radius: 10px; border: 1px solid #334155; margin-bottom: 22px; display: grid; gap: 14px; }
    .row { display: flex; gap: 10px; align-items: center; flex-wrap: wrap; }
    input[type="text"], select { background: #0f172a; border: 1px solid #475569; color: #f8fafc; padding: 9px 12px; border-radius: 6px; }
    input[type="text"] { flex: 1; min-width: 240px; }
    label { font-size: 0.82rem; color: #cbd5e1; display: flex; align-items: center; gap: 6px; }
    button { background: #2563eb; color: white; border: none; padding: 9px 16px; border-radius: 6px; font-weight: 600; cursor: pointer; }
    button.sec { background: #334155; border: 1px solid #475569; }
    button.preset { background: #0f172a; border: 1px solid #475569; font-size: 0.78rem; padding: 6px 11px; }
    button:disabled { background: #475569; cursor: not-allowed; }
    .ack-btn { background: #0f766e; padding: 5px 10px; font-size: 0.78rem; margin-top: 10px; }
    .ack-done { color: #34d399; font-size: 0.78rem; font-weight: 600; margin-top: 10px; display: inline-block; }
    .sector-pill { background: #1d4ed8; color: #dbeafe; padding: 2px 7px; border-radius: 4px; font-size: 0.72rem; font-weight: 700; margin-left: 6px; }
    .grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(330px, 1fr)); gap: 18px; }
    .card { background: #1e293b; border: 1px solid #334155; border-radius: 10px; overflow: hidden; }
    .card img { width: 100%; height: 210px; object-fit: cover; background: #020617; display: block; }
    .card-body { padding: 14px; }
    .sev { display: inline-block; padding: 3px 8px; border-radius: 4px; font-size: 0.75rem; font-weight: 700; }
    .CRITICAL { background: #991b1b; color: #fecaca; }
    .ADVISORY { background: #92400e; color: #fde68a; }
    .CLEAR { background: #166534; color: #bbf7d0; }
    .meta { font-size: 0.82rem; color: #94a3b8; margin: 6px 0; }
    ul { margin: 8px 0 0; padding-left: 18px; font-size: 0.85rem; }
  </style>
</head>
<body>
  <div class="container">
    <header>
      <div>
        <h1>VAJRA Engine 2 — Spatial Command & GIS Triage v6</h1>
        <div class="meta" id="tierBanner">Tier-1 Fast Model: loading... • GeoJSON + Sector Triage Active</div>
      </div>
      <div class="header-actions">
        <select id="sectorFilter" onchange="refreshAll()">
          <option value="ALL">View: All Sectors</option>
          <option value="SECTOR-NORTH">SECTOR-NORTH</option>
          <option value="SECTOR-SOUTH">SECTOR-SOUTH</option>
          <option value="SECTOR-EAST">SECTOR-EAST</option>
          <option value="SECTOR-WEST">SECTOR-WEST</option>
          <option value="UNASSIGNED">UNASSIGNED</option>
        </select>
        <button class="sec" id="watchToggleBtn" onclick="toggleWatcher()">Watcher: ON</button>
        <button class="sec" onclick="scanNow()">Flush Feed</button>
        <a class="export-link" href="/api/export/csv">↓ CSV</a>
        <a class="export-link" id="geojsonLink" href="/api/export/geojson">↓ GeoJSON</a>
      </div>
    </header>

    <div class="kpi-grid">
      <div class="kpi"><div class="kpi-label">Sector Frames Analyzed</div><div class="kpi-val" id="kpiTotal">0</div></div>
      <div class="kpi"><div class="kpi-label">Unacked Critical Alerts</div><div class="kpi-val kpi-crit" id="kpiCrit">0</div></div>
      <div class="kpi"><div class="kpi-label">Mean CPU Inference</div><div class="kpi-val" id="kpiLat">0 ms</div></div>
      <div class="kpi"><div class="kpi-label">Feed Queue / Processed</div><div class="kpi-val" id="kpiFeed">0 / 0</div></div>
    </div>

    <div class="panel">
      <div class="row">
        <span class="meta">Tactical Presets:</span>
        <button class="preset" onclick="applyPreset('fire flames, thick smoke')">Urban Fire</button>
        <button class="preset" onclick="applyPreset('flood water, submerged vehicle, stranded person')">Flood Triage</button>
        <button class="preset" onclick="applyPreset('collapsed debris, damaged building, trapped person')">Structural Collapse</button>
        <button class="preset" onclick="applyPreset('fire flames, thick smoke, flood water, collapsed debris')">All Hazards</button>
      </div>
      <div class="row">
        <input type="file" id="fileInput" accept="image/*" />
        <select id="uploadSector">
          <option value="AUTO">Sector: Auto-Detect Filename</option>
          <option value="SECTOR-NORTH">SECTOR-NORTH</option>
          <option value="SECTOR-SOUTH">SECTOR-SOUTH</option>
          <option value="SECTOR-EAST">SECTOR-EAST</option>
          <option value="SECTOR-WEST">SECTOR-WEST</option>
        </select>
        <select id="routeMode">
          <option value="AUTO_HYBRID">Route: Auto Hybrid (Fast Tier-1 + OWLv2)</option>
          <option value="FAST_ONLY">Route: Fast Triage Only (&lt;120ms)</option>
          <option value="DEEP_OWLV2">Route: Deep Zero-Shot Only (OWLv2)</option>
        </select>
        <input type="text" id="promptsInput" value="fire flames, thick smoke, flood water, collapsed debris" />
      </div>
      <div class="row">
        <label>Confidence ≥ <span id="confVal">0.24</span>
          <input type="range" id="confSlider" min="0.10" max="0.60" step="0.02" value="0.24" oninput="confVal.textContent=this.value" />
        </label>
        <label>NMS IoU ≤ <span id="nmsVal">0.35</span>
          <input type="range" id="nmsSlider" min="0.15" max="0.75" step="0.05" value="0.35" oninput="nmsVal.textContent=this.value" />
        </label>
        <button id="analyzeBtn" onclick="uploadMedia()">Route & Scan Frame</button>
        <label><input type="checkbox" id="autoRefreshChk" checked /> Auto-Refresh (5s)</label>
        <span id="statusText" class="meta"></span>
      </div>
    </div>

    <div id="eventsGrid" class="grid"></div>
  </div>

  <script>
    function applyPreset(queryStr) {
      document.getElementById('promptsInput').value = queryStr;
    }

    function currentSector() {
      return document.getElementById('sectorFilter').value;
    }

    async function ackEvent(id) {
      await fetch(`/api/events/${id}/ack`, { method: 'POST' });
      await refreshAll();
    }

    async function toggleWatcher() {
      const res = await fetch('/api/watch/toggle', { method: 'POST' });
      const data = await res.json();
      document.getElementById('watchToggleBtn').textContent = `Watcher: ${data.enabled ? 'ON' : 'OFF'}`;
    }

    async function scanNow() {
      document.getElementById('statusText').textContent = 'Scanning incoming_feed...';
      const res = await fetch('/api/watch/scan-now', { method: 'POST' });
      const data = await res.json();
      document.getElementById('statusText').textContent = `Processed ${data.processed_now} queued frame(s).`;
      await refreshAll();
    }

    async function loadMetrics() {
      const sec = encodeURIComponent(currentSector());
      document.getElementById('geojsonLink').href = `/api/export/geojson?sector=${sec}`;
      const res = await fetch(`/api/metrics?sector=${sec}`);
      const m = await res.json();
      document.getElementById('kpiTotal').textContent = m.total_events;
      document.getElementById('kpiCrit').textContent = m.critical_unacked;
      document.getElementById('kpiLat').textContent = `${m.avg_latency_ms} ms`;
      document.getElementById('kpiFeed').textContent = `${m.queued_in_feed} / ${m.watcher.processed_count}`;
      document.getElementById('watchToggleBtn').textContent = `Watcher: ${m.watcher.enabled ? 'ON' : 'OFF'}`;
      const modeBadge = m.custom_onnx_active ? 'Custom Hazard Fast-Tier' : 'Standard COCO YOLOv11n';
      document.getElementById('tierBanner').textContent = `Tier-1 Fast Model: ${m.fast_model} (${modeBadge}) • GeoJSON + Sector Triage Active`;
    }

    async function loadEvents() {
      const sec = encodeURIComponent(currentSector());
      const res = await fetch(`/api/events?sector=${sec}`);
      const data = await res.json();
      const grid = document.getElementById('eventsGrid');
      grid.innerHTML = data.events.map(ev => `
        <div class="card">
          ${ev.annotated_url ? `<img src="${ev.annotated_url}?t=${ev.id}" alt="${ev.source_file}" />` : ''}
          <div class="card-body">
            <span class="sev ${ev.max_severity}">${ev.max_severity}</span>
            <span class="sector-pill">${ev.sector_id || 'UNASSIGNED'}</span>
            <div style="margin-top:6px;"><strong>${ev.source_file}</strong></div>
            <div class="meta">Latency: ${ev.inference_ms} ms | GPS: ${ev.latitude?.toFixed(4) ?? 'N/A'}, ${ev.longitude?.toFixed(4) ?? 'N/A'}</div>
            <ul>
              ${ev.detections.length
                ? ev.detections.map(d => `<li><strong>${d.label}</strong> (${(d.confidence * 100).toFixed(1)}%)</li>`).join('')
                : '<li>No hazards above threshold</li>'}
            </ul>
            ${ev.acknowledged
              ? '<span class="ack-done">✓ Responder Acknowledged</span>'
              : `<button class="ack-btn" onclick="ackEvent(${ev.id})">Acknowledge Alert</button>`}
          </div>
        </div>
      `).join('');
    }

    async function refreshAll() {
      await Promise.all([loadMetrics(), loadEvents()]);
    }

    async function uploadMedia() {
      const input = document.getElementById('fileInput');
      if (!input.files.length) return;
      const btn = document.getElementById('analyzeBtn');
      const status = document.getElementById('statusText');
      btn.disabled = true;
      status.textContent = 'Routing frame...';

      const formData = new FormData();
      formData.append('file', input.files[0]);
      formData.append('sector_id', document.getElementById('uploadSector').value);
      formData.append('route_mode', document.getElementById('routeMode').value);
      formData.append('prompts', document.getElementById('promptsInput').value);
      formData.append('score_threshold', document.getElementById('confSlider').value);
      formData.append('nms_iou_threshold', document.getElementById('nmsSlider').value);

      try {
        const res = await fetch('/api/analyze', { method: 'POST', body: formData });
        if (!res.ok) throw new Error('Scan failed');
        const data = await res.json();
        status.textContent = `[${data.sector_id}] Complete via ${data.route_taken} (${data.inference_latency_ms} ms)`;
        await refreshAll();
      } catch (err) {
        status.textContent = 'Error: ' + err.message;
      } finally {
        btn.disabled = false;
      }
    }

    refreshAll();
    setInterval(() => {
      if (document.getElementById('autoRefreshChk').checked) {
        refreshAll();
      }
    }, 5000);
  </script>
</body>
</html>"""


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)

