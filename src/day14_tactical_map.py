import asyncio
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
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

STATIC_DIR = Path("static")
STATIC_DIR.mkdir(parents=True, exist_ok=True)

router_engine = VajraProductionRouterEngine(db_path=str(DB_PATH)) if __name__ == "__main__" else None
if router_engine is not None:
    day13.router_engine = router_engine
    day13.ensure_spatial_schema(DB_PATH)


@asynccontextmanager
async def lifespan(app: FastAPI):
    day13.ensure_spatial_schema(DB_PATH)
    purge_old_processed_files(PROCESSED_DIR, max_age_hours=24.0)
    task = asyncio.create_task(day13.folder_watcher_loop())
    yield
    task.cancel()


app = FastAPI(
    title="VAJRA Engine 2 — Offline Tactical Map & Spatial Console v7",
    version="7.0.0",
    lifespan=lifespan,
)
app.mount("/outputs", StaticFiles(directory=str(OUTPUT_DIR)), name="outputs")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

# Reuse all Day 13 REST endpoints directly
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
    leaflet_ready = (STATIC_DIR / "vendor" / "leaflet.js").exists()
    return {
        "status": "ok",
        "engine": "VajraTacticalMap-v7",
        "offline_leaflet_bundled": leaflet_ready,
        "fast_model": router_engine.fast_model_path if router_engine else FALLBACK_YOLO_WEIGHTS,
        "watcher": day13.watcher_state,
    }


@app.get("/", response_class=HTMLResponse)
def dashboard_ui():
    return """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>VAJRA Engine 2 — Offline Tactical Map Console v7</title>
  <link rel="stylesheet" href="/static/vendor/leaflet.css" />
  <style>
    body { font-family: system-ui, -apple-system, sans-serif; background: #0f172a; color: #e2e8f0; margin: 0; padding: 24px; }
    .container { max-width: 1220px; margin: 0 auto; }
    header { display: flex; justify-content: space-between; align-items: center; border-bottom: 1px solid #334155; padding-bottom: 16px; margin-bottom: 20px; gap: 12px; flex-wrap: wrap; }
    h1 { margin: 0; font-size: 1.4rem; color: #f8fafc; }
    .header-actions { display: flex; gap: 10px; align-items: center; flex-wrap: wrap; }
    .export-link { background: #334155; color: #f8fafc; text-decoration: none; padding: 7px 13px; border-radius: 6px; font-size: 0.82rem; font-weight: 600; border: 1px solid #475569; }
    .kpi-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 14px; margin-bottom: 20px; }
    .kpi { background: #1e293b; border: 1px solid #334155; border-radius: 10px; padding: 14px 16px; }
    .kpi-label { font-size: 0.78rem; color: #94a3b8; text-transform: uppercase; letter-spacing: 0.04em; }
    .kpi-val { font-size: 1.55rem; font-weight: 700; color: #f8fafc; margin-top: 4px; }
    .kpi-crit { color: #f87171; }
    .panel { background: #1e293b; padding: 18px; border-radius: 10px; border: 1px solid #334155; margin-bottom: 20px; display: grid; gap: 14px; }
    .row { display: flex; gap: 10px; align-items: center; flex-wrap: wrap; }
    input[type="text"], select { background: #0f172a; border: 1px solid #475569; color: #f8fafc; padding: 9px 12px; border-radius: 6px; }
    input[type="text"] { flex: 1; min-width: 240px; }
    label { font-size: 0.82rem; color: #cbd5e1; display: flex; align-items: center; gap: 6px; }
    button { background: #2563eb; color: white; border: none; padding: 9px 16px; border-radius: 6px; font-weight: 600; cursor: pointer; }
    button.sec { background: #334155; border: 1px solid #475569; }
    button.preset { background: #0f172a; border: 1px solid #475569; font-size: 0.78rem; padding: 6px 11px; }
    button:disabled { background: #475569; cursor: not-allowed; }
    #mapWrap { background: #1e293b; border: 1px solid #334155; border-radius: 10px; padding: 12px; margin-bottom: 22px; }
    #tacticalMap { height: 320px; width: 100%; border-radius: 8px; background: #020617; }
    .leaflet-popup-content-wrapper { background: #1e293b; color: #f8fafc; border: 1px solid #475569; }
    .leaflet-popup-tip { background: #1e293b; }
    .ack-btn { background: #0f766e; padding: 5px 10px; font-size: 0.78rem; margin-top: 8px; }
    .ack-done { color: #34d399; font-size: 0.78rem; font-weight: 600; margin-top: 8px; display: inline-block; }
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
        <h1>VAJRA Engine 2 — Offline Tactical Map & Spatial Console v7</h1>
        <div class="meta" id="tierBanner">Tier-1 Fast Model: loading... • Local Leaflet GIS Active</div>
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
        <button class="sec" id="mapToggleBtn" onclick="toggleMap()">Hide Map</button>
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

    <div id="mapWrap">
      <div class="row" style="justify-content: space-between; margin-bottom: 8px;">
        <span class="meta"><strong>Live Sector Incident Map</strong> (Offline-ready local Leaflet bundle • Click marker to inspect/acknowledge)</span>
        <span class="meta">● Red: CRITICAL &nbsp; ● Amber: ADVISORY &nbsp; ● Green: CLEAR</span>
      </div>
      <div id="tacticalMap"></div>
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

  <script src="/static/vendor/leaflet.js"></script>
  <script>
    let map = null;
    let markerLayer = null;
    let mapVisible = true;

    function initMap() {
      if (typeof L === 'undefined') {
        document.getElementById('tacticalMap').innerHTML =
          '<div style="padding:24px;color:#94a3b8;">Leaflet offline bundle not found. Run Step 1 to populate static/vendor/leaflet.js.</div>';
        return;
      }
      map = L.map('tacticalMap').setView([13.0827, 80.2707], 11);
      // Dark tactical grid background works even when offline without internet map tiles
      const tileLayer = L.tileLayer('https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png', {
        attribution: 'VAJRA Offline GIS',
        maxZoom: 18
      });
      tileLayer.addTo(map);
      markerLayer = L.layerGroup().addTo(map);
    }

    function toggleMap() {
      mapVisible = !mapVisible;
      document.getElementById('mapWrap').style.display = mapVisible ? 'block' : 'none';
      document.getElementById('mapToggleBtn').textContent = mapVisible ? 'Hide Map' : 'Show Map';
      if (mapVisible && map) {
        setTimeout(() => map.invalidateSize(), 100);
      }
    }

    function severityColor(sev) {
      if (sev === 'CRITICAL') return '#ef4444';
      if (sev === 'ADVISORY') return '#f59e0b';
      return '#22c55e';
    }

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
      document.getElementById('tierBanner').textContent = `Tier-1 Fast Model: ${m.fast_model} (${modeBadge}) • Local Leaflet GIS Active`;
    }

    async function loadMapMarkers() {
      if (!map || !markerLayer) return;
      const sec = encodeURIComponent(currentSector());
      const res = await fetch(`/api/export/geojson?sector=${sec}`);
      const fc = await res.json();
      markerLayer.clearLayers();

      const bounds = [];
      for (const feat of fc.features) {
        const [lon, lat] = feat.geometry.coordinates;
        const p = feat.properties;
        // Slight deterministic jitter per event_id so co-located sector events remain clickable
        const jitterLat = lat + ((p.event_id % 7) - 3) * 0.0012;
        const jitterLon = lon + ((p.event_id % 5) - 2) * 0.0012;
        bounds.push([jitterLat, jitterLon]);

        const color = severityColor(p.severity);
        const marker = L.circleMarker([jitterLat, jitterLon], {
          radius: p.severity === 'CRITICAL' ? 10 : 8,
          fillColor: color,
          color: '#f8fafc',
          weight: 1.5,
          opacity: 1,
          fillOpacity: 0.85
        });
        const hazardList = p.hazards.length ? p.hazards.join(', ') : 'No hazards';
        const ackHtml = p.acknowledged
          ? '<div style="color:#34d399;margin-top:6px;">✓ Acknowledged</div>'
          : `<button class="ack-btn" onclick="ackEvent(${p.event_id})">Acknowledge</button>`;
        marker.bindPopup(`
          <strong>[${p.sector_id}] ${p.source_file}</strong><br/>
          Severity: <span style="color:${color};font-weight:700;">${p.severity}</span><br/>
          Hazards: ${hazardList}<br/>
          ${ackHtml}
        `);
        marker.addTo(markerLayer);
      }
      if (bounds.length > 0) {
        map.fitBounds(bounds, { padding: [30, 30], maxZoom: 13 });
      }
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
      await Promise.all([loadMetrics(), loadEvents(), loadMapMarkers()]);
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

    initMap();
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
