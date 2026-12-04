import asyncio
import json
import shutil
import sqlite3
import sys
from pathlib import Path
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

# Ensure local imports work whether launched from root or src/
sys.path.insert(0, str(Path(__file__).resolve().parent))
from day4_vajra_engine import VajraProductionEngine

DB_PATH = Path("outputs/vajra_alerts.db")
UPLOAD_DIR = Path("data/uploads")
OUTPUT_DIR = Path("outputs")

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="VAJRA Engine 2 — Responder Vision Console", version="1.0.0")
app.mount("/outputs", StaticFiles(directory=str(OUTPUT_DIR)), name="outputs")

# Initialize single model instance in RAM to stay within 7.88 GB workstation budget
engine = VajraProductionEngine(db_path=str(DB_PATH))


def query_events(limit: int = 25) -> list[dict]:
    if not DB_PATH.exists():
        return []
    with sqlite3.connect(DB_PATH, check_same_thread=False) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            """
            SELECT id, timestamp_utc, source_file, status, sharpness_score,
                   mean_brightness, inference_ms, detection_count,
                   max_severity, detections_json
            FROM frame_events
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    events = []
    for r in rows:
        item = dict(r)
        item["detections"] = json.loads(item.pop("detections_json"))
        stem = Path(item["source_file"]).stem
        annotated = OUTPUT_DIR / f"day4_{stem}_annotated.jpg"
        item["annotated_url"] = f"/outputs/{annotated.name}" if annotated.exists() else None
        events.append(item)
    return events


@app.get("/healthz")
def healthz():
    return {
        "status": "ok",
        "model_loaded": True,
        "db_exists": DB_PATH.exists(),
    }


@app.get("/api/events")
def get_events(limit: int = 25):
    return {"events": query_events(limit=limit)}


@app.post("/api/analyze")
async def analyze_upload(file: UploadFile = File(...)):
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file uploaded.")
    safe_name = Path(file.filename).name
    dest_path = UPLOAD_DIR / safe_name

    with open(dest_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    # Offload CPU-bound OWLv2 inference to worker thread so FastAPI event loop stays responsive
    payload = await asyncio.to_thread(engine.process_frame, str(dest_path))
    stem = dest_path.stem
    payload["annotated_url"] = f"/outputs/day4_{stem}_annotated.jpg"
    return payload


@app.get("/", response_class=HTMLResponse)
def dashboard_ui():
    return """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>VAJRA Engine 2 — Vision Console</title>
  <style>
    body { font-family: system-ui, -apple-system, sans-serif; background: #0f172a; color: #e2e8f0; margin: 0; padding: 24px; }
    .container { max-width: 1100px; margin: 0 auto; }
    header { display: flex; justify-content: space-between; align-items: center; border-bottom: 1px solid #334155; padding-bottom: 16px; margin-bottom: 24px; }
    h1 { margin: 0; font-size: 1.4rem; color: #f8fafc; }
    .badge-notice { background: #1e293b; border: 1px solid #475569; padding: 6px 12px; border-radius: 6px; font-size: 0.8rem; color: #94a3b8; }
    .upload-box { background: #1e293b; padding: 20px; border-radius: 10px; border: 1px solid #334155; margin-bottom: 24px; display: flex; gap: 12px; align-items: center; flex-wrap: wrap; }
    button { background: #2563eb; color: white; border: none; padding: 10px 18px; border-radius: 6px; font-weight: 600; cursor: pointer; }
    button:disabled { background: #475569; cursor: not-allowed; }
    .grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(320px, 1fr)); gap: 18px; }
    .card { background: #1e293b; border: 1px solid #334155; border-radius: 10px; overflow: hidden; }
    .card img { width: 100%; height: 210px; object-fit: cover; background: #020617; display: block; }
    .card-body { padding: 14px; }
    .sev { display: inline-block; padding: 3px 8px; border-radius: 4px; font-size: 0.75rem; font-weight: 700; }
    .CRITICAL { background: #991b1b; color: #fecaca; }
    .ADVISORY { background: #92400e; color: #fde68a; }
    .CLEAR { background: #166534; color: #bbf7d0; }
    .meta { font-size: 0.82rem; color: #94a3b8; margin: 8px 0; }
    ul { margin: 8px 0 0; padding-left: 18px; font-size: 0.85rem; }
  </style>
</head>
<body>
  <div class="container">
    <header>
      <div>
        <h1>VAJRA Engine 2 — Disaster Scene Assessment</h1>
        <div class="meta">Model: google/owlv2-base-patch16 (CPU Offline Mode)</div>
      </div>
      <div class="badge-notice">Human-in-the-Loop Decision Support Only</div>
    </header>

    <div class="upload-box">
      <input type="file" id="fileInput" accept="image/*" />
      <button id="analyzeBtn" onclick="uploadFrame()">Run Zero-Shot Scan</button>
      <span id="statusText" class="meta"></span>
    </div>

    <div id="eventsGrid" class="grid"></div>
  </div>

  <script>
    async function loadEvents() {
      const res = await fetch('/api/events');
      const data = await res.json();
      const grid = document.getElementById('eventsGrid');
      grid.innerHTML = data.events.map(ev => `
        <div class="card">
          ${ev.annotated_url ? `<img src="${ev.annotated_url}?t=${ev.id}" alt="${ev.source_file}" />` : ''}
          <div class="card-body">
            <span class="sev ${ev.max_severity}">${ev.max_severity}</span>
            <strong style="margin-left:8px;">${ev.source_file}</strong>
            <div class="meta">Latency: ${ev.inference_ms} ms | Sharpness: ${ev.sharpness_score ?? 'N/A'}</div>
            <ul>
              ${ev.detections.length
                ? ev.detections.map(d => `<li><strong>${d.label}</strong> (${(d.confidence * 100).toFixed(1)}%)</li>`).join('')
                : '<li>No hazards above threshold</li>'}
            </ul>
          </div>
        </div>
      `).join('');
    }

    async function uploadFrame() {
      const input = document.getElementById('fileInput');
      if (!input.files.length) return;
      const btn = document.getElementById('analyzeBtn');
      const status = document.getElementById('statusText');
      btn.disabled = true;
      status.textContent = 'Running CPU inference (~15-20s)...';

      const formData = new FormData();
      formData.append('file', input.files[0]);

      try {
        const res = await fetch('/api/analyze', { method: 'POST', body: formData });
        if (!res.ok) throw new Error('Scan failed');
        status.textContent = 'Scan complete.';
        await loadEvents();
      } catch (err) {
        status.textContent = 'Error: ' + err.message;
      } finally {
        btn.disabled = false;
      }
    }

    loadEvents();
  </script>
</body>
</html>"""


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
