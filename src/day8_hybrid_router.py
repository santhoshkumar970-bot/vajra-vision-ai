import asyncio
import cv2
import json
import shutil
import sqlite3
import sys
import time
import torch
from pathlib import Path
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parent))
from day2_preprocess import (
    assess_frame_quality,
    enhance_low_visibility,
    resize_with_aspect_ratio,
)
from day4_vajra_engine import DEFAULT_HAZARD_PROMPTS, HIGH_SEVERITY_LABELS
from day6_stream_engine import DB_PATH, OUTPUT_DIR, UPLOAD_DIR, VajraStreamEngine
from day7_shift_export import CSV_OUT, export_shift_csv

YOLO_FAST_WEIGHTS = "yolo11n.pt"
COCO_RESPONDER_CLASSES = {0: "person", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck", 8: "boat"}


class VajraHybridRouterEngine(VajraStreamEngine):
    """Day 8 Engine: Two-tier Vision Router (Fast YOLOv11n CPU screener + Deep OWLv2 zero-shot)."""

    def __init__(self, db_path: str = str(DB_PATH)):
        super().__init__(db_path=db_path)
        print(f"[VAJRA Router] Loading Fast-Path YOLOv11n ({YOLO_FAST_WEIGHTS})...")
        self.fast_detector = YOLO(YOLO_FAST_WEIGHTS)
        print("[VAJRA Router] Hybrid two-tier routing ready.")

    def _run_fast_yolo(self, bgr_img, conf_thresh: float = 0.35) -> tuple[list[dict], float]:
        t0 = time.perf_counter()
        results = self.fast_detector.predict(
            source=bgr_img,
            classes=list(COCO_RESPONDER_CLASSES.keys()),
            conf=conf_thresh,
            verbose=False,
        )[0]
        fast_ms = round((time.perf_counter() - t0) * 1000, 2)

        fast_dets = []
        for box in results.boxes:
            cls_id = int(box.cls.item())
            x1, y1, x2, y2 = [round(float(c), 1) for c in box.xyxy[0].tolist()]
            fast_dets.append(
                {
                    "label": f"{COCO_RESPONDER_CLASSES[cls_id]} [fast-yolo]",
                    "confidence": round(float(box.conf.item()), 3),
                    "bbox_xyxy": [x1, y1, x2, y2],
                    "tier": "FAST_YOLO",
                }
            )
        return fast_dets, fast_ms

    def route_and_analyze(
        self,
        image_path: str,
        prompts: list[str] | None = None,
        route_mode: str = "AUTO_HYBRID",
        score_threshold: float = 0.24,
        nms_iou_threshold: float = 0.35,
    ) -> dict:
        """
        route_mode:
          - FAST_ONLY: Runs only YOLOv11n (~80ms on CPU) for rapid person/vehicle triage.
          - AUTO_HYBRID: Runs Fast YOLOv11n first, then escalates to OWLv2 if disaster prompts are active.
          - DEEP_OWLV2: Runs full zero-shot OWLv2 scan directly.
        """
        t_start = time.perf_counter()
        path = Path(image_path)
        active_prompts = [p.strip() for p in (prompts or DEFAULT_HAZARD_PROMPTS) if p.strip()]

        raw_bgr = cv2.imread(str(path))
        if raw_bgr is None:
            raise FileNotFoundError(f"Could not load image at: {path}")

        resized_bgr = resize_with_aspect_ratio(raw_bgr, max_dim=1024)
        gray = cv2.cvtColor(resized_bgr, cv2.COLOR_BGR2GRAY)
        quality = assess_frame_quality(gray)

        if quality["is_blurry"]:
            payload = {
                "status": "SKIPPED_BLURRY",
                "route_taken": "QUALITY_GATE_DROP",
                "source_file": path.name,
                "quality_gate": quality,
                "detections": [],
            }
            payload["event_id"] = self.store.log_event(payload)
            return payload

        enhanced_bgr = enhance_low_visibility(resized_bgr)
        fast_dets, fast_ms = ([], 0.0)
        if route_mode in {"FAST_ONLY", "AUTO_HYBRID"}:
            fast_dets, fast_ms = self._run_fast_yolo(enhanced_bgr)

        # Decide whether to escalate to ~9.5s OWLv2 zero-shot pass
        hazard_queries = [
            q for q in active_prompts if q.lower() not in {"person", "vehicle", "car", "truck"}
        ]
        should_escalate = (route_mode == "DEEP_OWLV2") or (
            route_mode == "AUTO_HYBRID" and len(hazard_queries) > 0
        )

        if not should_escalate:
            annotated_bgr = enhanced_bgr.copy()
            for d in fast_dets:
                x1, y1, x2, y2 = [int(v) for v in d["bbox_xyxy"]]
                cv2.rectangle(annotated_bgr, (x1, y1), (x2, y2), (255, 190, 0), 2)
                cv2.putText(
                    annotated_bgr,
                    f"{d['label']}: {d['confidence']:.2f}",
                    (x1, max(y1 - 8, 15)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 190, 0),
                    2,
                )

            annotated_file = OUTPUT_DIR / f"day4_{path.stem}_annotated.jpg"
            cv2.imwrite(str(annotated_file), annotated_bgr)

            payload = {
                "status": "ANALYZED",
                "route_taken": "FAST_YOLOV11_ONLY",
                "source_file": path.name,
                "quality_gate": quality,
                "fast_yolo_ms": fast_ms,
                "owlv2_ms": 0.0,
                "inference_latency_ms": fast_ms,
                "total_pipeline_ms": round((time.perf_counter() - t_start) * 1000, 2),
                "prompts_used": ["person", "vehicle (COCO fast-path)"],
                "detections": fast_dets,
            }
            event_id = self.store.log_event(payload)
            payload["event_id"] = event_id
            with sqlite3.connect(self.store.db_path) as conn:
                conn.execute(
                    "UPDATE frame_events SET prompts_used = ? WHERE id = ?",
                    ("FAST_YOLOV11: person, vehicle", event_id),
                )
                conn.commit()
            return payload

        # Full Hybrid Path: Run OWLv2 zero-shot and merge fast-path boxes onto the annotated frame
        deep_payload = self.process_frame_custom(
            str(path),
            prompts=active_prompts,
            score_threshold=score_threshold,
            nms_iou_threshold=nms_iou_threshold,
        )
        annotated_file = OUTPUT_DIR / f"day4_{path.stem}_annotated.jpg"
        annotated_bgr = cv2.imread(str(annotated_file))
        for d in fast_dets:
            d["tier"] = "FAST_YOLO"
            x1, y1, x2, y2 = [int(v) for v in d["bbox_xyxy"]]
            cv2.rectangle(annotated_bgr, (x1, y1), (x2, y2), (255, 190, 0), 2)
            cv2.putText(
                annotated_bgr,
                f"{d['label']}: {d['confidence']:.2f}",
                (x1, max(y1 - 8, 15)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (255, 190, 0),
                2,
            )
        cv2.imwrite(str(annotated_file), annotated_bgr)

        merged_dets = deep_payload["detections"] + fast_dets
        deep_payload["route_taken"] = f"HYBRID_YOLO({fast_ms}ms)+OWLV2({deep_payload['inference_latency_ms']}ms)"
        deep_payload["fast_yolo_ms"] = fast_ms
        deep_payload["detections"] = merged_dets
        deep_payload["deduplicated_detections"] = len(merged_dets)

        with sqlite3.connect(self.store.db_path) as conn:
            conn.execute(
                "UPDATE frame_events SET detection_count = ?, detections_json = ? WHERE id = ?",
                (len(merged_dets), json.dumps(merged_dets), deep_payload["event_id"]),
            )
            conn.commit()

        return deep_payload


app = FastAPI(title="VAJRA Engine 2 — Hybrid Vision Router Console v3", version="3.0.0")
app.mount("/outputs", StaticFiles(directory=str(OUTPUT_DIR)), name="outputs")
router_engine = VajraHybridRouterEngine(db_path=str(DB_PATH)) if __name__ == "__main__" else None


@app.get("/healthz")
def healthz():
    return {"status": "ok", "engine": "VajraHybridRouterEngine-v3", "db_exists": DB_PATH.exists()}


@app.get("/api/events")
def get_events(limit: int = 30):
    if not DB_PATH.exists():
        return {"events": []}
    with sqlite3.connect(DB_PATH, check_same_thread=False) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            """
            SELECT id, timestamp_utc, source_file, status, sharpness_score,
                   mean_brightness, inference_ms, detection_count,
                   max_severity, detections_json,
                   COALESCE(acknowledged, 0) AS acknowledged,
                   COALESCE(prompts_used, '') AS prompts_used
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
    return {"events": events}


@app.post("/api/events/{event_id}/ack")
def acknowledge_event(event_id: int):
    with sqlite3.connect(DB_PATH, check_same_thread=False) as conn:
        cur = conn.execute("UPDATE frame_events SET acknowledged = 1 WHERE id = ?", (event_id,))
        conn.commit()
        if cur.rowcount == 0:
            raise HTTPException(status_code=404, detail="Event not found")
    return {"status": "acknowledged", "event_id": event_id}


@app.get("/api/export/csv")
def download_shift_csv():
    export_shift_csv(DB_PATH, CSV_OUT)
    return FileResponse(
        path=str(CSV_OUT),
        media_type="text/csv",
        filename="vajra_shift_report.csv",
    )


@app.post("/api/analyze")
async def analyze_media(
    file: UploadFile = File(...),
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

    prompt_list = [p.strip() for p in prompts.split(",") if p.strip()]
    payload = await asyncio.to_thread(
        router_engine.route_and_analyze,
        str(dest_path),
        prompt_list,
        route_mode,
        score_threshold,
        nms_iou_threshold,
    )
    payload["annotated_url"] = f"/outputs/day4_{dest_path.stem}_annotated.jpg"
    return payload


@app.get("/", response_class=HTMLResponse)
def dashboard_ui():
    return """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>VAJRA Engine 2 — Hybrid Vision Router Console</title>
  <style>
    body { font-family: system-ui, -apple-system, sans-serif; background: #0f172a; color: #e2e8f0; margin: 0; padding: 24px; }
    .container { max-width: 1150px; margin: 0 auto; }
    header { display: flex; justify-content: space-between; align-items: center; border-bottom: 1px solid #334155; padding-bottom: 16px; margin-bottom: 24px; gap: 12px; flex-wrap: wrap; }
    h1 { margin: 0; font-size: 1.4rem; color: #f8fafc; }
    .header-actions { display: flex; gap: 10px; align-items: center; }
    .badge-notice { background: #1e293b; border: 1px solid #475569; padding: 6px 12px; border-radius: 6px; font-size: 0.8rem; color: #94a3b8; }
    .export-link { background: #334155; color: #f8fafc; text-decoration: none; padding: 7px 13px; border-radius: 6px; font-size: 0.82rem; font-weight: 600; border: 1px solid #475569; }
    .panel { background: #1e293b; padding: 20px; border-radius: 10px; border: 1px solid #334155; margin-bottom: 24px; display: grid; gap: 14px; }
    .row { display: flex; gap: 14px; align-items: center; flex-wrap: wrap; }
    input[type="text"], select { background: #0f172a; border: 1px solid #475569; color: #f8fafc; padding: 9px 12px; border-radius: 6px; }
    input[type="text"] { flex: 1; min-width: 260px; }
    label { font-size: 0.82rem; color: #cbd5e1; display: flex; align-items: center; gap: 6px; }
    button { background: #2563eb; color: white; border: none; padding: 10px 18px; border-radius: 6px; font-weight: 600; cursor: pointer; }
    button:disabled { background: #475569; cursor: not-allowed; }
    .ack-btn { background: #0f766e; padding: 5px 10px; font-size: 0.78rem; margin-top: 10px; }
    .ack-done { color: #34d399; font-size: 0.78rem; font-weight: 600; margin-top: 10px; display: inline-block; }
    .grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(330px, 1fr)); gap: 18px; }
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
        <h1>VAJRA Engine 2 — Hybrid Vision Router Console</h1>
        <div class="meta">Tier-1 Fast YOLOv11n (~80ms) + Tier-2 Zero-Shot OWLv2 (~9.5s)</div>
      </div>
      <div class="header-actions">
        <a class="export-link" href="/api/export/csv">↓ Export Shift CSV</a>
        <div class="badge-notice">Human-in-the-Loop Decision Support</div>
      </div>
    </header>

    <div class="panel">
      <div class="row">
        <input type="file" id="fileInput" accept="image/*" />
        <select id="routeMode">
          <option value="AUTO_HYBRID">Route: Auto Hybrid (YOLOv11n + OWLv2)</option>
          <option value="FAST_ONLY">Route: Fast Triage Only (YOLOv11n ~80ms)</option>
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
        <span id="statusText" class="meta"></span>
      </div>
    </div>

    <div id="eventsGrid" class="grid"></div>
  </div>

  <script>
    async function ackEvent(id) {
      await fetch(`/api/events/${id}/ack`, { method: 'POST' });
      await loadEvents();
    }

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
            ${ev.prompts_used ? `<div class="meta">Queries: ${ev.prompts_used}</div>` : ''}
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

    async function uploadMedia() {
      const input = document.getElementById('fileInput');
      if (!input.files.length) return;
      const btn = document.getElementById('analyzeBtn');
      const status = document.getElementById('statusText');
      btn.disabled = true;
      status.textContent = 'Routing frame...';

      const formData = new FormData();
      formData.append('file', input.files[0]);
      formData.append('route_mode', document.getElementById('routeMode').value);
      formData.append('prompts', document.getElementById('promptsInput').value);
      formData.append('score_threshold', document.getElementById('confSlider').value);
      formData.append('nms_iou_threshold', document.getElementById('nmsSlider').value);

      try {
        const res = await fetch('/api/analyze', { method: 'POST', body: formData });
        if (!res.ok) throw new Error('Scan failed');
        const data = await res.json();
        status.textContent = `Complete via ${data.route_taken} (${data.inference_latency_ms} ms)`;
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
