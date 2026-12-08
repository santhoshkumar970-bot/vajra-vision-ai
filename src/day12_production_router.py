import asyncio
import json
import os
import shutil
import sqlite3
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path
import cv2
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
from day4_vajra_engine import DEFAULT_HAZARD_PROMPTS
from day6_stream_engine import DB_PATH, OUTPUT_DIR, UPLOAD_DIR, VajraStreamEngine
from day7_shift_export import CSV_OUT, export_shift_csv

CUSTOM_ONNX_PATH = Path(os.getenv("VAJRA_FAST_MODEL", "models/yolo11n_fire_smoke.onnx"))
FALLBACK_YOLO_WEIGHTS = "yolo11n.pt"
INCOMING_DIR = Path("data/incoming_feed")
PROCESSED_DIR = Path("data/processed_feed")
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

COCO_RESPONDER_CLASSES = {0: "person", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck", 8: "boat"}
CUSTOM_FIRE_SMOKE_ALIASES = {
    "fire": "fire flames",
    "flame": "fire flames",
    "fire flames": "fire flames",
    "smoke": "thick smoke",
    "thick smoke": "thick smoke",
}

INCOMING_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


def enable_sqlite_wal(db_path: Path) -> None:
    if not db_path.exists():
        return
    with sqlite3.connect(db_path) as conn:
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")


def purge_old_processed_files(processed_dir: Path = PROCESSED_DIR, max_age_hours: float = 24.0) -> int:
    """Remove archived feed frames older than max_age_hours to bound disk usage."""
    if not processed_dir.exists():
        return 0
    cutoff = time.time() - (max_age_hours * 3600.0)
    removed = 0
    for f in processed_dir.iterdir():
        if f.is_file() and f.stat().st_mtime < cutoff:
            f.unlink(missing_ok=True)
            removed += 1
    return removed


class VajraProductionRouterEngine(VajraStreamEngine):
    """
    Day 12 Engine:
      - Automatically uses custom ONNX fire/smoke model (models/yolo11n_fire_smoke.onnx) if available,
        or falls back to generic COCO yolo11n.pt.
      - Enables SQLite WAL mode for concurrent watch-folder writes and UI reads.
    """

    def __init__(self, db_path: str = str(DB_PATH)):
        super().__init__(db_path=db_path)
        enable_sqlite_wal(Path(db_path))

        if CUSTOM_ONNX_PATH.exists():
            self.fast_model_path = str(CUSTOM_ONNX_PATH)
            self.is_custom_hazard_yolo = True
            print(f"[VAJRA Router] Loaded Custom ONNX Hazard Model: {self.fast_model_path}")
            self.fast_detector = YOLO(self.fast_model_path, task="detect")
        else:
            self.fast_model_path = FALLBACK_YOLO_WEIGHTS
            self.is_custom_hazard_yolo = False
            print(f"[VAJRA Router] Custom ONNX not found at {CUSTOM_ONNX_PATH}; using {FALLBACK_YOLO_WEIGHTS}")
            self.fast_detector = YOLO(FALLBACK_YOLO_WEIGHTS)

    def _run_fast_tier(self, bgr_img, conf_thresh: float = 0.30) -> tuple[list[dict], float]:
        t0 = time.perf_counter()
        if self.is_custom_hazard_yolo:
            results = self.fast_detector.predict(source=bgr_img, conf=conf_thresh, verbose=False)[0]
        else:
            results = self.fast_detector.predict(
                source=bgr_img,
                classes=list(COCO_RESPONDER_CLASSES.keys()),
                conf=conf_thresh,
                verbose=False,
            )[0]
        fast_ms = round((time.perf_counter() - t0) * 1000, 2)

        fast_dets = []
        names_map = results.names or {}
        for box in results.boxes:
            cls_id = int(box.cls.item())
            raw_name = str(names_map.get(cls_id, COCO_RESPONDER_CLASSES.get(cls_id, f"class_{cls_id}"))).lower()
            if self.is_custom_hazard_yolo:
                canonical = CUSTOM_FIRE_SMOKE_ALIASES.get(raw_name, raw_name)
                label = f"{canonical} [fast-onnx]"
                tier = "FAST_ONNX_HAZARD"
            else:
                label = f"{COCO_RESPONDER_CLASSES.get(cls_id, raw_name)} [fast-yolo]"
                tier = "FAST_YOLO"

            x1, y1, x2, y2 = [round(float(c), 1) for c in box.xyxy[0].tolist()]
            fast_dets.append(
                {
                    "label": label,
                    "confidence": round(float(box.conf.item()), 3),
                    "bbox_xyxy": [x1, y1, x2, y2],
                    "tier": tier,
                }
            )
        return fast_dets, fast_ms

    def _needs_owlv2_escalation(self, active_prompts: list[str], route_mode: str) -> bool:
        if route_mode == "FAST_ONLY":
            return False
        if route_mode == "DEEP_OWLV2":
            return True

        # AUTO_HYBRID: check if any requested prompt goes beyond what Tier-1 handles natively
        fast_covered = {"person", "vehicle", "car", "truck"}
        if self.is_custom_hazard_yolo:
            fast_covered.update({"fire", "flame", "fire flames", "smoke", "thick smoke"})

        uncovered = [q for q in active_prompts if q.lower() not in fast_covered]
        return len(uncovered) > 0

    def route_and_analyze(
        self,
        image_path: str,
        prompts: list[str] | None = None,
        route_mode: str = "AUTO_HYBRID",
        score_threshold: float = 0.24,
        nms_iou_threshold: float = 0.35,
    ) -> dict:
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
            fast_dets, fast_ms = self._run_fast_tier(enhanced_bgr)

        if not self._needs_owlv2_escalation(active_prompts, route_mode):
            annotated_bgr = enhanced_bgr.copy()
            for d in fast_dets:
                x1, y1, x2, y2 = [int(v) for v in d["bbox_xyxy"]]
                color = (0, 69, 255) if self.is_custom_hazard_yolo else (255, 190, 0)
                cv2.rectangle(annotated_bgr, (x1, y1), (x2, y2), color, 2)
                cv2.putText(
                    annotated_bgr,
                    f"{d['label']}: {d['confidence']:.2f}",
                    (x1, max(y1 - 8, 15)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    color,
                    2,
                )

            annotated_file = OUTPUT_DIR / f"day4_{path.stem}_annotated.jpg"
            cv2.imwrite(str(annotated_file), annotated_bgr)

            tier_tag = "FAST_ONNX_FIRE_SMOKE" if self.is_custom_hazard_yolo else "FAST_YOLOV11_ONLY"
            payload = {
                "status": "ANALYZED",
                "route_taken": tier_tag,
                "source_file": path.name,
                "quality_gate": quality,
                "fast_yolo_ms": fast_ms,
                "owlv2_ms": 0.0,
                "inference_latency_ms": fast_ms,
                "total_pipeline_ms": round((time.perf_counter() - t_start) * 1000, 2),
                "prompts_used": active_prompts,
                "detections": fast_dets,
            }
            event_id = self.store.log_event(payload)
            payload["event_id"] = event_id
            with sqlite3.connect(self.store.db_path) as conn:
                conn.execute(
                    "UPDATE frame_events SET prompts_used = ? WHERE id = ?",
                    (f"{tier_tag}: {', '.join(active_prompts)}", event_id),
                )
                conn.commit()
            return payload

        deep_payload = self.process_frame_custom(
            str(path),
            prompts=active_prompts,
            score_threshold=score_threshold,
            nms_iou_threshold=nms_iou_threshold,
        )
        annotated_file = OUTPUT_DIR / f"day4_{path.stem}_annotated.jpg"
        annotated_bgr = cv2.imread(str(annotated_file))
        for d in fast_dets:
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
        deep_payload["route_taken"] = f"HYBRID_FAST({fast_ms}ms)+OWLV2({deep_payload['inference_latency_ms']}ms)"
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


router_engine = VajraProductionRouterEngine(db_path=str(DB_PATH)) if __name__ == "__main__" else None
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
            payload = active_engine.route_and_analyze(
                str(img_path),
                prompts=DEFAULT_HAZARD_PROMPTS,
                route_mode="AUTO_HYBRID",
            )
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
    purge_old_processed_files(PROCESSED_DIR, max_age_hours=24.0)
    task = asyncio.create_task(folder_watcher_loop())
    yield
    task.cancel()


app = FastAPI(
    title="VAJRA Engine 2 — Production Command Console v5",
    version="5.0.0",
    lifespan=lifespan,
)
app.mount("/outputs", StaticFiles(directory=str(OUTPUT_DIR)), name="outputs")


@app.get("/healthz")
def healthz():
    return {
        "status": "ok",
        "engine": "VajraProductionRouter-v5",
        "fast_model": router_engine.fast_model_path if router_engine else "uninitialized",
        "custom_onnx_active": router_engine.is_custom_hazard_yolo if router_engine else False,
        "watcher": watcher_state,
    }


@app.get("/api/metrics")
def get_metrics():
    if not DB_PATH.exists():
        return {"total_events": 0, "critical_unacked": 0, "avg_latency_ms": 0.0, "watcher": watcher_state}

    with sqlite3.connect(DB_PATH, check_same_thread=False) as conn:
        row = conn.execute(
            """
            SELECT
                COUNT(*) AS total_events,
                SUM(CASE WHEN max_severity = 'CRITICAL' THEN 1 ELSE 0 END) AS critical_total,
                SUM(CASE WHEN max_severity = 'CRITICAL' AND COALESCE(acknowledged, 0) = 0 THEN 1 ELSE 0 END) AS critical_unacked,
                ROUND(AVG(CASE WHEN inference_ms > 0 THEN inference_ms END), 1) AS avg_latency_ms
            FROM frame_events
            """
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
  <title>VAJRA Engine 2 — Production Command Console v5</title>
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
        <h1>VAJRA Engine 2 — Production Command Console v5</h1>
        <div class="meta" id="tierBanner">Tier-1 Fast Model: loading... • SQLite WAL + Retention Active</div>
      </div>
      <div class="header-actions">
        <button class="sec" id="watchToggleBtn" onclick="toggleWatcher()">Watcher: ON</button>
        <button class="sec" onclick="scanNow()">Flush Feed Now</button>
        <button class="sec" onclick="cleanupFeed()">Purge &gt;24h Feed</button>
        <a class="export-link" href="/api/export/csv">↓ Export Shift CSV</a>
      </div>
    </header>

    <div class="kpi-grid">
      <div class="kpi"><div class="kpi-label">Total Frames Analyzed</div><div class="kpi-val" id="kpiTotal">0</div></div>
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

    async function cleanupFeed() {
      const res = await fetch('/api/maintenance/cleanup', { method: 'POST' });
      const data = await res.json();
      document.getElementById('statusText').textContent = `Purged ${data.removed_files} archived frame(s) > 24h.`;
    }

    async function loadMetrics() {
      const res = await fetch('/api/metrics');
      const m = await res.json();
      document.getElementById('kpiTotal').textContent = m.total_events;
      document.getElementById('kpiCrit').textContent = m.critical_unacked;
      document.getElementById('kpiLat').textContent = `${m.avg_latency_ms} ms`;
      document.getElementById('kpiFeed').textContent = `${m.queued_in_feed} / ${m.watcher.processed_count}`;
      document.getElementById('watchToggleBtn').textContent = `Watcher: ${m.watcher.enabled ? 'ON' : 'OFF'}`;
      const modeBadge = m.custom_onnx_active ? 'Custom Fire/Smoke ONNX (<120ms)' : 'Standard COCO YOLOv11n';
      document.getElementById('tierBanner').textContent = `Tier-1 Fast Model: ${m.fast_model} (${modeBadge}) • SQLite WAL Active`;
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
      formData.append('route_mode', document.getElementById('routeMode').value);
      formData.append('prompts', document.getElementById('promptsInput').value);
      formData.append('score_threshold', document.getElementById('confSlider').value);
      formData.append('nms_iou_threshold', document.getElementById('nmsSlider').value);

      try {
        const res = await fetch('/api/analyze', { method: 'POST', body: formData });
        if (!res.ok) throw new Error('Scan failed');
        const data = await res.json();
        status.textContent = `Complete via ${data.route_taken} (${data.inference_latency_ms} ms)`;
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
