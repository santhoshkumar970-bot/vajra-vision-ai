import asyncio
import cv2
import json
import shutil
import sqlite3
import sys
import time
import torch
from datetime import datetime, timezone
from pathlib import Path
from PIL import Image
from torchvision.ops import batched_nms
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

sys.path.insert(0, str(Path(__file__).resolve().parent))
from day2_preprocess import (
    assess_frame_quality,
    enhance_low_visibility,
    resize_with_aspect_ratio,
)
from day4_vajra_engine import (
    DEFAULT_HAZARD_PROMPTS,
    HIGH_SEVERITY_LABELS,
    MODEL_ID,
    VajraProductionEngine,
)

DB_PATH = Path("outputs/vajra_alerts.db")
UPLOAD_DIR = Path("data/uploads")
OUTPUT_DIR = Path("outputs")

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def upgrade_db_schema(db_path: Path = DB_PATH) -> None:
    """Safely add Day 6 operator acknowledgement & prompt columns if missing."""
    with sqlite3.connect(db_path) as conn:
        cols = {row[1] for row in conn.execute("PRAGMA table_info(frame_events)").fetchall()}
        if "acknowledged" not in cols:
            conn.execute("ALTER TABLE frame_events ADD COLUMN acknowledged INTEGER NOT NULL DEFAULT 0")
        if "prompts_used" not in cols:
            conn.execute("ALTER TABLE frame_events ADD COLUMN prompts_used TEXT DEFAULT ''")
        conn.commit()


class VajraStreamEngine(VajraProductionEngine):
    """Day 6 Engine: Dynamic zero-shot prompts, token LRU cache, and scene-gated video processing."""

    def __init__(self, model_id: str = MODEL_ID, db_path: str = str(DB_PATH)):
        super().__init__(model_id=model_id, db_path=db_path)
        upgrade_db_schema(Path(db_path))
        self._prompt_cache: dict[tuple[str, ...], dict] = {
            tuple(self.prompts): self.cached_text_inputs
        }

    def _get_text_inputs(self, prompts: list[str]) -> dict:
        key = tuple(prompts)
        if key not in self._prompt_cache:
            if len(self._prompt_cache) >= 16:
                self._prompt_cache.pop(next(iter(self._prompt_cache)))
            self._prompt_cache[key] = self.processor(text=[prompts], return_tensors="pt")
        return self._prompt_cache[key]

    def process_frame_custom(
        self,
        image_path: str,
        prompts: list[str] | None = None,
        score_threshold: float = 0.24,
        nms_iou_threshold: float = 0.35,
        output_dir: str = str(OUTPUT_DIR),
    ) -> dict:
        active_prompts = [p.strip() for p in (prompts or self.prompts) if p.strip()]
        if not active_prompts:
            active_prompts = self.prompts

        t_start = time.perf_counter()
        path = Path(image_path)
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)

        raw_bgr = cv2.imread(str(path))
        if raw_bgr is None:
            raise FileNotFoundError(f"Could not load image at: {path}")

        resized_bgr = resize_with_aspect_ratio(raw_bgr, max_dim=1024)
        gray = cv2.cvtColor(resized_bgr, cv2.COLOR_BGR2GRAY)
        quality = assess_frame_quality(gray)

        if quality["is_blurry"]:
            payload = {
                "status": "SKIPPED_BLURRY",
                "source_file": path.name,
                "quality_gate": quality,
                "detections": [],
                "prompts_used": active_prompts,
            }
            payload["event_id"] = self.store.log_event(payload)
            return payload

        enhanced_bgr = enhance_low_visibility(resized_bgr)
        rgb_array = cv2.cvtColor(enhanced_bgr, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(rgb_array)
        orig_h, orig_w = rgb_array.shape[:2]

        t_inf = time.perf_counter()
        text_inputs = self._get_text_inputs(active_prompts)
        image_inputs = self.processor(images=pil_image, return_tensors="pt")
        model_inputs = {**text_inputs, **image_inputs}

        with torch.no_grad():
            outputs = self.model(**model_inputs)

        target_sizes = torch.tensor([[orig_h, orig_w]])
        raw_results = self.processor.post_process_grounded_object_detection(
            outputs=outputs,
            target_sizes=target_sizes,
            threshold=score_threshold,
            text_labels=[active_prompts],
        )[0]
        inference_ms = round((time.perf_counter() - t_inf) * 1000, 2)

        boxes = raw_results["boxes"]
        scores = raw_results["scores"]
        labels = raw_results["text_labels"]

        detections = []
        annotated_bgr = enhanced_bgr.copy()

        if len(boxes) > 0:
            label_to_id = {name: idx for idx, name in enumerate(active_prompts)}
            class_ids = torch.tensor([label_to_id[lbl] for lbl in labels])
            keep_indices = batched_nms(boxes, scores, class_ids, nms_iou_threshold)

            for idx in keep_indices.tolist():
                x1, y1, x2, y2 = [round(float(c), 1) for c in boxes[idx].tolist()]
                conf = round(float(scores[idx].item()), 3)
                label = labels[idx]

                detections.append(
                    {
                        "label": label,
                        "confidence": conf,
                        "bbox_xyxy": [x1, y1, x2, y2],
                    }
                )

                is_crit = label in HIGH_SEVERITY_LABELS or label not in DEFAULT_HAZARD_PROMPTS
                color = (0, 69, 255) if is_crit else (255, 180, 0)
                pt1, pt2 = (int(x1), int(y1)), (int(x2), int(y2))
                cv2.rectangle(annotated_bgr, pt1, pt2, color, 2)
                cv2.putText(
                    annotated_bgr,
                    f"{label}: {conf:.2f}",
                    (pt1[0], max(pt1[1] - 8, 15)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    color,
                    2,
                )

        annotated_file = out_path / f"day4_{path.stem}_annotated.jpg"
        cv2.imwrite(str(annotated_file), annotated_bgr)

        payload = {
            "status": "ANALYZED",
            "model": MODEL_ID,
            "source_file": path.name,
            "frame_dimensions": [orig_h, orig_w],
            "quality_gate": quality,
            "raw_proposals": len(boxes),
            "deduplicated_detections": len(detections),
            "inference_latency_ms": inference_ms,
            "total_pipeline_ms": round((time.perf_counter() - t_start) * 1000, 2),
            "prompts_used": active_prompts,
            "detections": detections,
        }
        event_id = self.store.log_event(payload)
        payload["event_id"] = event_id

        with sqlite3.connect(self.store.db_path) as conn:
            conn.execute(
                "UPDATE frame_events SET prompts_used = ? WHERE id = ?",
                (", ".join(active_prompts), event_id),
            )
            conn.commit()

        return payload

    def process_video(
        self,
        video_path: str,
        sample_interval_sec: float = 2.0,
        scene_diff_threshold: float = 8.0,
        max_sampled_frames: int = 5,
        prompts: list[str] | None = None,
        score_threshold: float = 0.24,
        nms_iou_threshold: float = 0.35,
    ) -> dict:
        """Extract keyframes at fixed intervals, skip static scenes, and run OWLv2."""
        vpath = Path(video_path)
        cap = cv2.VideoCapture(str(vpath))
        if not cap.isOpened():
            raise FileNotFoundError(f"Could not open video stream: {vpath}")

        native_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        frame_step = max(int(round(native_fps * sample_interval_sec)), 1)

        prev_gray = None
        frame_idx = 0
        sampled = 0
        skipped_static = 0
        results = []

        while sampled < max_sampled_frames:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx % frame_step == 0:
                small_gray = cv2.cvtColor(
                    cv2.resize(frame, (160, 120)), cv2.COLOR_BGR2GRAY
                )
                if prev_gray is not None:
                    diff = float(cv2.absdiff(prev_gray, small_gray).mean())
                    if diff < scene_diff_threshold:
                        skipped_static += 1
                        frame_idx += 1
                        continue

                prev_gray = small_gray
                ts_sec = round(frame_idx / native_fps, 1)
                frame_file = UPLOAD_DIR / f"{vpath.stem}_t{ts_sec}s.jpg"
                cv2.imwrite(str(frame_file), frame)

                res = self.process_frame_custom(
                    str(frame_file),
                    prompts=prompts,
                    score_threshold=score_threshold,
                    nms_iou_threshold=nms_iou_threshold,
                )
                res["video_timestamp_sec"] = ts_sec
                results.append(res)
                sampled += 1

            frame_idx += 1

        cap.release()
        return {
            "video_file": vpath.name,
            "frames_analyzed": sampled,
            "frames_skipped_static": skipped_static,
            "keyframes": results,
        }


app = FastAPI(title="VAJRA Engine 2 — Responder Vision Console v2", version="2.0.0")
app.mount("/outputs", StaticFiles(directory=str(OUTPUT_DIR)), name="outputs")
engine = VajraStreamEngine(db_path=str(DB_PATH)) if __name__ == "__main__" else None


@app.get("/healthz")
def healthz():
    return {"status": "ok", "engine": "VajraStreamEngine-v2", "db_exists": DB_PATH.exists()}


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
        cur = conn.execute(
            "UPDATE frame_events SET acknowledged = 1 WHERE id = ?", (event_id,)
        )
        conn.commit()
        if cur.rowcount == 0:
            raise HTTPException(status_code=404, detail="Event not found")
    return {"status": "acknowledged", "event_id": event_id}


@app.post("/api/analyze")
async def analyze_media(
    file: UploadFile = File(...),
    prompts: str = Form("fire flames, thick smoke, flood water, collapsed debris, person, vehicle"),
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
    is_video = dest_path.suffix.lower() in {".mp4", ".avi", ".mov", ".mkv"}

    if is_video:
        return await asyncio.to_thread(
            engine.process_video,
            str(dest_path),
            2.0,
            8.0,
            5,
            prompt_list,
            score_threshold,
            nms_iou_threshold,
        )

    payload = await asyncio.to_thread(
        engine.process_frame_custom,
        str(dest_path),
        prompt_list,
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
  <title>VAJRA Engine 2 — Responder Console v2</title>
  <style>
    body { font-family: system-ui, -apple-system, sans-serif; background: #0f172a; color: #e2e8f0; margin: 0; padding: 24px; }
    .container { max-width: 1150px; margin: 0 auto; }
    header { display: flex; justify-content: space-between; align-items: center; border-bottom: 1px solid #334155; padding-bottom: 16px; margin-bottom: 24px; }
    h1 { margin: 0; font-size: 1.4rem; color: #f8fafc; }
    .badge-notice { background: #1e293b; border: 1px solid #475569; padding: 6px 12px; border-radius: 6px; font-size: 0.8rem; color: #94a3b8; }
    .panel { background: #1e293b; padding: 20px; border-radius: 10px; border: 1px solid #334155; margin-bottom: 24px; display: grid; gap: 14px; }
    .row { display: flex; gap: 14px; align-items: center; flex-wrap: wrap; }
    input[type="text"] { flex: 1; min-width: 280px; background: #0f172a; border: 1px solid #475569; color: #f8fafc; padding: 9px 12px; border-radius: 6px; }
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
        <h1>VAJRA Engine 2 — Disaster Scene & Stream Console</h1>
        <div class="meta">Zero-Shot Prompts • Scene-Gated Video • Human-in-the-Loop Triage</div>
      </div>
      <div class="badge-notice">Human-in-the-Loop Decision Support Only</div>
    </header>

    <div class="panel">
      <div class="row">
        <input type="file" id="fileInput" accept="image/*,video/*" />
        <input type="text" id="promptsInput" value="fire flames, thick smoke, flood water, collapsed debris, person, vehicle" />
      </div>
      <div class="row">
        <label>Confidence ≥ <span id="confVal">0.24</span>
          <input type="range" id="confSlider" min="0.10" max="0.60" step="0.02" value="0.24" oninput="confVal.textContent=this.value" />
        </label>
        <label>NMS IoU ≤ <span id="nmsVal">0.35</span>
          <input type="range" id="nmsSlider" min="0.15" max="0.75" step="0.05" value="0.35" oninput="nmsVal.textContent=this.value" />
        </label>
        <button id="analyzeBtn" onclick="uploadMedia()">Scan Image / Video</button>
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
      status.textContent = 'Running CPU inference...';

      const formData = new FormData();
      formData.append('file', input.files[0]);
      formData.append('prompts', document.getElementById('promptsInput').value);
      formData.append('score_threshold', document.getElementById('confSlider').value);
      formData.append('nms_iou_threshold', document.getElementById('nmsSlider').value);

      try {
        const res = await fetch('/api/analyze', { method: 'POST', body: formData });
        if (!res.ok) throw new Error('Scan failed');
        const data = await res.json();
        status.textContent = data.video_file
          ? `Video complete: ${data.frames_analyzed} keyframes analyzed, ${data.frames_skipped_static} static frames skipped.`
          : 'Scan complete.';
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
