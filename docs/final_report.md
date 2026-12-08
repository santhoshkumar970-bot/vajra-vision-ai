# VAJRA Engine 2 — Offline Disaster Scene Assessment Pipeline
**Technical Handoff & Engineering Summary (Days 1–10)**

## 1. Executive Summary
VAJRA Engine 2 is an offline-first, CPU-optimized computer vision pipeline built for disaster scene triage and responder decision support on constrained field workstations (**Intel Core i5-7300U**, **7.88 GB RAM**, no discrete GPU). Across a 10-day sprint, the system evolved from an architectural specification into a two-tier hybrid vision router (`YOLOv11n` + `OWLv2`) backed by SQLite incident persistence, an autonomous watch-folder daemon, and a live responder telemetry console.

## 2. System Architecture & Evolution

| Phase | Module | Key Engineering Deliverable |
| :--- | :--- | :--- |
| **Day 1** | `docs/day1_architecture.md` | 5-stage offline pipeline spec (`Image → OpenCV → Router → OWLv2 → JSON/UI`) & human-in-the-loop safety boundaries. |
| **Day 2** | `src/day2_preprocess.py` | Aspect-ratio resizing, Laplacian variance blur gate, and CIELAB L-channel CLAHE low-visibility enhancement. |
| **Day 3** | `src/day3_owlv2_detector.py` | Zero-shot `google/owlv2-base-patch16` CPU baseline pinned to 4 logical threads. |
| **Day 4** | `src/day4_vajra_engine.py` | Class-aware `batched_nms` deduplication, cached text tokens, and offline SQLite (`vajra_alerts.db`) persistence. |
| **Day 5** | `src/day5_dashboard_api.py` | FastAPI responder web console with non-blocking `asyncio.to_thread` CPU inference. |
| **Day 6** | `src/day6_stream_engine.py` | Dynamic zero-shot query caching, live confidence/NMS sliders, scene-gated video keyframes, and alert acknowledgement. |
| **Day 7** | `src/day7_benchmark.py`<br>`src/day7_shift_export.py` | Automated FP32 vs. Dynamic INT8 quantization benchmark (`docs/benchmark_report.md`) and shift CSV export. |
| **Day 8** | `src/day8_hybrid_router.py` | Two-tier Hybrid Vision Router pairing `YOLOv11n` (`~80ms` fast screening) with `OWLv2` (`~9.5s` deep disaster analysis). |
| **Day 9** | `src/day9_watcher_telemetry.py` | Autonomous background watch-folder daemon (`data/incoming_feed/`) and live KPI telemetry console (`/api/metrics`). |
| **Day 10** | `tests/test_vajra_pipeline.py` | Offline `pytest` integration suite validating preprocessing, SQLite ledger integrity, and CSV shift reporting. |

## 3. CPU Optimization & Quantization Findings
- **Token Caching & Thread Pinning:** Pre-encoding CLIP/OWLv2 hazard prompts once at initialization and pinning PyTorch to 4 threads cut per-frame inference latency from **~17.9 s** (Day 3 cold baseline) down to **~9.5–9.7 s** in FP32.
- **FP32 vs. Dynamic INT8 Tradeoff (`docs/benchmark_report.md`):** Dynamic `qint8` quantization of all `nn.Linear` layers reduced latency by ~12–15% (`8.2–8.6 s`), but degraded zero-shot vision-text cosine-similarity projections enough to drop recall to zero at the `0.24` confidence threshold. **FP32 with cached text tokens** was retained for Tier-2 disaster detection, while **YOLOv11n** handles sub-100ms Tier-1 object triage.

## 4. Operational Runbook
```powershell
# Activate virtual environment
.\.venv\Scripts\Activate.ps1

# Launch the full v4 Autonomous Feed Watcher & Hybrid Router Console
python src\day9_watcher_telemetry.py

# Run offline verification tests
pytest -v
