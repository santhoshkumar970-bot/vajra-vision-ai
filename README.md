# VAJRA Vision AI Engine (Engine 2)

Deterministic OpenCV preprocessing, Vision Routing, and zero-shot OWLv2 scene analysis pipeline for disaster-response decision support.

## Progress Log
- **Day 1:** Workspace initialization and system architecture specification (docs/day1_architecture.md).
- **Day 2:** Isolated Python virtual environment and deterministic OpenCV preprocessing pipeline (src/day2_preprocess.py).
- **Day 3:** CPU-optimized zero-shot disaster detector (src/day3_owlv2_detector.py) powered by google/owlv2-base-patch16.
- **Day 4:** Production zero-shot engine (src/day4_vajra_engine.py) with class-aware NMS deduplication, cached text tokens, and offline SQLite incident persistence.
- **Day 5:** Offline responder vision console & FastAPI inference service (src/day5_dashboard_api.py) backed by SQLite telemetry.
- **Day 6:** Dynamic zero-shot prompt caching, UI confidence/NMS threshold tuning, scene-gated video keyframe processing, and responder alert acknowledgement (src/day6_stream_engine.py).
- **Day 7:** CPU FP32 vs. Dynamic INT8 quantization benchmark (src/day7_benchmark.py, docs/benchmark_report.md) and responder shift CSV exporter (src/day7_shift_export.py).
- **Day 8:** Two-tier hybrid Vision Router (src/day8_hybrid_router.py) combining fast CPU YOLOv11n screening with zero-shot OWLv2 escalation and one-click shift CSV export.
- **Day 9:** Autonomous background watch-folder ingestion daemon (data/incoming_feed/), live KPI telemetry API (/api/metrics), and auto-refreshing responder console (src/day9_watcher_telemetry.py).
- **Day 10:** Offline pytest integration suite (	ests/test_vajra_pipeline.py) and final technical handoff report (docs/final_report.md).
- **Day 11:** Motion-gated live camera/RTSP/video stream feeder with queue backpressure (src/day11_live_feeder.py) and one-click field launcher (launch_vajra.ps1).
- **Day 12:** Pluggable custom hazard Tier-1 fast routing (models/yolo11n_fire_smoke.onnx), SQLite WAL mode, 24h processed-feed retention cleanup, and tactical UI hazard presets (src/day12_production_router.py).
- **Day 13:** Spatial sector inference/tagging, RFC 7946 GeoJSON incident export (/api/export/geojson), and sector-filtered GIS triage console (src/day13_spatial_command.py).
- **Day 14:** Offline-bundled Leaflet.js tactical incident map with severity markers, click-to-acknowledge popups, and local vendor assets (src/day14_tactical_map.py).
- **Day 15:** Multi-node cross-engine ingestion bridge (POST /api/ingest/node, GET /api/nodes) and zero-ML sender client (src/day15_intern1_node_client.py) for Intern 1 + Intern 2 integration.
- **Day 16:** Live multi-node fleet telemetry bar with ONLINE/STALE heartbeats (src/day16_fleet_command.py) and zero-ML continuous folder sync daemon (src/day16_intern1_daemon.py) for Intern 1.
- **Day 17:** SQLite-persisted edge node registry (edge_nodes) and automated Markdown command shift briefing generator (GET /api/report/briefing, src/day17_command_briefing.py).
- **Day 18:** Pre-shared X-VAJRA-Key LAN authentication for upstream node ingestion/control, SQLite operational udit_log, and authenticated Intern 1 sync daemon (src/day18_secure_command.py, src/day18_intern1_daemon.py).
- **Day 19:** Self-contained offline evidence pack export (GET /api/export/bundle.zip bundling CSV, GeoJSON, Markdown briefing, audit trail, and annotated frames) and fault-tolerant store-and-forward sync daemon (src/day19_resilient_bundle.py, src/day19_intern1_daemon.py).
- **Day 20 (13.0.0):** Automated system readiness & CPU benchmark CLI (src/day20_system_readiness.py) and static showcase website (docs/index.html) for GitHub Pages / Netlify hosting.
