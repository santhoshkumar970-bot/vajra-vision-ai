# VAJRA Engine 2 — CPU Inference Benchmark Report (Day 7)

- **Generated (UTC):** 2026-12-08 05:54:27
- **Model:** `google/owlv2-base-patch16`
- **Hardware:** `Intel64 Family 6 Model 142 Stepping 9, GenuineIntel` | PyTorch `2.15.0+cpu` (Threads: `4`)
- **Process RSS Memory:** Start `359.6 MB` → FP32 `978.5 MB` → Dynamic INT8 `1179.3 MB`
- **Load / Quantize Time:** FP32 Load `1.64s` | INT8 Quantization `2.6s`

## Latency & Detection Comparison

| Image | FP32 Latency (ms) | INT8 Latency (ms) | Speedup | FP32 Detections | INT8 Detections |
| :--- | ---: | ---: | ---: | :--- | :--- |
| `realfire` | 9692.46 | 8236.28 | **1.18x** | thick smoke (0.472), fire flames (0.469), thick smoke (0.314) | None |
| `realflood.jpg` | 9528.06 | 8605.57 | **1.11x** | flood water (0.3) | None |
