# VAJRA Vision AI Engine — Intern 2 (Day 1 Architecture & Scope)

## 1. Hardware Baseline (Intern 2 Workstation)
- **OS:** Windows 11
- **CPU:** Intel(R) Core(TM) i5-7300U @ 2.60GHz (2 Cores / 4 Logical Processors)
- **RAM:** 7.88 GB usable

## 2. Module Scope & Architecture
- **Role:** Open-vocabulary disaster scene & structural hazard exploration (Engine 2).
- **Pipeline:** Input Image -> OpenCV Preprocessing (Resize/RGB) -> Vision Router -> OWLv2 (Text-Prompt Detection) -> Structured JSON -> SQLite + Dashboard.
- **Initial Prompts:** rubble, debris, damaged structure, blocked exit, fallen power line, flooded road.
- **CPU Strategy:** Benchmark google/owlv2-base-patch16 at batch size 1 on still images (Days 4–5). Evaluate lighter alternatives in Week 2 if latency/RAM exceeds practical limits on dual-core CPU.

## 3. Strict Safety & Scope Boundaries
- **Out of Scope:** ESP32 hardware, LoRa communications, 1D-CNN vital-signal model, mandatory real-time video.
- **Safety Notice:** Visual detections serve strictly as responder decision support. This module cannot confirm unconscious survivors beneath rubble or declare any area safe.
