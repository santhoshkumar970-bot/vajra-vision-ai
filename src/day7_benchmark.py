import gc
import json
import os
import platform
import psutil
import sys
import time
import torch
from datetime import datetime, timezone
from pathlib import Path
from PIL import Image
from torchvision.ops import batched_nms
from transformers import Owlv2ForObjectDetection, Owlv2Processor

sys.path.insert(0, str(Path(__file__).resolve().parent))
from day2_preprocess import enhance_low_visibility, resize_with_aspect_ratio
from day4_vajra_engine import DEFAULT_HAZARD_PROMPTS, MODEL_ID
import cv2

torch.set_num_threads(4)


def get_rss_mb() -> float:
    proc = psutil.Process(os.getpid())
    return round(proc.memory_info().rss / (1024 * 1024), 1)


def prepare_pil(image_path: Path) -> tuple[Image.Image, tuple[int, int]]:
    bgr = cv2.imread(str(image_path))
    if bgr is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")
    resized = resize_with_aspect_ratio(bgr, max_dim=1024)
    enhanced = enhance_low_visibility(resized)
    rgb = cv2.cvtColor(enhanced, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    return Image.fromarray(rgb), (h, w)


def run_single_pass(
    model: torch.nn.Module,
    processor: Owlv2Processor,
    pil_img: Image.Image,
    orig_hw: tuple[int, int],
    text_inputs: dict,
    prompts: list[str],
    score_threshold: float = 0.24,
    nms_iou: float = 0.35,
) -> dict:
    t0 = time.perf_counter()
    img_inputs = processor(images=pil_img, return_tensors="pt")
    inputs = {**text_inputs, **img_inputs}

    with torch.no_grad():
        outputs = model(**inputs)

    target_sizes = torch.tensor([[orig_hw[0], orig_hw[1]]])
    raw = processor.post_process_grounded_object_detection(
        outputs=outputs,
        target_sizes=target_sizes,
        threshold=score_threshold,
        text_labels=[prompts],
    )[0]
    latency_ms = round((time.perf_counter() - t0) * 1000, 2)

    boxes, scores, labels = raw["boxes"], raw["scores"], raw["text_labels"]
    detections = []
    if len(boxes) > 0:
        label_map = {lbl: i for i, lbl in enumerate(prompts)}
        cids = torch.tensor([label_map[l] for l in labels])
        keep = batched_nms(boxes, scores, cids, nms_iou)
        for idx in keep.tolist():
            detections.append(
                {
                    "label": labels[idx],
                    "confidence": round(float(scores[idx].item()), 3),
                }
            )
    return {"latency_ms": latency_ms, "detections": detections}


def find_test_images() -> list[Path]:
    candidates = [
        Path("data/uploads/realfire"),
        Path("data/sample_frames/realflood.jpg"),
        Path("data/uploads/realflood.jpg"),
    ]
    found = [p for p in candidates if p.exists()]
    if not found:
        for folder in (Path("data/uploads"), Path("data/sample_frames")):
            if folder.exists():
                found.extend(sorted(folder.glob("*"))[:2])
    return found


def benchmark() -> None:
    images = find_test_images()
    if not images:
        raise RuntimeError("No sample images found in data/uploads or data/sample_frames.")

    print(f"[VAJRA Benchmark] Testing {len(images)} image(s) on {platform.processor()}")
    mem_start = get_rss_mb()

    processor = Owlv2Processor.from_pretrained(MODEL_ID)
    text_inputs = processor(text=[DEFAULT_HAZARD_PROMPTS], return_tensors="pt")

    # 1. FP32 Baseline
    t_load = time.perf_counter()
    fp32_model = Owlv2ForObjectDetection.from_pretrained(MODEL_ID)
    fp32_model.eval()
    fp32_load_s = round(time.perf_counter() - t_load, 2)
    mem_fp32 = get_rss_mb()

    fp32_results = {}
    for img_path in images:
        pil_img, hw = prepare_pil(img_path)
        res = run_single_pass(fp32_model, processor, pil_img, hw, text_inputs, DEFAULT_HAZARD_PROMPTS)
        fp32_results[img_path.name] = res
        print(f"  [FP32] {img_path.name}: {res['latency_ms']} ms | {len(res['detections'])} detections")

    # 2. Dynamic INT8 Quantized Linear Layers
    t_q = time.perf_counter()
    int8_model = torch.ao.quantization.quantize_dynamic(
        fp32_model, {torch.nn.Linear}, dtype=torch.qint8
    )
    int8_model.eval()
    quant_time_s = round(time.perf_counter() - t_q, 2)

    del fp32_model
    gc.collect()
    mem_int8 = get_rss_mb()

    int8_results = {}
    for img_path in images:
        pil_img, hw = prepare_pil(img_path)
        res = run_single_pass(int8_model, processor, pil_img, hw, text_inputs, DEFAULT_HAZARD_PROMPTS)
        int8_results[img_path.name] = res
        print(f"  [INT8] {img_path.name}: {res['latency_ms']} ms | {len(res['detections'])} detections")

    # 3. Write Markdown Report & JSON Artifact
    Path("docs").mkdir(exist_ok=True)
    Path("outputs").mkdir(exist_ok=True)

    lines = [
        "# VAJRA Engine 2 — CPU Inference Benchmark Report (Day 7)",
        "",
        f"- **Generated (UTC):** {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S')}",
        f"- **Model:** `{MODEL_ID}`",
        f"- **Hardware:** `{platform.processor()}` | PyTorch `{torch.__version__}` (Threads: `{torch.get_num_threads()}`)",
        f"- **Process RSS Memory:** Start `{mem_start} MB` → FP32 `{mem_fp32} MB` → Dynamic INT8 `{mem_int8} MB`",
        f"- **Load / Quantize Time:** FP32 Load `{fp32_load_s}s` | INT8 Quantization `{quant_time_s}s`",
        "",
        "## Latency & Detection Comparison",
        "",
        "| Image | FP32 Latency (ms) | INT8 Latency (ms) | Speedup | FP32 Detections | INT8 Detections |",
        "| :--- | ---: | ---: | ---: | :--- | :--- |",
    ]

    for name in fp32_results:
        f_ms = fp32_results[name]["latency_ms"]
        i_ms = int8_results[name]["latency_ms"]
        speedup = f"{round(f_ms / i_ms, 2)}x" if i_ms > 0 else "N/A"
        f_dets = ", ".join(f"{d['label']} ({d['confidence']})" for d in fp32_results[name]["detections"]) or "None"
        i_dets = ", ".join(f"{d['label']} ({d['confidence']})" for d in int8_results[name]["detections"]) or "None"
        lines.append(f"| `{name}` | {f_ms} | {i_ms} | **{speedup}** | {f_dets} | {i_dets} |")

    report_path = Path("docs/benchmark_report.md")
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    with open("outputs/day7_benchmark.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "memory_mb": {"start": mem_start, "fp32": mem_fp32, "int8": mem_int8},
                "fp32": fp32_results,
                "int8": int8_results,
            },
            f,
            indent=2,
        )

    print(f"\n[VAJRA] Report written to {report_path}")


if __name__ == "__main__":
    benchmark()
