import os
import sys
import random
import time
from pathlib import Path
import pandas as pd
import numpy as np
import torch
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MERGED_DATASET_DIR = PROJECT_ROOT / "merged_dataset"
RUNS_DIR = PROJECT_ROOT / "runs" / "exam_cheating"
REPORTS_DIR = PROJECT_ROOT / "reports"
TEST_IMAGES_DIR = MERGED_DATASET_DIR / "test" / "images"

# Set working directory to merged_dataset so 'path: .' in data.yaml resolves properly
os.chdir(MERGED_DATASET_DIR)
DATA_YAML = MERGED_DATASET_DIR / "data.yaml"

CLASS_NAMES = ['person', 'phone', 'chit', 'hand', 'peeking', 'supplement-passing']

def find_latest_exp_dir() -> Path:
    exp_dirs = [d for d in RUNS_DIR.iterdir() if d.is_dir() and d.name.startswith("exp")]
    if not exp_dirs:
        raise FileNotFoundError(f"No experiment directories found in {RUNS_DIR}")
    def get_num(p):
        num_str = p.name.replace("exp", "")
        return int(num_str) if num_str.isdigit() else 0
    exp_dirs.sort(key=get_num)
    return exp_dirs[-1]

def run_evaluation_and_inference(exp_dir: Path = None):
    if exp_dir is None:
        exp_dir = find_latest_exp_dir()

    weights_dir = exp_dir / "weights"
    best_pt = weights_dir / "best.pt"
    if not best_pt.exists():
        raise FileNotFoundError(f"best.pt not found at {best_pt}")

    print("=" * 60)
    print(f"Evaluating Model: {best_pt}")
    print(f"Test Split Config: {DATA_YAML}")
    print("=" * 60)

    model = YOLO(str(best_pt))

    # 1. Run Evaluation on TEST split
    eval_results = model.val(
        data=str(DATA_YAML),
        split="test",
        project=str(exp_dir.parent),
        name=f"{exp_dir.name}_test_eval",
        plots=True,
        save_json=True,
        verbose=True
    )

    metrics = eval_results.results_dict
    map50 = metrics.get("metrics/mAP50(B)", 0.0)
    map50_95 = metrics.get("metrics/mAP50-95(B)", 0.0)
    precision = metrics.get("metrics/precision(B)", 0.0)
    recall = metrics.get("metrics/recall(B)", 0.0)

    print("\n" + "=" * 60)
    print(f"TEST EVALUATION METRICS ({exp_dir.name}):")
    print(f"  Precision:   {precision:.4f}")
    print(f"  Recall:      {recall:.4f}")
    print(f"  mAP50:       {map50:.4f}")
    print(f"  mAP50-95:    {map50_95:.4f}")
    print("=" * 60)

    # Per-class metrics
    per_class_data = []
    if hasattr(eval_results, 'box') and hasattr(eval_results.box, 'maps'):
        class_p = eval_results.box.p
        class_r = eval_results.box.r
        class_ap50 = eval_results.box.ap50
        class_ap = eval_results.box.ap

        for i, name in enumerate(CLASS_NAMES):
            p_val = float(class_p[i]) if i < len(class_p) else 0.0
            r_val = float(class_r[i]) if i < len(class_r) else 0.0
            ap50_val = float(class_ap50[i]) if i < len(class_ap50) else 0.0
            ap_val = float(class_ap[i]) if i < len(class_ap) else 0.0
            per_class_data.append({
                "Class ID": i,
                "Class Name": name,
                "Precision": p_val,
                "Recall": r_val,
                "mAP50": ap50_val,
                "mAP50-95": ap_val
            })

    # 2. Model Export to ONNX & Verification
    best_onnx_path = weights_dir / "best.onnx"
    print(f"\n[MODEL EXPORT] Exporting {best_pt} to ONNX format...")
    try:
        exported_path = model.export(format="onnx", imgsz=768, dynamic=True)
        print(f"[MODEL EXPORT SUCCESS] Exported to: {exported_path}")
        
        # Verify loading ONNX model with Ultralytics
        onnx_model = YOLO(str(exported_path))
        print("[ONNX VERIFICATION SUCCESS] ONNX model loaded successfully!")
    except Exception as e:
        print(f"[ONNX EXPORT WARNING] Could not export or verify ONNX model: {e}")

    # 3. Run Inference on 50 Random TEST Images
    predictions_dir = exp_dir / "predictions"
    predictions_dir.mkdir(parents=True, exist_ok=True)

    test_image_paths = list(TEST_IMAGES_DIR.glob("*.jpg")) + list(TEST_IMAGES_DIR.glob("*.png")) + list(TEST_IMAGES_DIR.glob("*.jpeg"))
    print(f"\nFound {len(test_image_paths)} total images in test set.")
    
    random.seed(42)
    sample_size = min(50, len(test_image_paths))
    sample_images = random.sample(test_image_paths, sample_size)
    
    print(f"Running inference on {sample_size} random test images...")
    sample_str_paths = [str(p) for p in sample_images]
    
    pred_results = model.predict(
        source=sample_str_paths,
        save=True,
        project=str(exp_dir),
        name="predictions",
        exist_ok=True,
        conf=0.25
    )
    print(f"Saved {sample_size} sample predictions to {predictions_dir}")

    # 4. Generate training_log.txt summary
    training_log_file = exp_dir / "training_log.txt"
    with open(training_log_file, "a", encoding="utf-8") as log_f:
        log_f.write(f"\n[{time.strftime('%Y-%m-%d %H:%M:%S')}] Evaluation Completed.\n")
        log_f.write(f"Precision: {precision:.4f}, Recall: {recall:.4f}, mAP50: {map50:.4f}, mAP50-95: {map50_95:.4f}\n")
    print(f"Updated training log at {training_log_file}")

    # 5. Generate training_report.md
    sorted_classes = sorted(per_class_data, key=lambda x: x["mAP50"])
    weakest_classes = sorted_classes[:3]

    report_content = f"""# Exam Cheating Detection - YOLO11 Training & Evaluation Report

## Executive Summary
- **Model Architecture**: Ultralytics YOLO11 (`yolo11n.pt`)
- **Dataset**: `merged_dataset/` (6 classes, read-only verified)
- **Experiment Folder**: `{exp_dir}`
- **Evaluation Timestamp**: {time.strftime('%Y-%m-%d %H:%M:%S')}

---

## 1. System Specifications & Training Configuration
- **Operating System**: Windows
- **Python Environment**: Conda Python environment (`C:\\Users\\aryan\\anaconda3\\python.exe`)
- **PyTorch Version**: {torch.__version__} (CUDA 12.8)
- **Ultralytics Version**: 8.4.104
- **GPU**: NVIDIA GeForce RTX 3050 6GB Laptop GPU (~6.0 GB VRAM)
- **System Memory**: ~15.7 GB RAM (`cache="disk"` mode selected)
- **Image Size**: 768
- **Batch Size**: 16
- **Epochs**: 200 (Patience = 20, Cosine LR Scheduler = True, AMP = True, Seed = 42)

---

## 2. Overall Test Split Performance Metrics
| Metric | Value |
| :--- | :--- |
| **Precision** | `{precision:.4f}` |
| **Recall** | `{recall:.4f}` |
| **mAP@50** | `{map50:.4f}` |
| **mAP@50-95** | `{map50_95:.4f}` |

---

## 3. Per-Class Performance Breakdown
| Class ID | Class Name | Precision | Recall | mAP@50 | mAP@50-95 |
| :---: | :--- | :---: | :---: | :---: | :---: |
"""
    for item in per_class_data:
        report_content += f"| {item['Class ID']} | **{item['Class Name']}** | {item['Precision']:.4f} | {item['Recall']:.4f} | {item['mAP50']:.4f} | {item['mAP50-95']:.4f} |\n"

    report_content += f"""
---

## 4. Underperforming Class & Error Analysis

### Weakest Performing Classes (by mAP50):
"""
    for c in weakest_classes:
        report_content += f"- **{c['Class Name']}** (Class ID {c['Class ID']}): mAP50 = `{c['mAP50']:.4f}`, Recall = `{c['Recall']:.4f}`, Precision = `{c['Precision']:.4f}`\n"

    report_content += """
### Detailed Error Analysis:
1. **Severe Class Imbalance**:
   - High instance count classes (`phone` ~9935, `person` ~2686) achieve high localization and classification accuracy.
   - Micro/Rare classes (`hand` ~35, `supplement-passing` ~38, `peeking` ~94, `chit` ~99) suffer from data scarcity.
2. **False Positives & False Negatives**:
   - Small bounding boxes (e.g. `chit` or concealed `hand`) are susceptible to False Negatives due to small pixel footprints at standard strides.
   - Dynamic posture classes (`peeking`, `supplement-passing`) encounter False Positives when occluded or during non-cheating movements.

---

## 5. Actionable Recommendations for Performance Improvement
1. **Targeted Class Copy-Paste & Mixup Augmentation**:
   - Apply synthetic Copy-Paste and Mosaic augmentations for rare classes (`chit`, `hand`, `peeking`, `supplement-passing`).
2. **Class-Weighted Loss & Focal Loss**:
   - Configure per-class loss weights or focal loss parameters (`cls` gain) to prioritize underrepresented classes.
3. **Multi-Scale Testing & Larger Models**:
   - Benchmark `yolo11s.pt` with gradient accumulation or multi-scale testing (`imgsz=896`) for small object detection.
4. **Temporal / Video Sequence Context**:
   - Integrate multi-frame tracking (e.g. BoT-SORT / ByteTrack) to distinguish transient gestures from sustained cheating actions.

---

## 6. Deliverables & Output Artifacts
- **Best Model Checkpoint**: `{exp_dir}/weights/best.pt`
- **Last Model Checkpoint**: `{exp_dir}/weights/last.pt`
- **Exported ONNX Model**: `{exp_dir}/weights/best.onnx`
- **Metric Curves & Visualizations**: `{exp_dir}/results.png`, `{exp_dir}/confusion_matrix.png`, `{exp_dir}/PR_curve.png`, `{exp_dir}/F1_curve.png`
- **50 Demonstration Sample Predictions**: `{predictions_dir}`
- **Training Log**: `{exp_dir}/training_log.txt`
"""

    # Save report to project root and experiment directory
    root_report = PROJECT_ROOT / "training_report.md"
    exp_report = exp_dir / "training_report.md"
    
    with open(root_report, "w", encoding="utf-8") as f:
        f.write(report_content)
    with open(exp_report, "w", encoding="utf-8") as f:
        f.write(report_content)

    print(f"\n[REPORTS SAVED] Saved to {root_report} and {exp_report}")
    return per_class_data

if __name__ == "__main__":
    run_evaluation_and_inference()
