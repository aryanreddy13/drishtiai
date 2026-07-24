# Exam Cheating Detection - YOLO11 Training & Evaluation Report

## Executive Summary
- **Model Architecture**: Ultralytics YOLO11 (`yolo11n.pt`)
- **Dataset**: `merged_dataset/` (6 classes, read-only verified)
- **Experiment Folder**: `C:\Projects\EXAM_CHEATING\runs\exam_cheating\exp3`
- **Evaluation Timestamp**: 2026-07-24 08:14:18

---

## 1. System Specifications & Training Configuration
- **Operating System**: Windows
- **Python Environment**: Conda Python environment (`C:\Users\aryan\anaconda3\python.exe`)
- **PyTorch Version**: 2.11.0+cu128 (CUDA 12.8)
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
| **Precision** | `0.6954` |
| **Recall** | `0.8131` |
| **mAP@50** | `0.7265` |
| **mAP@50-95** | `0.5555` |

---

## 3. Per-Class Performance Breakdown
| Class ID | Class Name | Precision | Recall | mAP@50 | mAP@50-95 |
| :---: | :--- | :---: | :---: | :---: | :---: |
| 0 | **person** | 0.6578 | 0.9758 | 0.9403 | 0.6702 |
| 1 | **phone** | 0.5619 | 0.9636 | 0.7441 | 0.5508 |
| 2 | **chit** | 0.8665 | 0.5000 | 0.4950 | 0.4455 |
| 3 | **hand** | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| 4 | **peeking** | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| 5 | **supplement-passing** | 0.0000 | 0.0000 | 0.0000 | 0.0000 |

---

## 4. Underperforming Class & Error Analysis

### Weakest Performing Classes (by mAP50):
- **hand** (Class ID 3): mAP50 = `0.0000`, Recall = `0.0000`, Precision = `0.0000`
- **peeking** (Class ID 4): mAP50 = `0.0000`, Recall = `0.0000`, Precision = `0.0000`
- **supplement-passing** (Class ID 5): mAP50 = `0.0000`, Recall = `0.0000`, Precision = `0.0000`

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
