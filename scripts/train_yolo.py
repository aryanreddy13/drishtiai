import os
import sys
import time
import gc
import torch
from pathlib import Path
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MERGED_DATASET_DIR = PROJECT_ROOT / "merged_dataset"
RUNS_DIR = PROJECT_ROOT / "runs" / "exam_cheating"

# Set working directory to merged_dataset so 'path: .' in data.yaml resolves properly
os.chdir(MERGED_DATASET_DIR)
DATA_YAML = MERGED_DATASET_DIR / "data.yaml"

def get_next_exp_dir(base_dir: Path, name: str = "exp") -> Path:
    base_dir.mkdir(parents=True, exist_ok=True)
    existing = [d for d in base_dir.iterdir() if d.is_dir() and d.name.startswith(name)]
    exp_nums = []
    for d in existing:
        num_str = d.name.replace(name, "")
        if num_str.isdigit():
            exp_nums.append(int(num_str))
    next_num = max(exp_nums, default=0) + 1
    return base_dir / f"{name}{next_num}"

def train_model():
    print("=" * 60)
    print("YOLO11 Fine-Tuning Script for Exam Cheating Detection")
    print(f"PyTorch Version: {torch.__version__}")
    print(f"CUDA Available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"Device Name: {torch.cuda.get_device_name(0)}")
        print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / (1024**3):.2f} GB")
    print("=" * 60)

    # Check for resuming an existing run if requested or checkpoint exists
    exp_dir = RUNS_DIR / "exp1"
    last_ckpt = exp_dir / "weights" / "last.pt"
    
    if last_ckpt.exists():
        print(f"[RESUME DETECTED] Found checkpoint: {last_ckpt}")
        print("Resuming training from checkpoint...")
        model = YOLO(str(last_ckpt))
        results = model.train(resume=True)
        return results

    # Determine configuration combinations for fallback
    # User requirement: Start with imgsz=768, batch=16. Fallbacks: batch=8, imgsz=640 batch=16, imgsz=640 batch=8
    configs = [
        {"imgsz": 768, "batch": 16},
        {"imgsz": 768, "batch": 8},
        {"imgsz": 640, "batch": 16},
        {"imgsz": 640, "batch": 8},
    ]

    target_exp_dir = get_next_exp_dir(RUNS_DIR, "exp")
    exp_name = target_exp_dir.name
    print(f"Target Run Directory: {target_exp_dir} (Name: {exp_name})")

    base_model_name = "yolo11n.pt"

    for config in configs:
        imgsz = config["imgsz"]
        batch = config["batch"]
        print(f"\n---> Attempting training with imgsz={imgsz}, batch={batch}...")
        
        torch.cuda.empty_cache()
        gc.collect()

        try:
            model = YOLO(base_model_name)
            start_time = time.time()

            results = model.train(
                data=str(DATA_YAML),
                epochs=200,
                imgsz=imgsz,
                batch=batch,
                optimizer="auto",
                cos_lr=True,
                pretrained=True,
                patience=20,
                close_mosaic=10,
                cache="disk",
                workers=min(4, os.cpu_count() or 2),
                device=0,
                amp=True,
                deterministic=True,
                seed=42,
                plots=True,
                save=True,
                save_period=5,
                val=True,
                verbose=True,
                project=str(RUNS_DIR),
                name=exp_name,
                exist_ok=True
            )

            elapsed = time.time() - start_time
            print(f"\n[SUCCESS] Training completed in {elapsed/60:.2f} minutes!")
            print(f"Artifacts saved in {target_exp_dir}")
            return results

        except RuntimeError as e:
            error_msg = str(e).lower()
            if "out of memory" in error_msg or "cuda" in error_msg:
                print(f"[CUDA OOM / FAILURE] imgsz={imgsz}, batch={batch} failed with memory error.")
                print(f"Error details: {e}")
                print("Cleaning up GPU memory and trying next configuration...")
                torch.cuda.empty_cache()
                gc.collect()
                time.sleep(3)
                continue
            else:
                raise e
        except Exception as e:
            print(f"[UNEXPECTED ERROR] {e}")
            raise e

    raise RuntimeError("All training configurations (imgsz/batch fallbacks) failed.")

if __name__ == "__main__":
    train_model()
