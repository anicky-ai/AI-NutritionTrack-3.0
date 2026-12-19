import argparse
import shutil
from pathlib import Path
from typing import Optional

import torch
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA = PROJECT_ROOT / "datasets" / "deteksi-makanan-indonesia" / "data.yaml"
DEFAULT_PROJECT = PROJECT_ROOT / "runs" / "food_tracker"
DEFAULT_DEPLOY_PATH = PROJECT_ROOT / "best.pt"
DEFAULT_BACKUP_PATH = PROJECT_ROOT / "best_backup_10class.pt"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train, evaluate, export, and deploy Ultralytics YOLO26 for Indonesian food detection."
    )
    parser.add_argument("--model", type=str, default="yolo26s.pt", help="Base YOLO26 weights or checkpoint (e.g. yolo26n.pt, yolo26s.pt, yolo26m.pt)")
    parser.add_argument("--data", type=str, default=str(DEFAULT_DATA), help="Path to dataset data.yaml")
    parser.add_argument("--epochs", type=int, default=50, help="Number of training epochs")
    parser.add_argument("--batch", type=int, default=16, help="Batch size (use 8 if GPU VRAM is tight)")
    parser.add_argument("--imgsz", type=int, default=640, help="Input image size")
    parser.add_argument("--patience", type=int, default=15, help="Early stopping patience")
    parser.add_argument("--workers", type=int, default=4, help="DataLoader worker count")
    parser.add_argument("--device", type=str, default="0" if torch.cuda.is_available() else "cpu", help="CUDA device index or 'cpu'")
    parser.add_argument("--project", type=str, default=str(DEFAULT_PROJECT), help="Output directory for training runs")
    parser.add_argument("--name", type=str, default="yolo26s_indo_v2", help="Run name")
    parser.add_argument("--resume", action="store_true", help="Resume training from last checkpoint")
    parser.add_argument("--eval-test", action="store_true", help="Evaluate best.pt against test split after training")
    parser.add_argument(
        "--export-format",
        type=str,
        default=None,
        choices=["onnx", "torchscript", "openvino", "engine"],
        help="Optional model export format after training",
    )
    parser.add_argument("--deploy", action="store_true", help="Back up existing best.pt and copy new best.pt to project root")
    return parser.parse_args()


def _export_weights(weights_path: Path, export_format: str, imgsz: int, device: str) -> Optional[Path]:
    print(f"\nExporting {weights_path} to {export_format}...")
    best_model = YOLO(str(weights_path))
    exported = best_model.export(format=export_format, imgsz=imgsz, device=device)
    exported_path = Path(str(exported))
    print(f"Export complete: {exported_path}")
    return exported_path


def main() -> None:
    args = parse_args()
    data_path = Path(args.data)
    if not data_path.is_file():
        raise FileNotFoundError(
            f"Dataset YAML tidak ditemukan: {data_path}. "
            "Berikan path valid melalui --data <path/to/data.yaml>."
        )

    print("=== YOLO26 Training Configuration ===")
    print(f"PyTorch: {torch.__version__} | CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Model: {args.model} | Data: {data_path}")
    print(f"Epochs: {args.epochs} | Batch: {args.batch} | Imgsz: {args.imgsz} | Device: {args.device}")

    if str(args.device).lower() == "cpu":
        print(
            "PERINGATAN: GPU CUDA tidak terdeteksi oleh PyTorch (hanya CPU). "
            "Training penuh di CPU akan sangat lambat. "
            "Disarankan menggunakan scripts/train_yolo26_colab.ipynb di Google Colab GPU, "
            "atau install PyTorch versi CUDA jika memiliki GPU NVIDIA."
        )

    use_amp = torch.cuda.is_available() and str(args.device).lower() != "cpu"
    model = YOLO(args.model)

    def _clear_cuda_cache(_trainer) -> None:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    model.add_callback("on_fit_epoch_end", _clear_cuda_cache)
    model.add_callback("on_train_epoch_end", _clear_cuda_cache)

    results = model.train(
        data=str(data_path),
        epochs=args.epochs,
        patience=args.patience,
        batch=args.batch,
        imgsz=args.imgsz,
        device=args.device,
        workers=args.workers,
        project=args.project,
        name=args.name,
        exist_ok=True,
        pretrained=True,
        optimizer="AdamW",
        lr0=0.001,
        lrf=0.01,
        cos_lr=True,
        weight_decay=0.0005,
        warmup_epochs=3.0,
        close_mosaic=10,
        mixup=0.1,
        amp=use_amp,
        plots=True,
        save=True,
        seed=42,
        resume=args.resume,
    )

    run_dir = Path(results.save_dir)
    best_weights = run_dir / "weights" / "best.pt"
    print(f"\nTraining complete. Best weights: {best_weights}")

    if not best_weights.exists():
        return

    if args.eval_test:
        print("\n=== Evaluating Best Weights on Test Split ===")
        best_model = YOLO(str(best_weights))
        test_metrics = best_model.val(
            data=str(data_path),
            split="test",
            imgsz=args.imgsz,
            batch=args.batch,
            device=args.device,
            workers=args.workers,
            plots=True,
        )
        print(
            f"Test mAP50: {test_metrics.box.map50:.4f} | "
            f"mAP50-95: {test_metrics.box.map:.4f} | "
            f"Precision: {test_metrics.box.mp:.4f} | "
            f"Recall: {test_metrics.box.mr:.4f}"
        )

    if args.export_format:
        _export_weights(best_weights, args.export_format, args.imgsz, args.device)

    if args.deploy:
        backup_path = DEFAULT_BACKUP_PATH
        if DEFAULT_DEPLOY_PATH.exists() and not backup_path.exists():
            shutil.copy2(DEFAULT_DEPLOY_PATH, backup_path)
            print(f"Backed up previous best.pt -> {backup_path}")
        shutil.copy2(best_weights, DEFAULT_DEPLOY_PATH)
        print(f"Deployed new best.pt -> {DEFAULT_DEPLOY_PATH}")


if __name__ == "__main__":
    main()
