import argparse
import shutil
from pathlib import Path
import torch
from ultralytics import YOLO


DEFAULT_DATA = Path(r"D:\yolo-food-api\datasets\food-indo\data.yaml")
DEFAULT_PROJECT = Path(r"D:\yolo-food-api\runs\detect")
DEFAULT_DEPLOY_PATH = Path(r"D:\yolo-food-api\best.pt")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train YOLOv8m on the Indonesian Food dataset (food-indo)."
    )
    parser.add_argument("--model", type=str, default="yolov8m.pt", help="Base weights or checkpoint")
    parser.add_argument("--data", type=str, default=str(DEFAULT_DATA), help="Path to data.yaml")
    parser.add_argument("--epochs", type=int, default=50, help="Number of training epochs")
    parser.add_argument("--batch", type=int, default=8, help="Batch size (8 is optimal for 8 GB Windows GPUs)")
    parser.add_argument("--imgsz", type=int, default=640, help="Input image size")
    parser.add_argument("--patience", type=int, default=15, help="Early stopping patience")
    parser.add_argument("--workers", type=int, default=4, help="DataLoader workers (Windows-safe)")
    parser.add_argument("--device", type=str, default="0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--project", type=str, default=str(DEFAULT_PROJECT), help="Output project dir")
    parser.add_argument("--name", type=str, default="indonesian_food_v2", help="Run name")
    parser.add_argument("--resume", action="store_true", help="Resume training from last checkpoint")
    parser.add_argument("--deploy", action="store_true", help="Backup old best.pt and copy new best.pt to API root")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    print("=== Training Configuration ===")
    print(f"PyTorch: {torch.__version__} | CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Model: {args.model} | Data: {args.data}")
    print(f"Epochs: {args.epochs} | Batch: {args.batch} | Imgsz: {args.imgsz} | Device: {args.device}")

    model = YOLO(args.model)

    def _clear_cuda_cache(_trainer) -> None:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    model.add_callback("on_fit_epoch_end", _clear_cuda_cache)
    model.add_callback("on_train_epoch_end", _clear_cuda_cache)

    train_kwargs = dict(
        data=args.data,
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
        amp=True,
        plots=True,
        save=True,
        seed=42,
        resume=args.resume,
    )

    results = model.train(**train_kwargs)

    run_dir = Path(results.save_dir)
    best_weights = run_dir / "weights" / "best.pt"
    print(f"\nTraining complete. Best weights: {best_weights}")

    if best_weights.exists():
        print("\n=== Evaluating Best Weights on Test Split ===")
        best_model = YOLO(str(best_weights))
        test_metrics = best_model.val(
            data=args.data,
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

        if args.deploy:
            backup_path = DEFAULT_DEPLOY_PATH.with_name("best_backup_5class.pt")
            if DEFAULT_DEPLOY_PATH.exists() and not backup_path.exists():
                shutil.copy2(DEFAULT_DEPLOY_PATH, backup_path)
                print(f"Backed up previous best.pt -> {backup_path}")
            shutil.copy2(best_weights, DEFAULT_DEPLOY_PATH)
            print(f"Deployed new best.pt -> {DEFAULT_DEPLOY_PATH}")


if __name__ == "__main__":
    main()
