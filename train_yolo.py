from pathlib import Path
import argparse

import yaml

from ultralytics import YOLO


ROOT = Path(__file__).resolve().parent
DATA_YAML = ROOT / "data.yaml"


def build_training_yaml() -> Path:
    if not DATA_YAML.exists():
        raise FileNotFoundError(f"data.yaml tidak ditemukan: {DATA_YAML}")

    with DATA_YAML.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    # Pastikan path split mengarah ke folder dalam workspace ini.
    fixed_cfg = {
        "train": str((ROOT / "train" / "images").resolve()),
        "val": str((ROOT / "valid" / "images").resolve()),
        "test": str((ROOT / "test" / "images").resolve()),
        "nc": int(cfg.get("nc", 4)),
        "names": cfg.get("names", ["buah", "lauk", "makanan_pokok", "sayur"]),
    }

    out_yaml = ROOT / "data.train.yaml"
    with out_yaml.open("w", encoding="utf-8") as f:
        yaml.safe_dump(fixed_cfg, f, sort_keys=False, allow_unicode=False)

    return out_yaml


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train YOLOv8 untuk dataset MBG")
    parser.add_argument("--epochs", type=int, default=5, help="Jumlah epoch training")
    parser.add_argument("--imgsz", type=int, default=640, help="Ukuran input gambar")
    parser.add_argument("--batch", type=int, default=8, help="Batch size")
    parser.add_argument(
        "--fraction",
        type=float,
        default=0.2,
        help="Persentase data yang dipakai untuk quick training (0.0 - 1.0)",
    )
    parser.add_argument("--name", type=str, default="mbg_yolov8", help="Nama eksperimen")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train_yaml = build_training_yaml()

    # Gunakan model nano agar training awal lebih cepat.
    model = YOLO("yolov8n.pt")

    model.train(
        data=str(train_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        fraction=args.fraction,
        project=str(ROOT / "runs" / "detect"),
        name=args.name,
        pretrained=True,
        patience=max(2, min(args.epochs, 10)),
        workers=0,
    )


if __name__ == "__main__":
    main()
