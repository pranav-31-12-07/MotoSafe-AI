import argparse
from pathlib import Path
import shutil
import time
from typing import Dict, List, Optional, Tuple

from PIL import Image
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as T

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_WEIGHTS = BASE_DIR / "best.pt"
DEFAULT_LINEAR_WEIGHTS = BASE_DIR / "linear_classifier.pt"
CLASSES = ["helmet", "no_helmet", "special_case"]
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

LINEAR_TRANSFORM = T.Compose(
    [
        T.Resize((224, 224)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
)


def resolve_dataset_dir(base_dir: Path = BASE_DIR) -> Path:
    """Resolve local dataset directory ('dataset' or 'datasets') containing train/."""
    for name in ("dataset", "datasets"):
        candidate = base_dir / name
        if (candidate / "train").is_dir():
            return candidate
    raise FileNotFoundError(
        f"Could not find 'dataset/' or 'datasets/' with train/ in {base_dir}"
    )


def _build_effnet_backbone(pretrained: bool = False) -> nn.Module:
    weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
    eff = models.efficientnet_b0(weights=weights)
    backbone = nn.Sequential(eff.features, eff.avgpool, nn.Flatten())
    backbone.eval()
    for p in backbone.parameters():
        p.requires_grad = False
    return backbone


def load_linear_classifier(
    weights_path: Optional[Path] = None,
) -> Tuple[nn.Module, nn.Linear, List[str]]:
    """Load self-contained frozen EfficientNet-B0 backbone + trained linear head from disk."""
    target = Path(weights_path) if weights_path else DEFAULT_LINEAR_WEIGHTS
    ckpt = torch.load(str(target), map_location="cpu", weights_only=True)
    classes = list(ckpt.get("classes", CLASSES))
    backbone = _build_effnet_backbone(pretrained=False)
    backbone.load_state_dict(ckpt["backbone_state"])
    backbone.eval()

    head = nn.Linear(1280, len(classes))
    head.load_state_dict(ckpt["head_state"])
    head.eval()
    return backbone, head, classes


def predict_linear_probs(
    backbone: nn.Module, head: nn.Linear, rgb_images: List[Image.Image]
) -> torch.Tensor:
    """Return softmax probabilities (N, C) for a list of RGB PIL images."""
    batch = torch.stack([LINEAR_TRANSFORM(img) for img in rgb_images])
    with torch.no_grad():
        emb = nn.functional.normalize(backbone(batch), dim=1)
        return torch.softmax(head(emb), dim=1)


def verify_linear_accuracy(weights_path: Path, val_dir: Path) -> Dict[str, float]:
    """Evaluate frozen-backbone + balanced linear classifier on val/ subfolders."""
    backbone, head, classes = load_linear_classifier(weights_path)
    per_class_acc: Dict[str, float] = {}
    total_correct = 0
    total_images = 0

    print("\n=== Frozen Feature Extractor + Linear Classifier (val/) ===")
    for ci, cls_name in enumerate(classes):
        class_dir = val_dir / cls_name
        if not class_dir.is_dir():
            continue
        images = [
            p for p in sorted(class_dir.iterdir()) if p.is_file() and p.suffix.lower() in IMAGE_EXTS
        ]
        if not images:
            continue

        pil_imgs = [Image.open(p).convert("RGB") for p in images]
        probs = predict_linear_probs(backbone, head, pil_imgs)
        preds = probs.argmax(dim=1)
        correct = int((preds == ci).sum().item())
        acc = (correct / len(images)) * 100.0
        per_class_acc[cls_name] = acc
        total_correct += correct
        total_images += len(images)
        print(f"  {cls_name:14s}: {correct:2d}/{len(images):2d} ({acc:6.2f}%)")

    overall = (total_correct / total_images * 100.0) if total_images else 0.0
    print(f"  {'OVERALL':14s}: {total_correct:2d}/{total_images:2d} ({overall:6.2f}%)")
    print("===========================================================\n")
    return per_class_acc


AUGMENT_MODES = ("basic", "mild_geom", "mild_geom+headcrop")


def _upper_head_crop(img: Image.Image) -> Image.Image:
    """Crop upper head/torso region to match VisionTracker runtime framing variance."""
    w, h = img.size
    return img.crop((int(w * 0.12), 0, int(w * 0.88), int(h * 0.78)))


def _build_train_views(
    img: Image.Image,
    augment_mode: str,
    aug_color: T.Compose,
    aug_geom: T.Compose,
) -> List[torch.Tensor]:
    """Build deterministic/augmented tensor views for a single training image."""
    if augment_mode not in AUGMENT_MODES:
        raise ValueError(f"Unsupported augment_mode '{augment_mode}'. Choose from {AUGMENT_MODES}.")

    flipped = img.transpose(Image.FLIP_LEFT_RIGHT)
    views = [
        LINEAR_TRANSFORM(img),
        LINEAR_TRANSFORM(flipped),
        aug_color(img),
        aug_color(flipped),
    ]
    if augment_mode in ("mild_geom", "mild_geom+headcrop"):
        views.extend([aug_geom(img), aug_geom(flipped)])
    if augment_mode == "mild_geom+headcrop":
        hc = _upper_head_crop(img)
        views.extend(
            [
                LINEAR_TRANSFORM(hc),
                LINEAR_TRANSFORM(hc.transpose(Image.FLIP_LEFT_RIGHT)),
            ]
        )
    return views


def evaluate_linear_metrics(weights_path: Path, val_dir: Path) -> Dict[str, object]:
    """Compute detailed per-class metrics, Macro F1, confusion matrix, and errors on val/."""
    backbone, head, classes = load_linear_classifier(weights_path)
    n_cls = len(classes)
    cm = [[0 for _ in range(n_cls)] for _ in range(n_cls)]
    misclassified: List[Dict[str, object]] = []

    for ci, cls_name in enumerate(classes):
        class_dir = val_dir / cls_name
        if not class_dir.is_dir():
            continue
        images = [
            p for p in sorted(class_dir.iterdir()) if p.is_file() and p.suffix.lower() in IMAGE_EXTS
        ]
        if not images:
            continue
        pil_imgs = [Image.open(p).convert("RGB") for p in images]
        probs = predict_linear_probs(backbone, head, pil_imgs)
        preds = probs.argmax(dim=1)
        for p, pred_t, prob_row in zip(images, preds, probs):
            pi = int(pred_t.item())
            cm[ci][pi] += 1
            if pi != ci:
                misclassified.append(
                    {
                        "file": f"{cls_name}/{p.name}",
                        "true": cls_name,
                        "pred": classes[pi],
                        "conf": float(prob_row[pi].item()),
                    }
                )

    per_class: Dict[str, Dict[str, float]] = {}
    f1_sum = 0.0
    total_correct = 0
    total_images = 0
    for ci, cls_name in enumerate(classes):
        tp = cm[ci][ci]
        fn = sum(cm[ci][j] for j in range(n_cls) if j != ci)
        fp = sum(cm[i][ci] for i in range(n_cls) if i != ci)
        support = tp + fn
        prec = (tp / (tp + fp) * 100.0) if (tp + fp) else 0.0
        rec = (tp / support * 100.0) if support else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
        per_class[cls_name] = {
            "correct": tp,
            "total": support,
            "precision": prec,
            "recall": rec,
            "f1": f1,
        }
        f1_sum += f1
        total_correct += tp
        total_images += support

    overall_acc = (total_correct / total_images * 100.0) if total_images else 0.0
    macro_f1 = f1_sum / n_cls if n_cls else 0.0
    return {
        "overall_acc": overall_acc,
        "correct": total_correct,
        "total": total_images,
        "macro_f1": macro_f1,
        "per_class": per_class,
        "confusion": cm,
        "classes": classes,
        "misclassified": misclassified,
    }


def _print_comparison(before: Dict[str, object], after: Dict[str, object]) -> None:
    """Print side-by-side Before vs After validation summary."""
    print("\n=== Before vs. After (Standalone val/) ===")
    b_acc, a_acc = float(before["overall_acc"]), float(after["overall_acc"])
    b_f1, a_f1 = float(before["macro_f1"]), float(after["macro_f1"])
    print(
        f"  {'OVERALL Acc':16s}: {before['correct']:2d}/{before['total']:2d} ({b_acc:6.2f}%) "
        f"-> {after['correct']:2d}/{after['total']:2d} ({a_acc:6.2f}%)  [{a_acc - b_acc:+.2f} pp]"
    )
    print(
        f"  {'Macro F1':16s}: {'':6s}{b_f1:6.2f}%  -> {'':6s}{a_f1:6.2f}%  [{a_f1 - b_f1:+.2f} pp]"
    )
    for cls_name in after["classes"]:
        bc = before["per_class"][cls_name]
        ac = after["per_class"][cls_name]
        print(
            f"  {cls_name + ' Rec':16s}: {bc['correct']:2d}/{bc['total']:2d} ({bc['recall']:6.2f}%) "
            f"-> {ac['correct']:2d}/{ac['total']:2d} ({ac['recall']:6.2f}%)  "
            f"[{ac['recall'] - bc['recall']:+.2f} pp | F1 {bc['f1']:.2f}%->{ac['f1']:.2f}%]"
        )
    print("==========================================\n")


def ensure_linear_classifier(
    weights_path: Optional[Path] = None,
    data_dir: Optional[Path] = None,
    force: bool = False,
    augment_mode: str = "mild_geom+headcrop",
    class_weight_power: float = 0.50,
    weight_decay: float = 0.10,
    label_smoothing: float = 0.05,
    dropout: float = 0.20,
    epochs: int = 240,
    lr: float = 0.05,
    seed: int = 42,
    compare_baseline: bool = False,
) -> Path:
    """Train frozen EfficientNet-B0 feature extractor + regularized linear head if missing or forced."""
    target = Path(weights_path) if weights_path else DEFAULT_LINEAR_WEIGHTS
    if target.is_file() and not force:
        return target

    dataset_root = Path(data_dir) if data_dir else resolve_dataset_dir()
    train_dir = dataset_root / "train"
    val_dir = dataset_root / "val"

    before_metrics = None
    if compare_baseline and target.is_file() and val_dir.is_dir():
        before_metrics = evaluate_linear_metrics(target, val_dir)

    t0 = time.time()
    print(
        f"[train_model] Extracting frozen EfficientNet-B0 features from '{train_dir}' "
        f"(augment={augment_mode}, cw_pow={class_weight_power}, wd={weight_decay}, "
        f"ls={label_smoothing}, dropout={dropout})..."
    )
    backbone = _build_effnet_backbone(pretrained=True)

    aug_color = T.Compose(
        [
            T.Resize((224, 224)),
            T.ColorJitter(brightness=0.18, contrast=0.18, saturation=0.12),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    aug_geom = T.Compose(
        [
            T.RandomResizedCrop(224, scale=(0.82, 1.0), ratio=(0.9, 1.1)),
            T.RandomAffine(degrees=8, translate=(0.04, 0.04)),
            T.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.12),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    torch.manual_seed(seed)
    feats, labels = [], []
    for ci, cls_name in enumerate(CLASSES):
        cls_dir = train_dir / cls_name
        if not cls_dir.is_dir():
            continue
        for p in sorted(cls_dir.iterdir()):
            if not p.is_file() or p.suffix.lower() not in IMAGE_EXTS:
                continue
            img = Image.open(p).convert("RGB")
            views = _build_train_views(img, augment_mode, aug_color, aug_geom)
            batch = torch.stack(views)
            with torch.no_grad():
                emb = nn.functional.normalize(backbone(batch), dim=1)
            feats.append(emb)
            labels.extend([ci] * len(batch))

    if not feats:
        raise RuntimeError(f"No training images found under '{train_dir}'")

    F_tr = torch.cat(feats, dim=0)
    y_tr = torch.tensor(labels, dtype=torch.long)

    counts = torch.bincount(y_tr, minlength=len(CLASSES)).float()
    raw_weights = counts.sum() / (len(CLASSES) * counts.clamp(min=1.0))
    class_weights = raw_weights.pow(class_weight_power)
    class_weights = class_weights / class_weights.mean()

    head = nn.Linear(1280, len(CLASSES))
    drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=label_smoothing)

    head.train()
    for _ in range(epochs):
        opt.zero_grad()
        loss = loss_fn(head(drop(F_tr)), y_tr)
        loss.backward()
        opt.step()
    head.eval()

    torch.save(
        {
            "backbone_state": backbone.state_dict(),
            "head_state": head.state_dict(),
            "classes": CLASSES,
            "train_config": {
                "augment_mode": str(augment_mode),
                "class_weight_power": float(class_weight_power),
                "weight_decay": float(weight_decay),
                "label_smoothing": float(label_smoothing),
                "dropout": float(dropout),
                "epochs": int(epochs),
                "lr": float(lr),
                "seed": int(seed),
                "train_views": int(len(y_tr)),
            },
        },
        str(target),
    )
    print(
        f"[train_model] Saved self-contained linear classifier to: {target} "
        f"({len(y_tr)} views in {time.time() - t0:.1f}s)"
    )
    if val_dir.is_dir():
        verify_linear_accuracy(target, val_dir)
        if before_metrics is not None:
            after_metrics = evaluate_linear_metrics(target, val_dir)
            _print_comparison(before_metrics, after_metrics)
    return target


def verify_validation_accuracy(weights_path: Path, val_dir: Path) -> Dict[str, float]:
    """Run YOLO inference over val/ subfolders and print per-class validation accuracy."""
    from ultralytics import YOLO

    model = YOLO(str(weights_path))
    per_class_acc: Dict[str, float] = {}
    total_correct = 0
    total_images = 0

    print("\n=== YOLO Validation Accuracy Verification (val/) ===")
    for class_dir in sorted(p for p in val_dir.iterdir() if p.is_dir()):
        true_cls = class_dir.name
        images = [
            p for p in class_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS
        ]
        if not images:
            continue

        correct = 0
        for img_path in images:
            res = model(str(img_path), imgsz=224, verbose=False)[0]
            pred_idx = int(res.probs.top1)
            pred_cls = str(res.names[pred_idx])
            if pred_cls == true_cls:
                correct += 1

        acc = (correct / len(images)) * 100.0
        per_class_acc[true_cls] = acc
        total_correct += correct
        total_images += len(images)
        print(f"  {true_cls:14s}: {correct:2d}/{len(images):2d} ({acc:6.2f}%)")

    overall = (total_correct / total_images * 100.0) if total_images else 0.0
    print(f"  {'OVERALL':14s}: {total_correct:2d}/{total_images:2d} ({overall:6.2f}%)")
    print("==================================================\n")
    return per_class_acc


def ensure_trained_model(
    weights_path: Optional[Path] = None,
    data_dir: Optional[Path] = None,
    epochs: int = 35,
    imgsz: int = 224,
    force: bool = False,
) -> Path:
    """Train YOLO11n-cls on the local helmet/no_helmet/special_case dataset if best.pt is missing or forced."""
    target_weights = Path(weights_path) if weights_path else DEFAULT_WEIGHTS
    dataset_root = Path(data_dir) if data_dir else resolve_dataset_dir()

    if target_weights.is_file() and not force:
        return target_weights

    print(f"[train_model] Training YOLO('yolo11n-cls.pt') on '{dataset_root}'...")
    from ultralytics import YOLO

    base_model = YOLO("yolo11n-cls.pt")
    results = base_model.train(
        data=str(dataset_root),
        epochs=epochs,
        imgsz=imgsz,
        batch=16,
        project=str(BASE_DIR / "runs_cls"),
        name="helmet_cls",
        exist_ok=True,
    )

    save_dir = Path(results.save_dir) if hasattr(results, "save_dir") else (BASE_DIR / "runs_cls" / "helmet_cls")
    trained_best = save_dir / "weights" / "best.pt"
    if not trained_best.is_file():
        trained_best = save_dir / "weights" / "last.pt"
    if not trained_best.is_file():
        raise FileNotFoundError(f"Expected trained weights not found under {save_dir / 'weights'}")

    shutil.copy2(trained_best, target_weights)
    print(f"[train_model] Saved trained weights to: {target_weights}")

    verify_validation_accuracy(target_weights, dataset_root / "val")
    return target_weights


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train frozen EfficientNet-B0 + regularized linear head on datasets/train/."
    )
    parser.add_argument("--augment-mode", choices=AUGMENT_MODES, default="mild_geom+headcrop")
    parser.add_argument("--class-weight-power", type=float, default=0.50)
    parser.add_argument("--weight-decay", type=float, default=0.10)
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--dropout", type=float, default=0.20)
    parser.add_argument("--epochs", type=int, default=240)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--compare", action="store_true", help="Compare existing weights vs newly trained weights on val/.")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    ensure_linear_classifier(
        force=True,
        augment_mode=args.augment_mode,
        class_weight_power=args.class_weight_power,
        weight_decay=args.weight_decay,
        label_smoothing=args.label_smoothing,
        dropout=args.dropout,
        epochs=args.epochs,
        lr=args.lr,
        seed=args.seed,
        compare_baseline=args.compare,
    )
