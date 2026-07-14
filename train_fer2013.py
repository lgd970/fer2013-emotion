"""
FER2013 Facial Expression Recognition Training Script
=====================================================
Checkpoint-resume capable, GPU-accelerated (CUDA/MPS/CPU).
Supports ResNet18 transfer learning and custom CNN.

Usage:
  python train_fer2013.py                    # new training or auto-resume
  python train_fer2013.py --resume           # force resume
  python train_fer2013.py --no-resume        # force fresh training
  python train_fer2013.py --model cnn        # custom CNN
  python train_fer2013.py --batch-size 128
"""

import os
import sys
import time
import copy
import json
import argparse
from pathlib import Path

sys.stdout.reconfigure(line_buffering=True)

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
from sklearn.metrics import (
    classification_report, confusion_matrix, f1_score,
    precision_recall_fscore_support,
)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

print("All imports successful!", flush=True)

# ============================================================
# Constants
# ============================================================
EMOTION_CLASSES = [
    "angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"
]
NUM_CLASSES = len(EMOTION_CLASSES)

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


# ============================================================
# CLI arguments
# ============================================================
def parse_args():
    parser = argparse.ArgumentParser(
        description="FER2013 Face Expression Recognition (checkpoint-resume)"
    )
    parser.add_argument("--model", type=str, default="resnet18",
                        choices=["resnet18", "cnn"])
    parser.add_argument("--data-dir", type=str, default=".")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--no-augment", action="store_true")
    parser.add_argument("--resume", action="store_true", default=None)
    parser.add_argument("--no-resume", action="store_true", default=None)
    return parser.parse_args()


# ============================================================
# Data loading (no full-dataset triggering for class counts)
# ============================================================
def get_transforms(img_size, augment):
    if augment:
        return transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.RandomAffine(degrees=0, translate=(0.1, 0.1),
                                    scale=(0.9, 1.1), shear=5),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            transforms.RandomErasing(p=0.2, scale=(0.02, 0.15)),
        ])
    else:
        return transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])


def get_dataloaders(args):
    train_dir = os.path.join(args.data_dir, "train")
    test_dir = os.path.join(args.data_dir, "test")

    print(f"Loading train from: {os.path.abspath(train_dir)}", flush=True)
    train_dataset = datasets.ImageFolder(
        train_dir,
        transform=get_transforms(args.img_size, augment=not args.no_augment),
    )
    print(f"Loading test  from: {os.path.abspath(test_dir)}", flush=True)
    test_dataset = datasets.ImageFolder(
        test_dir,
        transform=get_transforms(args.img_size, augment=False),
    )

    print(f"Class mapping: {train_dataset.class_to_idx}", flush=True)
    print(f"Train samples: {len(train_dataset)}", flush=True)
    print(f"Test  samples: {len(test_dataset)}", flush=True)

    # Fast class counting via .targets (no image loading)
    class_counts = np.bincount(train_dataset.targets, minlength=NUM_CLASSES)
    print("\nTrain class distribution:", flush=True)
    for i, name in enumerate(EMOTION_CLASSES):
        print(f"  {name:10s}: {int(class_counts[i]):>6d}", flush=True)

    pin_memory = torch.cuda.is_available()
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=pin_memory, drop_last=True,
    )
    test_loader = DataLoader(
        test_dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=pin_memory,
    )

    return train_loader, test_loader, class_counts


# ============================================================
# Model definitions
# ============================================================
class CustomCNN(nn.Module):
    def __init__(self, num_classes=7):
        super().__init__()
        self.block1 = self._make_block(3, 32)
        self.block2 = self._make_block(32, 64)
        self.block3 = self._make_block(64, 128)
        self.block4 = self._make_block(128, 256)
        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 256), nn.ReLU(inplace=True), nn.Dropout(0.5),
            nn.Linear(256, 128), nn.ReLU(inplace=True), nn.Dropout(0.5),
            nn.Linear(128, num_classes),
        )

    def _make_block(self, in_c, out_c):
        return nn.Sequential(
            nn.Conv2d(in_c, out_c, 3, padding=1), nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_c, out_c, 3, padding=1), nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2), nn.Dropout2d(0.25),
        )

    def forward(self, x):
        for block in [self.block1, self.block2, self.block3, self.block4]:
            x = block(x)
        return self.classifier(self.avg_pool(x))


def build_model(args):
    if args.model == "resnet18":
        print("Model: ResNet18 (transfer learning, ImageNet pre-trained)", flush=True)
        model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        for param in model.parameters():
            param.requires_grad = False
        num_features = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(num_features, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, NUM_CLASSES),
        )
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in model.parameters())
        print(f"Params: {total:,} total | {trainable:,} trainable ({100*trainable/total:.1f}%)", flush=True)
    else:
        print("Model: Custom CNN", flush=True)
        model = CustomCNN(num_classes=NUM_CLASSES)
        total = sum(p.numel() for p in model.parameters())
        print(f"Params: {total:,}", flush=True)
    return model


# ============================================================
# Training utilities
# ============================================================
def get_device():
    if torch.cuda.is_available():
        device = torch.device("cuda")
        mem_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"Device: GPU - {torch.cuda.get_device_name(0)} ({mem_gb:.1f} GB)", flush=True)
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
        print("Device: Apple MPS", flush=True)
    else:
        device = torch.device("cpu")
        print("Device: CPU (slow)", flush=True)
    return device


def get_class_weights(class_counts):
    total = class_counts.sum()
    weights = total / (len(class_counts) * class_counts + 1e-6)
    weights = weights / weights.sum() * len(class_counts)
    return torch.FloatTensor(weights)


class EarlyStopping:
    def __init__(self, patience=10, min_delta=1e-4):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_score = None
        self.early_stop = False

    def __call__(self, score):
        if self.best_score is None:
            self.best_score = score
        elif score < self.best_score + self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.counter = 0

    def state_dict(self):
        return {"counter": self.counter, "best_score": self.best_score}

    def load_state_dict(self, d):
        self.counter = d.get("counter", 0)
        self.best_score = d.get("best_score", None)


# ============================================================
# Checkpoint save / load (resume support)
# ============================================================
def find_latest_checkpoint(checkpoint_dir):
    path = Path(checkpoint_dir) / "latest_checkpoint.pth"
    return str(path) if path.exists() else None


def save_checkpoint(path, epoch, model, optimizer, scheduler, early_stopping,
                    history, best_val_acc, val_acc, val_loss, args):
    torch.save({
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "early_stopping_state": early_stopping.state_dict(),
        "history": history,
        "best_val_acc": best_val_acc,
        "val_acc": val_acc,
        "val_loss": val_loss,
        "args": vars(args),
    }, path)


def load_checkpoint(path, model, optimizer, scheduler, early_stopping, device):
    print(f"\nResuming from checkpoint: {path}", flush=True)
    ckpt = torch.load(path, map_location=device, weights_only=False)

    model.load_state_dict(ckpt["model_state_dict"])
    optimizer.load_state_dict(ckpt["optimizer_state_dict"])

    if "scheduler_state_dict" in ckpt:
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])

    if "early_stopping_state" in ckpt:
        early_stopping.load_state_dict(ckpt["early_stopping_state"])

    history = ckpt.get("history", {
        "train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [],
    })
    best_val_acc = ckpt.get("best_val_acc", ckpt.get("val_acc", 0.0))
    start_epoch = ckpt["epoch"]

    print(f"  Completed: {start_epoch} epochs", flush=True)
    print(f"  Val Acc: {ckpt['val_acc']*100:.2f}%", flush=True)
    print(f"  Best Val Acc: {best_val_acc*100:.2f}%", flush=True)
    print(f"  EarlyStopping counter: {early_stopping.counter}", flush=True)

    return start_epoch, history, best_val_acc


# ============================================================
# Train / Eval
# ============================================================
def train_one_epoch(model, train_loader, criterion, optimizer, device, epoch):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for batch_idx, (images, labels) in enumerate(train_loader):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

        if (batch_idx + 1) % 50 == 0:
            print(f"  Batch [{batch_idx+1}/{len(train_loader)}] "
                  f"Loss: {loss.item():.4f}  Acc: {100.*correct/total:.2f}%", flush=True)

    return running_loss / total, correct / total


def evaluate(model, test_loader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    return (
        running_loss / total,
        correct / total,
        np.array(all_preds),
        np.array(all_labels),
    )


def unfreeze_model(model, epoch):
    if epoch == 5:
        for param in model.layer4.parameters():
            param.requires_grad = True
        print("  -> Unfrozen layer4", flush=True)
    elif epoch == 10:
        for param in model.layer3.parameters():
            param.requires_grad = True
        print("  -> Unfrozen layer3", flush=True)
    elif epoch == 15:
        for param in model.parameters():
            param.requires_grad = True
        print("  -> Unfrozen all layers (fine-tune mode)", flush=True)


# ============================================================
# Evaluation & visualization
# ============================================================
def save_results(all_preds, all_labels, train_losses, train_accs,
                 val_losses, val_accs, args, start_epoch=0):
    results_dir = Path(args.data_dir) / "results"
    results_dir.mkdir(exist_ok=True)

    print("\n" + "=" * 60, flush=True)
    print("Saving evaluation results...", flush=True)

    # 1. Classification report
    report_str = classification_report(
        all_labels, all_preds, target_names=EMOTION_CLASSES, digits=4,
    )
    report_path = results_dir / "classification_report.txt"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("FER2013 Facial Expression Recognition - Classification Report\n")
        f.write(f"Model: {args.model}\n")
        f.write(f"Test samples: {len(all_labels)}\n")
        f.write("=" * 60 + "\n\n")
        f.write(report_str)

    macro_f1 = f1_score(all_labels, all_preds, average="macro")
    weighted_f1 = f1_score(all_labels, all_preds, average="weighted")
    overall_acc = (all_preds == all_labels).mean()

    print(f"Overall Accuracy: {overall_acc*100:.2f}%", flush=True)
    print(f"Macro F1:         {macro_f1:.4f}", flush=True)
    print(f"Weighted F1:      {weighted_f1:.4f}", flush=True)
    print(f"Report saved: {report_path}", flush=True)

    # 2. Confusion matrix
    cm = confusion_matrix(all_labels, all_preds)
    cm_norm = cm.astype("float") / cm.sum(axis=1, keepdims=True)

    fig, axes = plt.subplots(1, 2, figsize=(20, 8))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=EMOTION_CLASSES, yticklabels=EMOTION_CLASSES, ax=axes[0])
    axes[0].set_title("Confusion Matrix (Count)", fontsize=14)
    axes[0].set_xlabel("Predicted")
    axes[0].set_ylabel("True")
    axes[0].tick_params(axis="x", rotation=45)

    sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap="Blues",
                xticklabels=EMOTION_CLASSES, yticklabels=EMOTION_CLASSES, ax=axes[1])
    axes[1].set_title("Confusion Matrix (Normalized)", fontsize=14)
    axes[1].set_xlabel("Predicted")
    axes[1].set_ylabel("True")
    axes[1].tick_params(axis="x", rotation=45)

    plt.suptitle(f"FER2013 Confusion Matrix - {args.model.upper()}", fontsize=16, y=1.02)
    plt.tight_layout()
    plt.savefig(results_dir / "confusion_matrix.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Confusion matrix saved: {results_dir / 'confusion_matrix.png'}", flush=True)

    # 3. Training curves
    if len(train_losses) > 1:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
        epochs_x = range(start_epoch + 1, start_epoch + len(train_losses) + 1)

        ax1.plot(epochs_x, train_losses, label="Train Loss", color="#2196F3", linewidth=2)
        ax1.plot(epochs_x, val_losses, label="Val Loss", color="#FF5722", linewidth=2)
        ax1.set_xlabel("Epoch", fontsize=12)
        ax1.set_ylabel("Loss", fontsize=12)
        ax1.set_title("Training & Validation Loss", fontsize=14)
        ax1.legend(fontsize=11)
        ax1.grid(True, alpha=0.3)

        ax2.plot(epochs_x, train_accs, label="Train Acc", color="#2196F3", linewidth=2)
        ax2.plot(epochs_x, val_accs, label="Val Acc", color="#FF5722", linewidth=2)
        ax2.set_xlabel("Epoch", fontsize=12)
        ax2.set_ylabel("Accuracy", fontsize=12)
        ax2.set_title("Training & Validation Accuracy", fontsize=14)
        ax2.legend(fontsize=11)
        ax2.grid(True, alpha=0.3)

        plt.suptitle(f"Training Curves - {args.model.upper()}", fontsize=16)
        plt.tight_layout()
        plt.savefig(results_dir / "training_curves.png", dpi=150, bbox_inches="tight")
        plt.close()
        print(f"Training curves saved: {results_dir / 'training_curves.png'}", flush=True)

    # 4. Per-class F1 bar chart
    precision, recall, f1_per, support = precision_recall_fscore_support(
        all_labels, all_preds, average=None,
    )

    fig, ax = plt.subplots(figsize=(10, 6))
    colors = plt.cm.Set2(np.linspace(0, 1, NUM_CLASSES))
    bars = ax.bar(EMOTION_CLASSES, f1_per, color=colors, edgecolor="black", linewidth=0.5)
    for bar, val in zip(bars, f1_per):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                f"{val:.4f}", ha="center", va="bottom", fontsize=11, fontweight="bold")
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("F1 Score", fontsize=13)
    ax.set_title(f"Per-Class F1 - {args.model.upper()} (Macro F1 = {macro_f1:.4f})", fontsize=14)
    ax.axhline(y=macro_f1, color="red", linestyle="--", alpha=0.7,
               label=f"Macro F1 = {macro_f1:.4f}")
    ax.legend(fontsize=11)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(results_dir / "per_class_f1.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"F1 chart saved: {results_dir / 'per_class_f1.png'}", flush=True)

    # 5. Sample predictions
    _save_sample_predictions(all_preds, all_labels, args, results_dir)
    print(f"\nAll results saved to: {results_dir}", flush=True)


def _save_sample_predictions(all_preds, all_labels, args, results_dir):
    test_dir = Path(args.data_dir) / "test"
    test_dataset = datasets.ImageFolder(
        str(test_dir),
        transform=transforms.Compose([
            transforms.Resize((args.img_size, args.img_size)),
            transforms.ToTensor(),
        ]),
    )

    correct_idx = np.where(all_preds == all_labels)[0]
    wrong_idx = np.where(all_preds != all_labels)[0]
    n_samples = min(8, len(correct_idx), len(wrong_idx))
    if n_samples == 0:
        print("  Skipping sample display (not enough samples)", flush=True)
        return

    np.random.seed(42)
    correct_samples = np.random.choice(correct_idx, n_samples, replace=False)
    wrong_samples = np.random.choice(wrong_idx, n_samples, replace=False)

    fig, axes = plt.subplots(2, n_samples, figsize=(n_samples * 3, 6))
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)

    for i, idx in enumerate(correct_samples):
        img, true_label = test_dataset[idx]
        img_display = (img * std + mean).clamp(0, 1).permute(1, 2, 0).numpy()
        axes[0, i].imshow(img_display)
        axes[0, i].set_title(
            f"OK: {EMOTION_CLASSES[true_label]}",
            color="green", fontsize=10, fontweight="bold",
        )
        axes[0, i].axis("off")

    for i, idx in enumerate(wrong_samples):
        img, true_label = test_dataset[idx]
        pred_label = all_preds[idx]
        img_display = (img * std + mean).clamp(0, 1).permute(1, 2, 0).numpy()
        axes[1, i].imshow(img_display)
        axes[1, i].set_title(
            f"ERR pred:{EMOTION_CLASSES[pred_label]} true:{EMOTION_CLASSES[true_label]}",
            color="red", fontsize=8, fontweight="bold",
        )
        axes[1, i].axis("off")

    axes[0, 0].set_ylabel("Correct", fontsize=12, fontweight="bold", color="green")
    axes[1, 0].set_ylabel("Wrong", fontsize=12, fontweight="bold", color="red")
    plt.suptitle(f"Sample Predictions - {args.model.upper()}", fontsize=14)
    plt.tight_layout()
    plt.savefig(results_dir / "sample_predictions.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Sample predictions saved: {results_dir / 'sample_predictions.png'}", flush=True)


# ============================================================
# Main training flow
# ============================================================
def main():
    args = parse_args()
    checkpoint_dir = Path(args.data_dir) / "checkpoints"
    checkpoint_dir.mkdir(exist_ok=True)

    # --- Determine resume ---
    latest_path = find_latest_checkpoint(checkpoint_dir)
    resume = args.resume
    if resume is None and not args.no_resume:
        resume = latest_path is not None  # auto-resume by default

    # --- Device ---
    device = get_device()

    # --- Seed ---
    torch.manual_seed(42)
    np.random.seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
        torch.backends.cudnn.benchmark = True

    # --- Data ---
    print("\n[1/5] Loading data...", flush=True)
    train_loader, test_loader, class_counts = get_dataloaders(args)

    # --- Model ---
    print("\n[2/5] Building model...", flush=True)
    model = build_model(args).to(device)

    # --- Loss / Optimizer / Scheduler ---
    class_weights = get_class_weights(class_counts).to(device)
    print(f"Class weights: {dict(zip(EMOTION_CLASSES, [f'{w:.3f}' for w in class_weights.cpu()]))}")
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    if args.model == "resnet18":
        optimizer = optim.Adam(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=args.lr, weight_decay=1e-4,
        )
    else:
        optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)

    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=5, min_lr=1e-7,
    )
    early_stopping = EarlyStopping(patience=args.patience)

    # --- Resume or start fresh ---
    start_epoch = 0
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val_acc = 0.0

    if resume and latest_path:
        start_epoch, history, best_val_acc = load_checkpoint(
            latest_path, model, optimizer, scheduler, early_stopping, device,
        )
        # Re-apply unfreeze for already-completed epochs
        if args.model == "resnet18" and start_epoch >= 5:
            for ep in range(6, start_epoch + 1):
                unfreeze_model(model, ep)
        # Rebuild optimizer with correct param groups
        trainable = [p for p in model.parameters() if p.requires_grad]
        optimizer = optim.Adam(trainable, lr=args.lr, weight_decay=1e-4)
        try:
            ckpt = torch.load(latest_path, map_location=device, weights_only=False)
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        except Exception:
            print("  WARNING: optimizer state restore failed, using fresh state", flush=True)
    else:
        print("\nStarting fresh training", flush=True)

    # --- Training loop ---
    print(f"\n[3/5] Training: Epoch {start_epoch+1} -> {args.epochs}", flush=True)
    start_time = time.time()

    for epoch in range(start_epoch, args.epochs):
        epoch_start = time.time()
        print(f"\n{'='*50}", flush=True)
        print(f"Epoch [{epoch+1}/{args.epochs}]", flush=True)
        print(f"{'='*50}", flush=True)

        # Progressive unfreezing
        if args.model == "resnet18":
            unfreeze_model(model, epoch + 1)
            if epoch + 1 in [5, 10, 15]:
                trainable_params = [p for p in model.parameters() if p.requires_grad]
                optimizer = optim.Adam(trainable_params, lr=args.lr, weight_decay=1e-4)

        # Train
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device, epoch,
        )

        # Validate
        val_loss, val_acc, _, _ = evaluate(model, test_loader, criterion, device)

        # Log
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        elapsed = time.time() - epoch_start
        total_elapsed = (time.time() - start_time) / 60
        print(f"\n  Train Loss: {train_loss:.4f} | Train Acc: {train_acc*100:.2f}%", flush=True)
        print(f"  Val Loss:   {val_loss:.4f} | Val Acc:   {val_acc*100:.2f}%", flush=True)
        print(f"  Time: {elapsed:.1f}s | Total: {total_elapsed:.1f}min", flush=True)

        # LR schedule
        scheduler.step(val_acc)
        print(f"  LR: {optimizer.param_groups[0]['lr']:.2e}", flush=True)

        # Save best
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            print(f"  ** New best model! Val Acc: {val_acc*100:.2f}%", flush=True)

        # Save checkpoints
        save_checkpoint(
            checkpoint_dir / "latest_checkpoint.pth",
            epoch + 1, model, optimizer, scheduler, early_stopping,
            history, best_val_acc, val_acc, val_loss, args,
        )
        if val_acc >= best_val_acc:
            save_checkpoint(
                checkpoint_dir / "best_model.pth",
                epoch + 1, model, optimizer, scheduler, early_stopping,
                history, best_val_acc, val_acc, val_loss, args,
            )

        # Early stopping
        early_stopping(val_acc)
        if early_stopping.early_stop:
            print(f"\nEarly stopping triggered! No improvement for {args.patience} epochs.", flush=True)
            break

    total_time = (time.time() - start_time) / 60
    print(f"\nTraining finished! Total time: {total_time:.1f} min", flush=True)
    print(f"Best validation accuracy: {best_val_acc*100:.2f}%", flush=True)

    # --- Final evaluation ---
    print(f"\n[4/5] Running final evaluation...", flush=True)
    best_path = checkpoint_dir / "best_model.pth"
    if best_path.exists():
        ckpt = torch.load(best_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        print(f"Loaded best model (Epoch {ckpt['epoch']}, Val Acc: {ckpt['val_acc']*100:.2f}%)", flush=True)
    _, final_acc, all_preds, all_labels = evaluate(model, test_loader, criterion, device)
    print(f"Final test accuracy: {final_acc*100:.2f}%", flush=True)

    # --- Save results ---
    print(f"\n[5/5] Saving results...", flush=True)
    actual_start = start_epoch if history["train_loss"] else 0
    save_results(all_preds, all_labels, history["train_loss"], history["train_acc"],
                 history["val_loss"], history["val_acc"], args, actual_start)

    # Config JSON
    config_path = Path(args.data_dir) / "results" / "config.json"
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump({
            "model": args.model,
            "epochs_trained": len(history["train_loss"]),
            "best_val_acc": best_val_acc,
            "final_test_acc": final_acc,
            "macro_f1": f1_score(all_labels, all_preds, average="macro"),
            "weighted_f1": f1_score(all_labels, all_preds, average="weighted"),
            "training_time_minutes": total_time,
            "args": vars(args),
        }, f, indent=2)

    print("\n" + "=" * 60, flush=True)
    print("  TRAINING COMPLETE!", flush=True)
    print(f"  Best Val Acc:   {best_val_acc*100:.2f}%", flush=True)
    print(f"  Final Test Acc: {final_acc*100:.2f}%", flush=True)
    print(f"  Macro F1:       {f1_score(all_labels, all_preds, average='macro'):.4f}", flush=True)
    print(f"  Results:        {Path(args.data_dir) / 'results'}", flush=True)
    print(f"  Checkpoints:    {checkpoint_dir}", flush=True)
    print("=" * 60, flush=True)


if __name__ == "__main__":
    main()
