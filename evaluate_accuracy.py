"""
Accuracy Evaluation Script for SignSense AI (YOLOv5s)
Evaluates model/best.pt directly against ground-truth labels in Sign_language_data (3).zip
for both Validation and Test splits, prints full metrics, and saves a proof report
to results/accuracy_report.txt.
"""

import os
import sys
import zipfile
from collections import defaultdict
from datetime import datetime

import cv2
import numpy as np

from detector import SignLanguageDetector


def compute_iou(box_a, box_b):
    """Compute Intersection-over-Union between two [xmin, ymin, xmax, ymax] boxes."""
    ix1 = max(box_a[0], box_b[0])
    iy1 = max(box_a[1], box_b[1])
    ix2 = min(box_a[2], box_b[2])
    iy2 = min(box_a[3], box_b[3])

    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def evaluate_split(detector, zf, names_set, split, conf_thres=0.35, iou_thres=0.45):
    """Evaluate a single dataset split ('valid' or 'test') inside the dataset archive."""
    img_files = sorted(
        n for n in names_set
        if f"/{split}/images/" in n and n.lower().endswith((".jpg", ".jpeg", ".png"))
    )

    stats = {
        "split": split,
        "total": 0,
        "correct_top1": 0,
        "correct_conf": 0,
        "correct_iou50": 0,
        "missed": 0,
        "class_total": defaultdict(int),
        "class_correct": defaultdict(int),
        "errors": [],
    }

    for img_path in img_files:
        lbl_path = img_path.replace("/images/", "/labels/").rsplit(".", 1)[0] + ".txt"
        if lbl_path not in names_set:
            continue

        lbl_lines = [
            line.strip()
            for line in zf.read(lbl_path).decode("utf-8").splitlines()
            if line.strip()
        ]
        if not lbl_lines:
            continue

        parts = lbl_lines[0].split()
        gt_cls = int(parts[0])
        _, cx, cy, bw, bh = map(float, parts[:5])
        gt_name = detector.class_names[gt_cls]

        img_bytes = np.frombuffer(zf.read(img_path), np.uint8)
        img_bgr = cv2.imdecode(img_bytes, cv2.IMREAD_COLOR)
        if img_bgr is None:
            continue

        h, w = img_bgr.shape[:2]
        gt_box = [(cx - bw / 2.0) * w, (cy - bh / 2.0) * h, (cx + bw / 2.0) * w, (cy + bh / 2.0) * h]

        stats["total"] += 1
        stats["class_total"][gt_name] += 1

        # Run once at low threshold so we capture both Top-1 and thresholded accuracy
        _, preds, _ = detector.detect(img_bgr, conf_thres=0.01, iou_thres=iou_thres, img_size=416)
        if not preds:
            stats["missed"] += 1
            stats["errors"].append((os.path.basename(img_path), gt_name, "NONE", 0.0))
            continue

        preds_sorted = sorted(preds, key=lambda x: x["confidence"], reverse=True)
        if preds_sorted[0]["class_id"] == gt_cls:
            stats["correct_top1"] += 1

        preds_conf = [p for p in preds_sorted if p["confidence"] >= conf_thres]
        if not preds_conf:
            stats["missed"] += 1
            top = preds_sorted[0]
            stats["errors"].append((os.path.basename(img_path), gt_name, f"LOW({top['name']})", top["confidence"]))
            continue

        top_c = preds_conf[0]
        if top_c["class_id"] == gt_cls:
            stats["correct_conf"] += 1
            stats["class_correct"][gt_name] += 1
            pred_box = [top_c["xmin"], top_c["ymin"], top_c["xmax"], top_c["ymax"]]
            if compute_iou(gt_box, pred_box) >= 0.50:
                stats["correct_iou50"] += 1
        else:
            stats["errors"].append((os.path.basename(img_path), gt_name, top_c["name"], top_c["confidence"]))

    return stats


def format_split_summary(s, conf_thres):
    """Format a human-readable summary block for one evaluated split."""
    total = s["total"]
    top1_pct = (s["correct_top1"] / total * 100.0) if total else 0.0
    conf_pct = (s["correct_conf"] / total * 100.0) if total else 0.0
    iou_pct = (s["correct_iou50"] / total * 100.0) if total else 0.0

    lines = [
        f"--- {s['split'].upper()} SET ({total} images) ---",
        f"Top-1 Classification Accuracy (all confidences) : {top1_pct:.2f}% ({s['correct_top1']}/{total})",
        f"Classification Accuracy @ conf >= {conf_thres:.2f}          : {conf_pct:.2f}% ({s['correct_conf']}/{total})",
        f"Detection + Class Accuracy (IoU >= 0.50)        : {iou_pct:.2f}% ({s['correct_iou50']}/{total})",
        f"Missed Detections (below conf threshold)        : {s['missed']}",
    ]
    return "\n".join(lines)


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    zip_path = os.path.join(base_dir, "Sign_language_data (3).zip")
    report_path = os.path.join(base_dir, "results", "accuracy_report.txt")
    conf_thres = 0.35
    iou_thres = 0.45

    detector = SignLanguageDetector()
    report_lines = [
        "=" * 68,
        "SignSense AI - Model Accuracy Evaluation Proof",
        "=" * 68,
        f"Timestamp     : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"Model Weights : {detector.model_path}",
        f"Dataset       : {zip_path}",
        f"Settings      : img_size=416, conf_thres={conf_thres}, iou_thres={iou_thres}",
        "",
    ]

    with zipfile.ZipFile(zip_path, "r") as zf:
        names_set = set(zf.namelist())
        val_stats = evaluate_split(detector, zf, names_set, "valid", conf_thres, iou_thres)
        test_stats = evaluate_split(detector, zf, names_set, "test", conf_thres, iou_thres)

    report_lines.append(format_split_summary(test_stats, conf_thres))
    report_lines.append("")
    report_lines.append(format_split_summary(val_stats, conf_thres))
    report_lines.append("")

    combined_total = test_stats["total"] + val_stats["total"]
    combined_correct = test_stats["correct_conf"] + val_stats["correct_conf"]
    combined_iou50 = test_stats["correct_iou50"] + val_stats["correct_iou50"]
    combined_acc = (combined_correct / combined_total * 100.0) if combined_total else 0.0
    combined_iou_acc = (combined_iou50 / combined_total * 100.0) if combined_total else 0.0

    report_lines.extend([
        "--- OVERALL COMBINED ACCURACY (VALIDATION + TEST) ---",
        f"Total Evaluated Images                          : {combined_total}",
        f"Total Correct Predictions @ conf >= {conf_thres:.2f}        : {combined_correct}/{combined_total}",
        f"Overall Total Accuracy                          : {combined_acc:.2f}%",
        f"Overall Detection + Class Accuracy (IoU >= 0.50): {combined_iou_acc:.2f}%",
        "",
        "--- TEST SET MISCLASSIFIED CASES ---",
    ])

    for fname, gt, pred, conf in test_stats["errors"]:
        report_lines.append(f"  {gt:>5} -> {pred:<5} (conf={conf:.4f}) | {fname}")

    report_lines.append("")
    report_lines.append("--- TEST SET PER-CLASS ACCURACY (36 CLASSES) ---")
    for cls_name in detector.class_names:
        c_tot = test_stats["class_total"][cls_name]
        c_cor = test_stats["class_correct"][cls_name]
        pct = (c_cor / c_tot * 100.0) if c_tot else 0.0
        report_lines.append(f"  {cls_name:<6}: {pct:6.2f}% ({c_cor}/{c_tot})")

    report_text = "\n".join(report_lines)
    os.makedirs(os.path.dirname(report_path), exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report_text + "\n")

    print(report_text)
    print(f"\nReport saved to: {report_path}")


if __name__ == "__main__":
    main()
