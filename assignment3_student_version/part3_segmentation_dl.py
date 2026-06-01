import os
import cv2
import numpy as np
import torch
from torchvision import transforms
from torchvision.models.detection import maskrcnn_resnet50_fpn

# -------------------- Config / hyper-params --------------------
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# COCO category id for "car"
CAR_CLASS_ID = 3

# Thresholds for Mask R-CNN outputs
SCORE_TH = 0.5       # instance confidence
MASK_TH  = 0.3       # <- more permissive than 0.5

# --------------------------------------------------------------


def load_kitti_car_boxes(label_path):
    """Load KITTI-style est_labels and return list of car boxes."""
    boxes = []
    if not os.path.exists(label_path):
        return boxes
    with open(label_path, "r") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 8:
                continue
            if parts[0] != "Car":
                continue
            x1 = float(parts[4])
            y1 = float(parts[5])
            x2 = float(parts[6])
            y2 = float(parts[7])
            boxes.append((x1, y1, x2, y2))
    return boxes


def build_yolo_mask(h, w, boxes):
    mask = np.zeros((h, w), dtype=np.uint8)
    for (x1, y1, x2, y2) in boxes:
        x1 = int(np.clip(x1, 0, w - 1))
        x2 = int(np.clip(x2, 0, w))
        y1 = int(np.clip(y1, 0, h - 1))
        y2 = int(np.clip(y2, 0, h))
        if x2 > x1 and y2 > y1:
            mask[y1:y2, x1:x2] = 1
    return mask


def evaluate_segmentation(pred_mask, gt_mask):
    """
    Pixel-level precision/recall.

    pred_mask: 0   = car, 255 = background
    gt_mask:   background = 255, car pixels < 255
    (matches the observed GT: values {0,1,2,255} with 255 dominant)
    """

    # Boolean masks
    gt_car   = (gt_mask < 255)
    pred_car = (pred_mask == 0)

    tp = np.logical_and(pred_car, gt_car).sum()
    fp = np.logical_and(pred_car, np.logical_not(gt_car)).sum()
    fn = np.logical_and(np.logical_not(pred_car), gt_car).sum()

    return tp, fp, fn



def main(split="train"):
    base_dir    = os.path.join("data", split)
    img_dir     = os.path.join(base_dir, "left")
    label_dir   = os.path.join(base_dir, "est_labels")
    seg_out_dir = os.path.join(base_dir, "est_segmentation")
    os.makedirs(seg_out_dir, exist_ok=True)

    if split == "train":
        gt_seg_dir = os.path.join(base_dir, "gt_segmentation")
    else:
        gt_seg_dir = None

    if split == "train":
        indices = range(1, 11)      # 000001–000010
    elif split == "test":
        indices = range(11, 16)     # 000011–000015
    else:
        raise ValueError("split must be 'train' or 'test'")

    print("Loading Mask R-CNN (COCO-pretrained) on", DEVICE)
    model = maskrcnn_resnet50_fpn(weights="COCO_V1")
    model.to(DEVICE)
    model.eval()

    to_tensor = transforms.ToTensor()

    total_tp = total_fp = total_fn = 0

    for idx in indices:
        sample_name = f"{idx:06d}"
        print(f"\nProcessing {split} image {sample_name}...")

        img_path     = os.path.join(img_dir, sample_name + ".png")
        label_path   = os.path.join(label_dir, sample_name + ".txt")
        seg_out_path = os.path.join(seg_out_dir, sample_name + ".png")

        img_bgr = cv2.imread(img_path, cv2.IMREAD_COLOR)
        if img_bgr is None:
            raise FileNotFoundError(img_path)
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        H, W, _ = img_rgb.shape

        # ---------- Mask R-CNN forward ----------
        with torch.no_grad():
            inp = to_tensor(img_rgb).to(DEVICE)
            pred = model([inp])[0]

        boxes  = pred["boxes"].cpu().numpy()
        labels = pred["labels"].cpu().numpy()
        scores = pred["scores"].cpu().numpy()
        masks  = pred["masks"].cpu().numpy()   # (N,1,H,W) probs

        pred_seg  = np.full((H, W), 255, dtype=np.uint8)
        car_union = np.zeros((H, W), dtype=np.uint8)

        n_cars_maskrcnn = 0
        for i in range(len(boxes)):
            if labels[i] != CAR_CLASS_ID:
                continue
            if scores[i] < SCORE_TH:
                continue
            n_cars_maskrcnn += 1
            m = masks[i, 0]               # (H,W)
            m_bin = (m >= MASK_TH).astype(np.uint8)
            car_union |= m_bin

        print(f"  Mask R-CNN car instances kept: {n_cars_maskrcnn}")
        print(f"  car_union unique values: {np.unique(car_union)}")

        # final seg: 0 = car, 255 = background
        pred_seg[car_union == 1] = 0
        print(f"  pred_seg unique values: {np.unique(pred_seg)}")

        cv2.imwrite(seg_out_path, pred_seg)

        if gt_seg_dir is not None:
            gt_path = os.path.join(gt_seg_dir, sample_name + ".png")
            gt_mask = cv2.imread(gt_path, cv2.IMREAD_UNCHANGED)
            if gt_mask is None:
                raise FileNotFoundError(gt_path)
            tp, fp, fn = evaluate_segmentation(pred_seg, gt_mask)
            total_tp += tp
            total_fp += fp
            total_fn += fn

    if gt_seg_dir is not None:
        precision = total_tp / (total_tp + total_fp + 1e-8)
        recall    = total_tp / (total_tp + total_fn + 1e-8)
        f1        = 2 * precision * recall / (precision + recall + 1e-8)
        print("\n========== Segmentation evaluation (pixel-level) ==========")
        print(f"True positives: {total_tp}")
        print(f"False positives: {total_fp}")
        print(f"False negatives: {total_fn}")
        print(f"Precision: {precision:.3f}")
        print(f"Recall:    {recall:.3f}")
        print(f"F1 score:  {f1:.3f}")


if __name__ == "__main__":
    SPLIT = "train"
    main(SPLIT)
