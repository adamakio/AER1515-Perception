import os
import cv2
import numpy as np

# ----------------------------------------------------------------------
# Hyperparameters
# ----------------------------------------------------------------------
# How much to enlarge the YOLO box on each side (as a fraction of width/height)
ENLARGE_FRAC = 0.001

# Inner core (fraction of box) used to estimate object depth
INNER_CORE_FRAC = 0.7

# Depth tolerances
ABS_DEPTH_TOL = 2.5     # meters
REL_DEPTH_TOL = 0.05    # 5% of depth

# Morphological cleanup
MORPH_KERNEL_SIZE = 3


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------
def load_depth_png(path: str) -> np.ndarray:
    """
    Load a 16-bit PNG depth image saved as depth * 256 (similar to Part 1)
    and return depth in meters as float32.
    """
    depth_raw = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if depth_raw is None:
        raise FileNotFoundError(f"Could not read depth image: {path}")
    depth = depth_raw.astype(np.float32) / 256.0
    return depth


def load_kitti_car_boxes(label_path: str):
    """
    Load KITTI-style label file and return a list of normalized car bounding boxes:
    each box is (x1, y1, x2, y2) in pixel coordinates with x1 <= x2, y1 <= y2.

    We only keep objects with class 'Car'.
    """
    boxes = []
    if not os.path.exists(label_path):
        return boxes

    with open(label_path, "r") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 8:
                continue
            obj_type = parts[0]
            if obj_type != "Car":
                continue

            # KITTI-like: ... bbox_left bbox_top bbox_right bbox_bottom ...
            x1 = float(parts[4])
            y1 = float(parts[5])
            x2 = float(parts[6])
            y2 = float(parts[7])

            # --- Normalize so that x1 <= x2, y1 <= y2 (fixes test labels) ---
            x_left   = min(x1, x2)
            x_right  = max(x1, x2)
            y_top    = min(y1, y2)
            y_bottom = max(y1, y2)

            boxes.append((x_left, y_top, x_right, y_bottom))

    return boxes


def compute_object_depth(depth: np.ndarray, box, inner_frac: float = INNER_CORE_FRAC):
    """
    Compute a robust estimate of object depth inside the bounding box.

    We use a shrunk inner core of the box to avoid boundaries/background,
    then take the median of valid depths. If the core has no valid depth,
    we fall back to using the entire box.
    """
    H, W = depth.shape
    x1, y1, x2, y2 = box

    # Clip to image
    x1 = int(max(0, min(W - 1, x1)))
    x2 = int(max(0, min(W, x2)))
    y1 = int(max(0, min(H - 1, y1)))
    y2 = int(max(0, min(H, y2)))

    if x2 <= x1 or y2 <= y1:
        return None

    w = x2 - x1
    h = y2 - y1
    if w < 5 or h < 5:
        return None

    # --------- First try inner core ---------
    core_w = int(w * inner_frac)
    core_h = int(h * inner_frac)
    core_x1 = x1 + (w - core_w) // 2
    core_y1 = y1 + (h - core_h) // 2
    core_x2 = core_x1 + core_w
    core_y2 = core_y1 + core_h

    core_x1 = max(0, min(W - 1, core_x1))
    core_x2 = max(0, min(W, core_x2))
    core_y1 = max(0, min(H - 1, core_y1))
    core_y2 = max(0, min(H, core_y2))

    patch = depth[core_y1:core_y2, core_x1:core_x2]
    valid = patch > 0.0
    vals = patch[valid]

    # --------- Fallback: if inner core has no depth, use full box ---------
    if vals.size == 0:
        patch = depth[y1:y2, x1:x2]
        valid = patch > 0.0
        vals = patch[valid]
        if vals.size == 0:
            return None

    z_med = float(np.median(vals))
    return z_med


def segment_single_car(depth: np.ndarray,
                       box,
                       z_obj: float,
                       enlarge_frac: float = ENLARGE_FRAC,
                       abs_tol: float = ABS_DEPTH_TOL,
                       rel_tol: float = REL_DEPTH_TOL,
                       kernel_size: int = MORPH_KERNEL_SIZE):
    """
    Given depth map, a bounding box, and object depth z_obj,
    return a binary mask (uint8) for that box:
      1 = car pixel, 0 = non-car (within the box region only).
    """
    H, W = depth.shape
    x1, y1, x2, y2 = box

    # Enlarge box slightly to avoid cropping off parts of the car
    w = x2 - x1
    h = y2 - y1
    dx = int(enlarge_frac * w)
    dy = int(enlarge_frac * h)

    ex1 = int(max(0, min(W - 1, x1 - dx)))
    ex2 = int(max(0, min(W,     x2 + dx)))
    ey1 = int(max(0, min(H - 1, y1 - dy)))
    ey2 = int(max(0, min(H,     y2 + dy)))

    if ex2 <= ex1 or ey2 <= ey1:
        return None, None

    patch = depth[ey1:ey2, ex1:ex2]
    valid = patch > 0.0

    valid_vals = patch[valid]
    if valid_vals.size == 0:
        return None, None

    local_std = float(np.std(valid_vals))

    # combine absolute, relative and variance-based tolerances
    tol = max(
        abs_tol,          # at least this many meters
        rel_tol * z_obj,  # allow wider band for far cars
        1.5 * local_std   # account for local depth noise
    )
    tol = min(tol, 6.0)   # safety cap so it doesn't blow up

    diff = patch - z_obj
    car_mask = (
        valid 
        & (diff >= -tol)
        & (diff <= 0.7 * tol)  # slightly biased toward closer points
    ).astype(np.uint8)

    # Keep largest connected component (removes stray bits)
    if np.count_nonzero(car_mask) > 0:
        comp_img = (car_mask * 255).astype(np.uint8)
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
            comp_img, connectivity=8
        )
        if num_labels > 1:
            areas = stats[1:, cv2.CC_STAT_AREA]
            largest = 1 + np.argmax(areas)
            car_mask = (labels == largest).astype(np.uint8)

    # Morphological cleanup
    if kernel_size > 1:
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (kernel_size, kernel_size)
        )
        car_mask = cv2.morphologyEx(car_mask, cv2.MORPH_CLOSE, kernel, iterations=2)

    return car_mask, (ex1, ey1, ex2, ey2)


def evaluate_segmentation(pred_mask: np.ndarray, gt_mask: np.ndarray):
    """
    Pixel-level precision/recall:
      car pixel in prediction:  pred == 0
      car pixel in GT:          gt < 255
    """
    if gt_mask.ndim == 3:
        gt_mask = gt_mask[..., 0]

    pred_car = (pred_mask == 0)
    gt_car   = (gt_mask < 255)

    tp = np.logical_and(pred_car, gt_car).sum()
    fp = np.logical_and(pred_car, np.logical_not(gt_car)).sum()
    fn = np.logical_and(np.logical_not(pred_car), gt_car).sum()

    return tp, fp, fn


# ----------------------------------------------------------------------
# Main processing
# ----------------------------------------------------------------------
def process_split(split="train"):
    base_dir   = os.path.join("data", split)
    depth_dir  = os.path.join(base_dir, "est_depth")
    label_dir  = os.path.join(base_dir, "est_labels")
    seg_out_dir = os.path.join(base_dir, "est_segmentation_classic")
    os.makedirs(seg_out_dir, exist_ok=True)

    if split == "train":
        gt_seg_dir = os.path.join(base_dir, "gt_segmentation")
    else:
        gt_seg_dir = None

    # Image indices
    if split == "train":
        indices = range(1, 11)      # 000001–000010
    elif split == "test":
        indices = range(11, 16)     # 000011–000015
    else:
        raise ValueError("Invalid split: must be 'train' or 'test'.")

    total_tp = total_fp = total_fn = 0

    for idx in indices:
        sample_name = f"{idx:06d}"
        print(f"Processing {split} image {sample_name}...")

        depth_path = os.path.join(depth_dir, sample_name + ".png")
        label_path = os.path.join(label_dir, sample_name + ".txt")
        seg_out_path = os.path.join(seg_out_dir, sample_name + "_classic.png")

        depth = load_depth_png(depth_path)
        H, W = depth.shape

        boxes = load_kitti_car_boxes(label_path)
        print(f"  Found {len(boxes)} car boxes.")

        # Start with all non-car (255)
        pred_seg = np.full((H, W), 255, dtype=np.uint8)

        for box in boxes:
            z_obj = compute_object_depth(depth, box)
            if z_obj is None or z_obj <= 0.0:
                continue

            car_mask_box, (ex1, ey1, ex2, ey2) = segment_single_car(
                depth, box, z_obj
            )
            if car_mask_box is None:
                continue

            patch = pred_seg[ey1:ey2, ex1:ex2]
            patch[car_mask_box == 1] = 0
            pred_seg[ey1:ey2, ex1:ex2] = patch

        cv2.imwrite(seg_out_path, pred_seg)

        if gt_seg_dir is not None:
            gt_path = os.path.join(gt_seg_dir, sample_name + ".png")
            gt_mask = cv2.imread(gt_path, cv2.IMREAD_UNCHANGED)
            if gt_mask is None:
                raise FileNotFoundError(f"Missing GT segmentation: {gt_path}")
            tp, fp, fn = evaluate_segmentation(pred_seg, gt_mask)
            total_tp += tp
            total_fp += fp
            total_fn += fn

    if gt_seg_dir is not None:
        precision = total_tp / (total_tp + total_fp + 1e-8)
        recall    = total_tp / (total_tp + total_fn + 1e-8)
        f1        = 2 * precision * recall / (precision + recall + 1e-8)

        print("========== Segmentation evaluation (pixel-level) ==========")
        print(f"True positives: {total_tp}")
        print(f"False positives: {total_fp}")
        print(f"False negatives: {total_fn}")
        print(f"Precision: {precision:.3f}")
        print(f"Recall:    {recall:.3f}")
        print(f"F1 score:  {f1:.3f}")


if __name__ == "__main__":
    # Change to 'test' to generate masks for the test set
    SPLIT = "train"
    process_split(SPLIT)
