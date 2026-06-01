import os
import sys

import cv2
import numpy as np
import kitti_dataHandler
import matplotlib.pyplot as plt

# Choose whether to run on the training or test split
SPLIT = "train"  

# Maximum depth (m) – values beyond this are discarded (set to 0)
MAX_DEPTH = 80.0

# Minimum depth (m) – values below this are discarded (set to 0)
MIN_DEPTH = 0.1

def load_disparity(disp_path):
    """
    Load disparity image and convert from KITTI uint16*256 encoding
    to float32 disparity in pixels.
    """
    disp_raw = cv2.imread(disp_path, cv2.IMREAD_ANYDEPTH).astype(np.float32)
    disp = disp_raw / 256.0
    return disp


def compute_stereo_params(calib_path):
    """
    Use kitti_dataHandler utilities to get focal length and baseline
    from the calibration file.
    """
    # Read full frame calibration (P0–P3, rectification, etc.)
    frame_calib = kitti_dataHandler.read_frame_calib(calib_path)

    # Extract stereo calibration between left (P2) and right (P3) cameras
    stereo_calib = kitti_dataHandler.get_stereo_calibration(frame_calib.p2,
                                                            frame_calib.p3)
    f = float(stereo_calib.f)
    baseline = float(stereo_calib.baseline)

    return f, baseline


def disparity_to_depth(disp, f, baseline):
    """
    Convert disparity (pixels) to depth (meters) using Z = f * B / d,
    discarding invalid / out-of-range values.
    """
    depth = np.zeros_like(disp, dtype=np.float32)

    # Valid pixels have positive disparity
    valid = disp > 0.0
    depth[valid] = f * baseline / disp[valid]

    # Discard pixels outside valid depth range
    invalid = (~valid) | (depth < MIN_DEPTH) | (depth > MAX_DEPTH)
    depth[invalid] = 0.0

    return depth


def load_gt_depth(depth_path):
    """Load KITTI-style ground truth depth (uint16 * 256) -> float32 meters."""
    depth_raw = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED)
    if depth_raw is None:
        raise RuntimeError(f"Could not read ground truth depth: {depth_path}")
    depth_raw = depth_raw.astype(np.float32)
    if depth_raw.max() > 255.0:
        depth = depth_raw / 256.0
    else:
        depth = depth_raw
    return depth


def compute_error_map(depth_est, depth_gt):
    """
    Absolute error and valid mask.
    Valid if both estimated and GT depths are > 0.
    """
    valid = (depth_gt > 0.0) & (depth_est > 0.0)
    err = np.zeros_like(depth_gt, dtype=np.float32)
    err[valid] = np.abs(depth_est[valid] - depth_gt[valid])
    return err, valid


def save_error_heatmap(err, valid_mask, out_path, max_error=None):
    """
    Save an absolute depth error heatmap with a compact colorbar legend.
    """
    if not valid_mask.any():
        print(f"No valid pixels for error map {out_path}, saving zeros.")
        err_vis = np.zeros_like(err, dtype=np.float32)
        vmax = 1.0
    else:
        valid_err = err[valid_mask]

        if max_error is None:
            max_error = float(valid_err.max())

        if max_error <= 0:
            max_error = 1e-3

        # Convert to centimeters for better visualization
        err_vis = np.zeros_like(err, dtype=np.float32)
        err_vis[valid_mask] = np.clip(err[valid_mask] * 100.0, 0.0, max_error * 100.0)
        vmax = max_error * 100.0

    # Thin panoramic figure, no title, just image + colorbar
    fig, ax = plt.subplots(figsize=(6, 1.8))
    im = ax.imshow(err_vis, cmap="magma", vmin=0.0, vmax=vmax)
    ax.axis("off")

    cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cbar.ax.tick_params(labelsize=7)

    fig.tight_layout(pad=0.1)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def save_triplet_figure(sample_name, disp, depth_gt, err, valid_mask, out_path):
    """Original RGB + disparity + GT depth + error stacked vertically, with colorbars."""
    # Load the original left RGB image (for train split)
    left_path = os.path.join("data", "train", "left", sample_name + ".png")
    left_bgr = cv2.imread(left_path)
    if left_bgr is None:
        raise RuntimeError(f"Could not read left image: {left_path}")
    left_rgb = cv2.cvtColor(left_bgr, cv2.COLOR_BGR2RGB)

    # Mask invalid GT depth to 0 for display
    depth_vis = np.zeros_like(depth_gt, dtype=np.float32)
    depth_vis[depth_gt > 0] = depth_gt[depth_gt > 0]

    # Error vis (in meters)
    valid_err = err[valid_mask]
    max_err = float(valid_err.max()) if valid_err.size > 0 else 1e-3
    err_vis = np.zeros_like(err, dtype=np.float32)
    err_vis[valid_mask] = np.clip(err[valid_mask], 0.0, max_err)

    # 4 stacked panels: RGB, disparity, depth GT, error
    fig, axes = plt.subplots(4, 1, figsize=(5, 5.5), sharex=True, sharey=True)
    ax_rgb, ax_disp, ax_depth, ax_err = axes

    ax_rgb.imshow(left_rgb)
    im_disp  = ax_disp.imshow(disp, cmap="inferno")
    im_depth = ax_depth.imshow(depth_vis, cmap="plasma")
    im_err   = ax_err.imshow(err_vis, cmap="magma", vmin=0.0, vmax=max_err)

    for ax in axes:
        ax.axis("off")

    # Only put colorbars on the quantitative maps
    cbar_disp = fig.colorbar(im_disp,  ax=ax_disp,  fraction=0.03, pad=0.02)
    cbar_disp.set_label("Disparity (px)", fontsize=8)
    cbar_disp.ax.tick_params(labelsize=7)

    cbar_depth = fig.colorbar(im_depth, ax=ax_depth, fraction=0.03, pad=0.02)
    cbar_depth.set_label("GT depth (m)", fontsize=8)
    cbar_depth.ax.tick_params(labelsize=7)

    cbar_err = fig.colorbar(im_err,   ax=ax_err,   fraction=0.03, pad=0.02)
    cbar_err.set_label("Abs depth error (m)", fontsize=8)
    cbar_err.ax.tick_params(labelsize=7)

    fig.tight_layout(pad=0.1)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def plot_depth_sensitivity(f, baseline, z_min, z_max, out_path="depth_sensitivity.png"):
    """
    Plot |dZ/dd| vs Z using Z = fB/d.
    From Z = fB/d, dZ/dd = -fB/d^2 = -Z^2/(fB),
    so |dZ/dd| = Z^2 / (fB).
    """
    if z_min <= 0.0 or z_max <= 0.0 or z_max <= z_min:
        z_min, z_max = 1.0, 80.0  # fallback range

    z_vals = np.linspace(z_min, z_max, 500)
    sensitivity = (z_vals ** 2) / (f * baseline)

    plt.figure()
    plt.plot(z_vals, sensitivity)
    plt.xlabel("Depth Z (m)")
    plt.ylabel(r"$|\partial Z / \partial d|$ (m / pixel)")
    plt.title("Depth Sensitivity to Disparity Error")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def main():

    ################
    # Options
    ################
    if SPLIT not in ("train", "test"):
        print(f"Error: SPLIT must be 'train' or 'test', got '{SPLIT}'")
        sys.exit(1)

    # Base directory for this split
    base_dir = os.path.join("data", SPLIT)

    # Input dir and output dir
    disp_dir = os.path.join(base_dir, "disparity")
    calib_dir = os.path.join(base_dir, "calib")
    output_dir = os.path.join(base_dir, "est_depth")

    # Create output directory if needed
    os.makedirs(output_dir, exist_ok=True)

    # Get list of sample names from disparity folder
    disp_files = sorted([f for f in os.listdir(disp_dir)
                         if f.endswith(".png")])

    if len(disp_files) == 0:
        print(f"No disparity images found in {disp_dir}")
        sys.exit(1)

    print(f"Processing {len(disp_files)} images for split '{SPLIT}'")
    print(f"  disparity dir: {disp_dir}")
    print(f"  calib dir:     {calib_dir}")
    print(f"  output dir:    {output_dir}")

    # Track observed depth range (for sensitivity plot)
    global_min_depth = float("inf")
    global_max_depth = 0.0

    # If you already have a SPLIT variable, use it; otherwise, use your own logic.
    # Example assuming SPLIT is defined at the top of the file:
    if SPLIT == "train":
        gt_depth_dir = 'data/train/gt_depth'
        error_dir = 'data/train/depth_error'
        os.makedirs(error_dir, exist_ok=True)
    else:
        gt_depth_dir = None
        error_dir = None


    for disp_file in disp_files:
        # Sample name (e.g., "000001")
        sample_name = os.path.splitext(disp_file)[0]
        print(f"  -> {sample_name}")

        # Read disparity map
        img_path = os.path.join(disp_dir, disp_file)
        disp = load_disparity(img_path)

        # Read calibration info
        calib_path = os.path.join(calib_dir, sample_name + ".txt")
        f, baseline = compute_stereo_params(calib_path)

        # Calculate depth (z = f*B/disp)
        depth = disparity_to_depth(disp, f, baseline)

        # --- update observed depth range (for sensitivity plot) ---
        positive = depth[depth > 0.0]
        if positive.size > 0:
            local_min = float(positive.min())
            local_max = float(positive.max())
            global_min_depth = min(global_min_depth, local_min)
            global_max_depth = max(global_max_depth, local_max)

        # --- training-only: compute and save error heatmap ---
        if gt_depth_dir is not None:
            gt_path = os.path.join(gt_depth_dir, sample_name + ".png")
            if os.path.exists(gt_path):
                depth_gt = load_gt_depth(gt_path)
                err, valid_mask = compute_error_map(depth, depth_gt)
                err_out_path = os.path.join(error_dir, sample_name + ".png")
                save_error_heatmap(err, valid_mask, err_out_path)
                if sample_name == "000001":
                    save_triplet_figure(
                        sample_name, disp, depth_gt, err, valid_mask,
                        out_path="part1_additional_output/fig_triplet_000001.png",
                    )


        # Save depth map (KITTI-style: depth * 256 in uint16 PNG)
        save_path = os.path.join(output_dir, sample_name + ".png")
        depth_img = (depth * 256.0).astype(np.uint16)
        cv2.imwrite(save_path, depth_img, [cv2.IMWRITE_PNG_COMPRESSION, 3])

    # --- plot analytical depth sensitivity |dZ/dd| vs Z ---
    # Make sure you pass the same f and baseline you used for depth.
    if global_max_depth > 0.0 and global_min_depth < float("inf"):
        print(f"Observed depth range: [{global_min_depth:.2f}, {global_max_depth:.2f}] m")
        plot_depth_sensitivity(
            f, baseline,
            z_min=global_min_depth,
            z_max=min(global_max_depth, MAX_DEPTH), 
            out_path="part1_additional_output/depth_sensitivity.png",
        )
    else:
        print("No valid depths observed; using default sensitivity range.")
        plot_depth_sensitivity(
            f, baseline,
            z_min=1.0,
            z_max=80.0,
            out_path="depth_sensitivity.png",
        )

    print("Done.")
    

if __name__ == '__main__':
    main()
