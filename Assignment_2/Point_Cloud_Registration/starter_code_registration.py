import os
import numpy as np
from matplotlib import pyplot as plt
import pandas as pd

# Silence floating-point runtime warnings from bad inputs (we'll still validate where needed)
np.seterr(divide='ignore', invalid='ignore', over='ignore')


def load_point_cloud(path):
    # Load the point cloud data (do NOT change this function!)
    data = pd.read_csv(path, header=None)
    point_cloud = data.to_numpy()
    return point_cloud


def nearest_search(pcd_source, pcd_target):
    """
    Brute-force nearest neighbour search.

    Args:
        pcd_source: (N,3)
        pcd_target: (M,3)

    Returns:
        corr_source: (N,3) (same order as pcd_source)
        corr_target: (N,3) nearest target point for each source point
        ec_dist_mean: float, mean Euclidean distance of the correspondences
    """
    S = np.asarray(pcd_source, dtype=np.float64)
    T = np.asarray(pcd_target, dtype=np.float64)

    # Compute all pairwise squared Euclidean distances, shape (N, M)
    s2 = np.sum(S**2, axis=1, keepdims=True)           # (N,1)
    t2 = np.sum(T**2, axis=1, keepdims=True).T         # (1,M)
    d2 = s2 + t2 - 2.0 * (S @ T.T)
    d2 = np.maximum(d2, 0.0)                           # numerical guard

    # Index of the closest target point for each source point
    nn_idx = np.argmin(d2, axis=1)                     # (N,)
    corr_target = T[nn_idx]                            # (N,3)
    corr_source = S                                    # (N,3), unchanged

    # Mean nearest distance
    d = np.sqrt(d2[np.arange(S.shape[0]), nn_idx])
    ec_dist_mean = float(np.mean(d)) if d.size else 0.0

    return corr_source, corr_target, ec_dist_mean


def estimate_pose(corr_source, corr_target):
    """
    Estimate 4x4 rigid transform (no scale) that maps corr_source -> corr_target
    using the SVD/Kabsch algorithm.

    Returns:
        pose: (4,4) homogeneous transform
    """
    X = np.asarray(corr_source, dtype=np.float64)  # (N,3)
    Y = np.asarray(corr_target, dtype=np.float64)  # (N,3)

    if X.shape != Y.shape or X.ndim != 2 or X.shape[1] != 3:
        raise ValueError("corr_source and corr_target must both be (N,3) arrays.")

    if X.shape[0] < 3:
        # Not enough geometry; return identity.
        pose = np.eye(4, dtype=np.float64)
        return pose

    # 1) Centroids
    mu_X = X.mean(axis=0)
    mu_Y = Y.mean(axis=0)

    # 2) Cross-covariance / outer product matrix
    Xc = X - mu_X
    Yc = Y - mu_Y
    W = Xc.T @ Yc

    # 3) SVD
    U, _, Vt = np.linalg.svd(W)

    # 4) Rotation + reflection fix (ensure det(R)=+1)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0.0:
        Vt[-1, :] *= -1.0
        R = Vt.T @ U.T

    # 5) Translation
    t = mu_Y - R @ mu_X

    # 4x4 pose
    pose = np.eye(4, dtype=np.float64)
    pose[:3, :3] = R
    pose[:3, 3] = t
    return pose


def icp(pcd_source, pcd_target, max_iters=30, make_plots=False):
    """
    Point-to-point ICP with 30 iterations by default.

    Args:
        pcd_source: (N,3)
        pcd_target: (M,3)
        max_iters:  iterations (default 30; assignment asks for 30)
        make_plots: if True, show interactive plots (we save plots in main instead)

    Returns:
        T_total: (4,4) final transform (source -> target)
        aligned: (N,3) source after alignment
        history: dict with 'loss', 'translations', 'rotations'
    """
    S0 = np.asarray(pcd_source, dtype=np.float64)
    Tgt = np.asarray(pcd_target, dtype=np.float64)

    S = S0.copy()
    T_total = np.eye(4, dtype=np.float64)

    history = {"loss": [], "translations": [], "rotations": []}

    for _ in range(int(max_iters)):
        # 1) NN correspondences
        corr_source, corr_target, mean_dist = nearest_search(S, Tgt)
        history["loss"].append(mean_dist)

        # 2) Solve for incremental pose
        T_delta = estimate_pose(corr_source, corr_target)
        R_delta = T_delta[:3, :3]
        t_delta = T_delta[:3, 3]
        history["rotations"].append(R_delta.copy())
        history["translations"].append(t_delta.copy())

        # 3) Apply to current source
        S_h = np.c_[S, np.ones((S.shape[0], 1), dtype=np.float64)]
        S = (T_delta @ S_h.T).T[:, :3]

        # 4) Accumulate total transform (new on left)
        T_total = T_delta @ T_total

    aligned = S

    if make_plots:
        # Optional interactive (we save in main instead)
        fig = plt.figure(figsize=(10, 4))
        ax1 = fig.add_subplot(1, 2, 1, projection="3d")
        ax1.set_title("Aligned source vs target")
        ax1.scatter3D(aligned[:, 0], aligned[:, 1], aligned[:, 2], s=2, color="tab:green", label="Aligned")
        ax1.scatter3D(Tgt[:, 0], Tgt[:, 1], Tgt[:, 2], s=2, color="tab:red", label="Target")
        ax1.legend()
        ax1.set_xlabel("X")
        ax1.set_ylabel("Y")
        ax1.set_zlabel("Z")

        ax2 = fig.add_subplot(1, 2, 2)
        ax2.set_title("ICP loss")
        ax2.plot(np.arange(1, len(history["loss"]) + 1), history["loss"], marker="o")
        ax2.set_xlabel("Iteration")
        ax2.set_ylabel("Mean closest-point distance")
        ax2.grid(True, linestyle="--", linewidth=0.5)
        fig.tight_layout()
        plt.show()

    return T_total, aligned, history


def _save_before_after_fig(pcd_source, pcd_target, aligned, title_before, title_after, save_prefix):
    # Before
    fig = plt.figure(figsize=(11, 5))
    ax1 = fig.add_subplot(1, 2, 1, projection="3d")
    ax1.set_title(title_before)
    ax1.scatter3D(pcd_source[:, 0], pcd_source[:, 1], pcd_source[:, 2], s=2, color="tab:green", label="Source")
    ax1.scatter3D(pcd_target[:, 0], pcd_target[:, 1], pcd_target[:, 2], s=2, color="tab:red", label="Target")
    ax1.legend()
    ax1.set_xlabel("X")
    ax1.set_ylabel("Y")
    ax1.set_zlabel("Z")
    ax1.view_init(elev=20, azim=35)

    # After
    ax2 = fig.add_subplot(1, 2, 2, projection="3d")
    ax2.set_title(title_after)
    ax2.scatter3D(aligned[:, 0], aligned[:, 1], aligned[:, 2], s=2, color="tab:green", label="Aligned Source")
    ax2.scatter3D(pcd_target[:, 0], pcd_target[:, 1], pcd_target[:, 2], s=2, color="tab:red", label="Target")
    ax2.legend()
    ax2.set_xlabel("X")
    ax2.set_ylabel("Y")
    ax2.set_zlabel("Z")
    ax2.view_init(elev=20, azim=35)

    fig.tight_layout()
    plt.savefig(f"{save_prefix}_registration.png", dpi=200)
    plt.close(fig)


def _save_loss_and_translations(history, name, save_prefix):
    # Loss curve
    fig = plt.figure(figsize=(6, 4))
    plt.plot(np.arange(1, len(history["loss"]) + 1), history["loss"], marker="o")
    plt.xlabel("ICP iteration")
    plt.ylabel("Mean closest-point distance")
    plt.title(f"ICP loss — {name}")
    plt.grid(True, linestyle="--", linewidth=0.5)
    plt.tight_layout()
    plt.savefig(f"{save_prefix}_loss.png", dpi=200)
    plt.close(fig)

    # Translations over iterations
    translations = np.array(history["translations"])
    if translations.size:
        fig = plt.figure(figsize=(6, 4))
        it = np.arange(1, translations.shape[0] + 1)
        plt.plot(it, translations[:, 0], label="Translation X")
        plt.plot(it, translations[:, 1], label="Translation Y")
        plt.plot(it, translations[:, 2], label="Translation Z")
        plt.xlabel("ICP iteration")
        plt.ylabel("Translation component")
        plt.title(f"Estimated translation — {name}")
        plt.legend()
        plt.grid(True, linestyle="--", linewidth=0.5)
        plt.tight_layout()
        plt.savefig(f"{save_prefix}_translations.png", dpi=200)
        plt.close(fig)


def _rotation_translation_errors(T_est, T_gt):
    """
    Rotation error (degrees) and translation error (L2 norm).
    """
    R_est, t_est = T_est[:3, :3], T_est[:3, 3]
    R_gt, t_gt = T_gt[:3, :3], T_gt[:3, 3]

    # Rotation error via angle of R_err = R_est * R_gt^T
    R_err = R_est @ R_gt.T
    # Clamp trace for numerical safety
    tr = np.clip((np.trace(R_err) - 1.0) / 2.0, -1.0, 1.0)
    angle_rad = np.arccos(tr)
    rot_err_deg = np.degrees(angle_rad)

    # Translation error
    trans_err = float(np.linalg.norm(t_est - t_gt))

    return rot_err_deg, trans_err


def _print_run_summary(name, pose, history, rot_err_deg=None, trans_err=None, save_prefix=None):
    """Pretty print results for one pair."""
    print("\n" + "="*72)
    print(f"[{name}]  ICP summary")
    print("-"*72)
    # Pose
    print("Estimated 6D pose (source -> target):")
    print(np.array2string(pose, formatter={"float_kind":lambda x: f"{x: .6f}"}))
    # Loss
    iters = len(history.get("loss", []))
    final_loss = history["loss"][-1] if iters else float("nan")
    print(f"\nIterations run: {iters}")
    print(f"Final mean closest-point distance: {final_loss:.6f}")
    # Translation from final pose
    t = pose[:3, 3]
    print(f"Final translation (x, y, z): ({t[0]:.6f}, {t[1]:.6f}, {t[2]:.6f})")
    # Optional training errors
    if rot_err_deg is not None and trans_err is not None:
        print(f"Rotation error (deg): {rot_err_deg:.6f}")
        print(f"Translation error (L2): {trans_err:.6f}")
    # Optional file hints
    if save_prefix is not None:
        print("\nSaved files:")
        print(f"  {save_prefix}_pose.csv")
        print(f"  {save_prefix}_registration.png")
        print(f"  {save_prefix}_loss.png")
        print(f"  {save_prefix}_translations.png")
        if rot_err_deg is not None:
            print(f"  {save_prefix}_pose_error.txt")
    print("="*72)


def main():
    # Ensure results directory
    os.makedirs("results", exist_ok=True)

    # Dataset and ground truth poses
    #########################################################################################
    # Training and test data (3 pairs in total)
    train_file = ['bunny', 'dragon']
    test_file = ['armadillo']

    # Ground truth pose (from training data only, used for validating your implementation)
    GT_poses = []
    gt_pose = [0.8738,-0.1128,-0.4731,24.7571,
               0.1099,0.9934,-0.0339,4.5644,
               0.4738,-0.0224,0.8804,10.8654,
               0.0,0.0,0.0,1.0]
    gt_pose = np.array(gt_pose).reshape([4,4])
    GT_poses.append(gt_pose)
    gt_pose = [0.7095,-0.3180,0.6289,46.3636,
               0.3194,0.9406,0.1153,3.3165,
               -0.6282,0.1191,0.7689,-6.4642,
               0.0,0.0,0.0,1.0]
    gt_pose = np.array(gt_pose).reshape([4,4])
    GT_poses.append(gt_pose)
    #########################################################################################

    # ---------- Training (validate your algorithm) ----------
    for i in range(2):
        name = train_file[i]
        save_prefix = f"./results/{name}"
        # Load data
        path_source = './training/' + name + '_source.csv'
        path_target = './training/' + name + '_target.csv'
        pcd_source = load_point_cloud(path_source)
        pcd_target = load_point_cloud(path_target)
        gt_pose_i = GT_poses[i]

        # Run ICP (30 iterations)
        pose, aligned, history = icp(pcd_source, pcd_target, max_iters=30, make_plots=False)

        # Save estimated 6D pose
        np.savetxt(f"{save_prefix}_pose.csv", pose, delimiter=',', fmt="%.6f")

        # Evaluate error vs GT and save
        rot_err_deg, trans_err = _rotation_translation_errors(pose, gt_pose_i)
        with open(f"{save_prefix}_pose_error.txt", "w") as f:
            f.write(f"Rotation error (deg): {rot_err_deg:.6f}\n")
            f.write(f"Translation error (L2): {trans_err:.6f}\n")

        # Save before/after registration visualization
        _save_before_after_fig(pcd_source, pcd_target, aligned,
                               "Before alignment", "After ICP alignment", save_prefix)

        # Save ICP loss and translation plots
        _save_loss_and_translations(history, name, save_prefix)

        # Print summary
        _print_run_summary(name, pose, history, rot_err_deg, trans_err, save_prefix)

    # ---------- Test ----------
    for i in range(1):
        name = test_file[i]
        save_prefix = f"./results/{name}"
        path_source = './test/' + name + '_source.csv'
        path_target = './test/' + name + '_target.csv'
        pcd_source = load_point_cloud(path_source)
        pcd_target = load_point_cloud(path_target)

        # Run ICP
        pose, aligned, history = icp(pcd_source, pcd_target, max_iters=30, make_plots=False)

        # Save estimated 6D pose for the test pair
        np.savetxt(f"{save_prefix}_pose.csv", pose, delimiter=',', fmt="%.6f")

        # Save visualization and curves
        _save_before_after_fig(pcd_source, pcd_target, aligned,
                               "Before alignment", "After ICP alignment", save_prefix)
        _save_loss_and_translations(history, name, save_prefix)

        # Print summary
        _print_run_summary(name, pose, history, rot_err_deg, trans_err, save_prefix)


if __name__ == '__main__':
    main()
