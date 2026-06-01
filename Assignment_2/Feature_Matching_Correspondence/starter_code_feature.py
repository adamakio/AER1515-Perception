import numpy as np
import cv2 as cv
import csv
import os
import argparse
from typing import Dict, Any, List, Union

class FrameCalib:
    """Frame Calibration

    Fields:
        p0-p3: (3, 4) Camera P matrices. Contains extrinsic and intrinsic parameters.
        r0_rect: (3, 3) Rectification matrix
        velo_to_cam: (3, 4) Transformation matrix from velodyne to cam coordinate
            Point_Camera = P_cam * R0_rect * Tr_velo_to_cam * Point_Velodyne
        """

    def __init__(self):
        self.p0 = []
        self.p1 = []
        self.p2 = []
        self.p3 = []
        self.r0_rect = []
        self.velo_to_cam = []


def read_frame_calib(calib_file_path):
    """Reads the calibration file for a sample

    Args:
        calib_file_path: calibration file path

    Returns:
        frame_calib: FrameCalib frame calibration
    """

    data_file = open(calib_file_path, 'r')
    data_reader = csv.reader(data_file, delimiter=' ')
    data = []

    for row in data_reader:
        data.append(row)

    data_file.close()

    p_all = []

    for i in range(4):
        p = data[i]
        p = p[1:]
        p = [float(p[i]) for i in range(len(p))]
        p = np.reshape(p, (3, 4))
        p_all.append(p)

    frame_calib = FrameCalib()
    frame_calib.p0 = p_all[0]
    frame_calib.p1 = p_all[1]
    frame_calib.p2 = p_all[2]
    frame_calib.p3 = p_all[3]

    # Read in rectification matrix
    tr_rect = data[4]
    tr_rect = tr_rect[1:]
    tr_rect = [float(tr_rect[i]) for i in range(len(tr_rect))]
    frame_calib.r0_rect = np.reshape(tr_rect, (3, 3))

    # Read in velodyne to cam matrix
    tr_v2c = data[5]
    tr_v2c = tr_v2c[1:]
    tr_v2c = [float(tr_v2c[i]) for i in range(len(tr_v2c))]
    frame_calib.velo_to_cam = np.reshape(tr_v2c, (3, 4))

    return frame_calib


class StereoCalib:
    """Stereo Calibration

    Fields:
        baseline: distance between the two camera centers
        f: focal length
        k: (3, 3) intrinsic calibration matrix
        p: (3, 4) camera projection matrix
        center_u: camera origin u coordinate
        center_v: camera origin v coordinate
        """

    def __init__(self):
        self.baseline = 0.0
        self.f = 0.0
        self.k = []
        self.center_u = 0.0
        self.center_v = 0.0


def krt_from_p(p, fsign=1):
    """Factorize the projection matrix P as P=K*[R;t]
    and enforce the sign of the focal length to be fsign.


    Keyword Arguments:
    ------------------
    p : 3x4 list
        Camera Matrix.

    fsign : int
            Sign of the focal length.


    Returns:
    --------
    k : 3x3 list
        Intrinsic calibration matrix.

    r : 3x3 list
        Extrinsic rotation matrix.

    t : 1x3 list
        Extrinsic translation.
    """
    s = p[0:3, 3]
    q = np.linalg.inv(p[0:3, 0:3])
    u, b = np.linalg.qr(q)
    sgn = np.sign(b[2, 2])
    b = b * sgn
    s = s * sgn

    # If the focal length has wrong sign, change it
    # and change rotation matrix accordingly.
    if fsign * b[0, 0] < 0:
        e = [[-1, 0, 0], [0, 1, 0], [0, 0, 1]]
        b = np.matmul(e, b)
        u = np.matmul(u, e)

    if fsign * b[2, 2] < 0:
        e = [[1, 0, 0], [0, -1, 0], [0, 0, 1]]
        b = np.matmul(e, b)
        u = np.matmul(u, e)

    # If u is not a rotation matrix, fix it by flipping the sign.
    if np.linalg.det(u) < 0:
        u = -u
        s = -s

    r = np.matrix.transpose(u)
    t = np.matmul(b, s)
    k = np.linalg.inv(b)
    k = k / k[2, 2]

    # Sanity checks to ensure factorization is correct
    if np.linalg.det(r) < 0:
        print('Warning: R is not a rotation matrix.')

    if k[2, 2] < 0:
        print('Warning: K has a wrong sign.')

    return k, r, t


def get_stereo_calibration(left_cam_mat, right_cam_mat):
    """Extract parameters required to transform disparity image to 3D point
    cloud.

    Keyword Arguments:
    ------------------
    left_cam_mat : 3x4 list
                   Left Camera Matrix.

    right_cam_mat : 3x4 list
                   Right Camera Matrix.


    Returns:
    --------
    stereo_calibration_info : Instance of StereoCalibrationData class
                              Placeholder for stereo calibration parameters.
    """

    stereo_calib = StereoCalib()
    k_left, r_left, t_left = krt_from_p(left_cam_mat)
    _, _, t_right = krt_from_p(right_cam_mat)

    stereo_calib.baseline = abs(t_left[0] - t_right[0])
    stereo_calib.f = k_left[0, 0]
    stereo_calib.k = k_left
    stereo_calib.center_u = k_left[0, 2]
    stereo_calib.center_v = k_left[1, 2]

    return stereo_calib

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Feature Matching and Correspondence')
    parser.add_argument('--split', choices=['training', 'testing'], default='training',
                        help='Dataset split to use (default: training)')
    parser.add_argument('--outlier', choices=['epipolar', 'ransac'], default='ransac',
                        help='Outlier rejection method (default: ransac)')
    parser.add_argument('--detector', choices=['sift', 'orb'], default='orb',
                        help='Feature detector to use (default: sift)')
    args = parser.parse_args()

    if args.detector == 'orb' and args.outlier == 'epipolar':
        # Not needed for assignment
        raise ValueError("ORB detector with epipolar outlier rejection is not supported. Please choose ransac outlier rejection.")

    if args.split == 'training':
        ## Input
        left_image_dir = os.path.abspath('./training/left')
        right_image_dir = os.path.abspath('./training/right')
        calib_dir = os.path.abspath('./training/calib')
        sample_list = ['000001', '000002', '000003', '000004','000005', '000006', '000007', '000008', '000009', '000010']

        ## Output paths
        if args.detector == 'sift':
            feature_path = os.path.abspath('./results/features/training')
        else: # orb
            feature_path = os.path.abspath('./results/features_orb/training')
        if not os.path.exists(feature_path):
            os.makedirs(feature_path)

        if args.outlier == 'epipolar' and args.detector == 'sift':
            matches_path = os.path.abspath('./results/matches/training')
        elif args.outlier == 'ransac' and args.detector == 'sift':
            matches_path = os.path.abspath('./results/matches_ransac/training')
        elif args.outlier == 'ransac' and args.detector == 'orb':
            matches_path = os.path.abspath('./results/matches_ransac_orb/training')
        if not os.path.exists(matches_path):
            os.makedirs(matches_path) 
        eval_rows_all: List[List[Any]] = []
    else:
        ## Input
        left_image_dir = os.path.abspath('./test/left')
        right_image_dir = os.path.abspath('./test/right')
        calib_dir = os.path.abspath('./test/calib')
        sample_list = ['000011', '000012', '000013', '000014','000015']
        
        ## Output paths
        if args.detector == 'sift':
            feature_path = os.path.abspath('./results/features/testing')
        else: # orb
            feature_path = os.path.abspath('./results/features_orb/testing')
        if not os.path.exists(feature_path):
            os.makedirs(feature_path)

        if args.outlier == 'epipolar' and args.detector == 'sift':
            matches_path = os.path.abspath('./results/matches/testing')
        elif args.outlier == 'ransac' and args.detector == 'sift':
            matches_path = os.path.abspath('./results/matches_ransac/testing')
        elif args.outlier == 'ransac' and args.detector == 'orb':
            matches_path = os.path.abspath('./results/matches_ransac_orb/testing')
        if not os.path.exists(matches_path):
            os.makedirs(matches_path)

    if args.split == 'testing':
        ## Output
        output_file = open("P3_result.txt", "a")
        output_file.truncate(0)


    ## Main
    for sample_name in sample_list:
        left_image_path = left_image_dir +'/' + sample_name + '.png'
        right_image_path = right_image_dir +'/' + sample_name + '.png'

        img_left = cv.imread(left_image_path, cv.IMREAD_COLOR)
        img_right = cv.imread(right_image_path, cv.IMREAD_COLOR)

        # Initialize a feature detector
        detector: Union[cv.ORB, cv.SIFT, None] = None
        if args.detector == 'orb':
            detector = cv.ORB.create(
                nfeatures=1000,
                scaleFactor=1.2,
                nlevels=8,
                edgeThreshold=15,
                patchSize=31,
                WTA_K=4,
                scoreType=cv.ORB_HARRIS_SCORE,
                fastThreshold=7
            )
        else:  # SIFT
            detector = cv.SIFT.create(nfeatures=1000) 

        # Verify images loaded successfully to avoid passing None to detect()
        if img_left is None or img_right is None:
            print(f"Warning: could not load images for sample {sample_name}: {left_image_path}, {right_image_path}")
            continue

        # Detect keypoints on both images

        # Gray images
        img_left_gray = cv.cvtColor(img_left, cv.COLOR_BGR2GRAY)
        img_right_gray = cv.cvtColor(img_right, cv.COLOR_BGR2GRAY)

        # use separate detect() and compute() calls to avoid the type-signature mismatch
        kp_left = detector.detect(img_left_gray, None)
        kp_left, des_left = detector.compute(img_left_gray, kp_left)
        kp_right = detector.detect(img_right_gray, None)
        kp_right, des_right = detector.compute(img_right_gray, kp_right)


        # draw onto real Mat buffers (not None) and use the all-caps flag name
        left_overlay = cv.drawKeypoints(
            img_left, kp_left, img_left.copy(), (0, 255, 0), cv.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS
        )
        right_overlay = cv.drawKeypoints(
            img_right, kp_right, img_right.copy(), (0, 255, 0), cv.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS
        )
        
        # Save keypoint visualization
        cv.imwrite(os.path.join(feature_path, f"left_keypoints_{sample_name}.png"), left_overlay)
        cv.imwrite(os.path.join(feature_path, f"right_keypoints_{sample_name}.png"), right_overlay)

        # Perform feature matching
        # Safety
        if des_left is None or des_right is None or len(des_left) == 0 or len(des_right) == 0:
            print(f"[{sample_name}] No descriptors — skipping.")
            continue
        
        matcher: Union[cv.FlannBasedMatcher, cv.BFMatcher, None] = None
        if args.detector == 'sift':
            # FLANN based matcher
            index_params: Dict[str, bool | int | float | str] = dict(algorithm=1, trees=5)   # 1=KDTree
            search_params: Dict[str, bool | int | float | str] = dict(checks=64)
            matcher = cv.FlannBasedMatcher(index_params, search_params)
            ratio = 0.6

        else:  # ORB
            # FLANN-LSH parameters tuned for ORB/BRIEF/BRISK (binary descriptors)
            index_params = dict(
                algorithm=6,          # FLANN_INDEX_LSH
                table_number=12,      # 12, 20 are common
                key_size=20,          # 10..20
                multi_probe_level=2,  # 1..2 helps recall
            )
            search_params = dict(checks=128)
            matcher = cv.FlannBasedMatcher(index_params, search_params)
            ratio = 0.6  # <- Looser than SIFT
            

        # Left->Right
        knn_lr = matcher.knnMatch(des_left, des_right, k=2)
        # Right->Left (for mutual check)
        knn_rl = matcher.knnMatch(des_right, des_left, k=2)
            

        # --- Ratio test with variable-length knn rows ---
        def ratio_prune(knn_list, ratio_val):
            pruned = []
            for pair in knn_list:
                if pair is None or len(pair) < 2:
                    continue
                m, n = pair[0], pair[1]
                if (m is not None) and (n is not None) and (m.distance < ratio_val * n.distance):
                    pruned.append(m)
            return pruned

        cand_lr = ratio_prune(knn_lr, ratio)
        cand_rl = ratio_prune(knn_rl, ratio)

        # After building cand_lr:
        if args.detector == 'orb' and len(cand_lr) > 0:
            med = np.median([m.distance for m in cand_lr])
            # keep only reasonably good matches
            cand_lr = [m for m in cand_lr if m.distance <= 1.5 * med]
            # do the same for cand_rl
            med_rl = np.median([m.distance for m in cand_rl]) if len(cand_rl) else 0
            cand_rl = [m for m in cand_rl if m.distance <= 1.5 * med_rl]


        # --- Mutual (symmetric) check on the pruned sets ---
        best_rl = {m.queryIdx: m.trainIdx for m in cand_rl}
        candidates = [m for m in cand_lr if best_rl.get(m.trainIdx, -1) == m.queryIdx]

        # Load calibration for f and baseline (for depth)
        calib_path = os.path.join(calib_dir, f"{sample_name}.txt")
        frame_calib = read_frame_calib(calib_path)
        stereo_calib = get_stereo_calibration(frame_calib.p2, frame_calib.p3)
        f = float(stereo_calib.f)
        B = float(stereo_calib.baseline)

        # Outlier rejection
        good_matches = []
        pixel_u_list, pixel_v_list, disparity_list, depth_list = [], [], [], []
        
        if args.outlier == 'epipolar':
            # Stereo geometry filters
            epi_tol = 1.0
            min_disp = 0.1
            max_disp = 512.0 # just in case

            neg_disp_cnt = 0
            for m in candidates:
                uL, vL = kp_left[m.queryIdx].pt
                uR, vR = kp_right[m.trainIdx].pt
                if abs(vL - vR) <= epi_tol:
                    d = uL - uR
                    if d < 0:
                        neg_disp_cnt += 1
                        continue
                    if min_disp < d < max_disp:
                        Z = (f * B) / d
                        good_matches.append(m)
                        pixel_u_list.append(uL)
                        pixel_v_list.append(vL)
                        disparity_list.append(d)
                        depth_list.append(Z)

            # If almost everything was negative disparity, flip the check once to diagnose
            if len(good_matches) < 10 and neg_disp_cnt > 0.6 * max(1, len(candidates)):
                # Allow the other sign to confirm
                good_matches = []
                pixel_u_list, pixel_v_list, disparity_list, depth_list = [], [], [], []
                for m in candidates:
                    uL, vL = kp_left[m.queryIdx].pt
                    uR, vR = kp_right[m.trainIdx].pt
                    if abs(vL - vR) <= epi_tol:
                        d = uR - uL  # flipped
                        if min_disp < d < max_disp:
                            Z = (f * B) / d
                            good_matches.append(m)
                            pixel_u_list.append(uL)
                            pixel_v_list.append(vL)
                            disparity_list.append(-d)  # store as (uL-uR)
                            depth_list.append(Z)
                print(f"[{sample_name}] WARNING: many negative disparities; flipped sign for diag.")

        else:  # Perform Outlier rejection via RANSAC
            # 1) Collect raw point pairs from mutual matches (no epipolar pre-filter)
            ptsL = np.asarray([kp_left[m.queryIdx].pt  for m in candidates], dtype=np.float32)
            ptsR = np.asarray([kp_right[m.trainIdx].pt for m in candidates], dtype=np.float32)

            if len(ptsL) >= 8:
                F, inlier_mask = cv.findFundamentalMat(
                    ptsL, ptsR,
                    method=cv.FM_RANSAC,
                    ransacReprojThreshold=0.5 if args.detector == 'sift' else 2.5,
                    confidence=0.995,
                    maxIters=10000
                )
                if F is None or inlier_mask is None:
                    inlier_mask = np.zeros((len(candidates), 1), dtype=np.uint8)

                inliers = inlier_mask.ravel().astype(bool)
                for m, is_in in zip(candidates, inliers):
                    if not is_in:
                        continue
                    uL, vL = kp_left[m.queryIdx].pt
                    uR, vR = kp_right[m.trainIdx].pt
                    # Depth still from disparity (works best when stereo is rectified,
                    # but we do NOT enforce epipolar here as requested)
                    d = (uL - uR)
                    d_min_px = 0.75 if args.detector == 'orb' else 0.5
                    if d <= d_min_px:
                        continue  # avoid negative/zero disparities
                    Z = (f * B) / d
                    if not (0.0 < Z < 80.0):
                        continue  # filter out unreasonable depths
                    good_matches.append(m)
                    pixel_u_list.append(uL)
                    pixel_v_list.append(vL)
                    disparity_list.append(d)
                    depth_list.append(Z)
            else:
                print(f"[{sample_name}] RANSAC skipped (need >=8 points), had {len(ptsL)}.")

        # For visualization, limit to top 200 best matches
        good_matches_vis = sorted(good_matches, key=lambda m: m.distance)[:100]
        print(f"[{sample_name}] knnLR={len(knn_lr)} ratioLR={len(cand_lr)} mutual={len(candidates)} geo={len(good_matches)}")

        if args.split == "testing":
            # Output to P3_result.txt
            for u, v, disp, depth in zip(pixel_u_list, pixel_v_list, disparity_list, depth_list):
                line = "{} {:.2f} {:.2f} {:.2f} {:.2f}".format(sample_name, u, v, disp, depth)
                output_file.write(line + '\n')

        # Draw matches
        # Build side-by-side canvas
        h1, w1 = img_left.shape[:2]
        h2, w2 = img_right.shape[:2]
        canvas = np.zeros((max(h1, h2), w1 + w2, 3), dtype=np.uint8)
        canvas[:h1, :w1] = img_left
        canvas[:h2, w1:w1 + w2] = img_right

        # Unique color per match using HSV hue sweep
        N = len(good_matches_vis)
        for i, m in enumerate(good_matches_vis):
            uL, vL = kp_left[m.queryIdx].pt
            uR, vR = kp_right[m.trainIdx].pt
            uL, vL = int(round(uL)), int(round(vL))
            uR, vR = int(round(uR)), int(round(vR))

            
            # hue in [0, 180) for OpenCV HSV
            hue = int(180.0 * i / max(1, N))

            # Build a 1x1 HSV "image" and convert to BGR
            hsv_pixel = np.zeros((1, 1, 3), dtype=np.uint8)
            hsv_pixel[0, 0] = (hue, 255, 255)
            bgr = cv.cvtColor(hsv_pixel, cv.COLOR_HSV2BGR)[0, 0]
            bgr = (int(bgr[0]), int(bgr[1]), int(bgr[2]))

            # draw endpoints
            cv.circle(canvas, (uL, vL), 4, bgr, -1, lineType=cv.LINE_AA)
            cv.circle(canvas, (uR + w1, vR), 4, bgr, -1, lineType=cv.LINE_AA)
            # draw connecting line
            cv.line(canvas, (uL, vL), (uR + w1, vR), bgr, 1, lineType=cv.LINE_AA)

        # save
        cv.imwrite(os.path.join(matches_path, f"matches_{sample_name}.png"), canvas)


        # Verify matches are correct using gt_depth_map  (FIXED visualization + metrics)
        if args.split == "training":
            gt_path = os.path.join(os.path.dirname(left_image_dir), "gt_depth_map", f"{sample_name}.png")
            gt = cv.imread(gt_path, cv.IMREAD_UNCHANGED)

            if gt is None:
                print(f"[{sample_name}] No GT depth found at {gt_path} (skip evaluation).")
            else:
                # 1) normalize to single-channel float depth, with scaling
                if gt.ndim == 3:
                    gt = gt[..., 0]
                scale = 1.0 / 256.0 if (gt.dtype == np.uint16 and gt.max() > 1000) else 1.0
                gt_depth = gt.astype(np.float32) * scale

                # 2) size match to left image
                H, W = img_left.shape[:2]
                assert gt_depth.shape[:2] == (H, W), "GT depth size mismatch"

                # 3) collect ONLY valid samples + keep their (u,v) for consistent plotting
                U_valid, V_valid, Zp_valid, Zg_valid = [], [], [], []
                for u, v, Zp in zip(pixel_u_list, pixel_v_list, depth_list):
                    uu, vv = int(round(u)), int(round(v))
                    if 0 <= vv < H and 0 <= uu < W:
                        zg = gt_depth[vv, uu]
                        if zg > 0.0 and zg < 80.0:  # ignore invalid and far depths (common convention)
                            U_valid.append(u)
                            V_valid.append(v)
                            Zp_valid.append(Zp)
                            Zg_valid.append(zg)

                if len(Zg_valid) == 0:
                    nz = int((gt_depth > 0).sum())
                    print(f"[{sample_name}] GT eval: no overlapping valid GT pixels. GT>0 count={nz}")
                else:
                    Zp_arr = np.asarray(Zp_valid, dtype=np.float32)
                    Zg_arr = np.asarray(Zg_valid, dtype=np.float32)
                    errs   = Zp_arr - Zg_arr

                    rmse  = float(np.sqrt(np.mean(errs**2)))
                    mae   = float(np.mean(np.abs(errs)))
                    medae = float(np.median(np.abs(errs)))
                    within_2m   = float(np.mean(np.abs(errs) < 2.0)) * 100.0
                    within_10pc = float(np.mean(np.abs(errs) < 0.10 * np.maximum(Zg_arr, 1e-6))) * 100.0

                    print(f"[{sample_name}] GT eval: N={len(errs)}  RMSE={rmse:.2f} m  "
                        f"MAE={mae:.2f} m  MedAE={medae:.2f} m  "
                        f"|err|<2m={within_2m:.1f}%  |err|<10%={within_10pc:.1f}%")

                    # ---- consistent visualization using the SAME valid indices ----
                    good_mask = np.abs(errs) < np.maximum(2.0, 0.10 * Zg_arr)  # your rule
                    g_cnt, r_cnt = int(good_mask.sum()), int((~good_mask).sum())

                    vis = img_left.copy()
                    for u, v, good in zip(U_valid, V_valid, good_mask):
                        col = (0, 255, 0) if good else (0, 0, 255)
                        cv.circle(vis, (int(round(u)), int(round(v))), 3, col, -1)

                    eval_folder = 'eval' 
                    if args.outlier == 'ransac' and args.detector == 'sift':
                        eval_folder = 'eval_ransac'
                    elif args.outlier == 'ransac' and args.detector == 'orb':
                        eval_folder = 'eval_ransac_orb'
                    
                    eval_path = os.path.join('results', eval_folder, 'training')
                    os.makedirs(eval_path, exist_ok=True)
                    cv.imwrite(os.path.join(eval_path, f"depth_err_{sample_name}.png"), vis)

                    # record per-image metrics for the final average
                    eval_rows_all.append([sample_name, len(errs), rmse, mae, medae, within_2m, within_10pc])
            
    if args.split == "training" and len(eval_rows_all) > 0:
        # lists are safer than casting a mixed-type ndarray
        Ns      = [row[1] for row in eval_rows_all]
        RMSRs   = [row[2] for row in eval_rows_all]
        MAEs    = [row[3] for row in eval_rows_all]
        MedAEs  = [row[4] for row in eval_rows_all]
        Pct2m   = [row[5] for row in eval_rows_all]
        Pct10pc = [row[6] for row in eval_rows_all]

        avg_rmse  = float(np.mean(RMSRs))
        avg_mae   = float(np.mean(MAEs))
        avg_medae = float(np.mean(MedAEs))
        avg_p2m   = float(np.mean(Pct2m))
        avg_p10   = float(np.mean(Pct10pc))

        print("-----------------------------------------------------")
        print(f"[ALL TRAINING] AVERAGE: RMSE={avg_rmse:.2f} m  "
            f"MAE={avg_mae:.2f} m  MedAE={avg_medae:.2f} m  "
            f"|err|<2m={avg_p2m:.1f}%  |err|<10%={avg_p10:.1f}%")

    if args.split == "testing":
        output_file.close()
