# Assignment2 — Feature matching & Point cloud registration

This repository contains two related assignments/tools used for feature matching / correspondence and point-cloud registration.

Top-level folders
- `Feature_Matching_Correspondence/` — code and data for feature detection, matching and evaluation.
- `Point_Cloud_Registration/` — code and data for point-cloud registration (ICP).

## Requirements
- Python 3.8
- numpy
- pandas
- matplotlib
- opencv-python

You can install the Python dependencies in a virtual environment, for example:

```bash
python -m venv .venv
source .venv/bin/activate
pip install numpy pandas matplotlib opencv-python
```

## How to run

Note: both scripts expect you to run them from inside their respective directories. Change into the folder before running.

1) Feature matching / correspondence

```bash
cd Feature_Matching_Correspondence
python starter_code_feature.py
```

What this does
- Runs the feature matching pipeline (see `starter_code_feature.py`).
- Outputs are written into the `Feature_Matching_Correspondence/results/` directory. Subfolders include:
  - `features/` — extracted feature files (training/testing)
  - `features_orb/` — features using ORB (training/testing)
  - `matches/` — pairwise matches computed from features (training/testing)
  - `matches_ransac/` — matches filtered with RANSAC (training/testing)
  - `matches_ransac_orb/` — RANSAC-filtered matches using ORB (training/testing)
  - `eval/` and `eval_ransac/`, `eval_ransac_orb/` — evaluation outputs (training)

  Command-line arguments for `starter_code_feature.py`
  -----------------------------------------------
  `starter_code_feature.py` accepts three optional command-line flags. They control which split to run, which detector to use, and how outlier rejection is performed.

  - `--split {training,testing}` (default: `training`)
    - Selects the dataset split to process. `training` uses the images in `training/left` and `training/right` and produces evaluation outputs under the `results/*/training` folders. `testing` uses `test/left` and `test/right` and writes results to `results/*/testing` and a `P3_result.txt`.

  - `--outlier {epipolar,ransac}` (default: `ransac`)
    - Choose the outlier rejection method used after initial descriptor matching:
      - `epipolar` — performs simple stereo geometry checks (useful when stereo is rectified). The code applies an epipolar tolerance and disparity checks to compute depth.
      - `ransac` — runs RANSAC on the matched keypoint pairs (via `cv.findFundamentalMat`) to filter inliers. This is the default and the recommended mode for robust matching.

  - `--detector {sift,orb}` (default: `orb`)
    - Select the local feature detector/descriptor:
      - `sift` — SIFT feature detector and floating-point descriptors. When using SIFT the code uses a FLANN KD-tree matcher and a stricter ratio test.
      - `orb` — ORB (binary) features and a FLANN-LSH matcher tuned for binary descriptors. ORB is faster but less precise than SIFT for some scenes.

  Notes and caveats
  - The combination `--detector orb --outlier epipolar` is not tested and will raise an error.
  - Example commands:

  ```bash
  # Run training with default options (ORB + RANSAC)
  cd Feature_Matching_Correspondence
  python starter_code_feature.py --split training

  # Run testing with SIFT + RANSAC
  python starter_code_feature.py --split testing --detector sift --outlier ransac
  ```


There are two small text files at the top-level of the folder that may be useful:
- `example.txt` — small example/notes file
- `P3_result.txt` — result summary produced by the assignment scripts

2) Point-cloud registration (ICP)

```bash
cd Point_Cloud_Registration
python starter_code_registration.py
```

What this does
- Runs the ICP registration routine implemented in `starter_code_registration.py` over the provided training and test pairs.
- The script saves results into `Point_Cloud_Registration/results/`.

Key output files you will find
- `{name}_pose.csv` — a 4x4 estimated homogeneous pose matrix (source -> target) saved as CSV for each pair (e.g. `bunny_pose.csv`, `dragon_pose.csv`, `armadillo_pose.csv`).
- `{name}_pose_error.txt` — (training pairs only) rotation and translation error vs the provided ground truth.
- `{name}_registration.png` — before/after 3D scatter visualization saved as PNG.
- `{name}_loss.png` — ICP loss curve over iterations.
- `{name}_translations.png` — estimated translation components over iterations.
- Additional CSV files under `results/` may include per-dataset logs like pose CSVs and pose error text files.

## Project structure (short)

Feature_Matching_Correspondence/
- `starter_code_feature.py` — main script for feature detection/matching/evaluation
- `results/` — output directory with subfolders described above

Point_Cloud_Registration/
- `starter_code_registration.py` — main ICP script
- `training/` and `test/` — input CSVs for source/target point clouds
- `results/` — output folder with pose CSVs, plots and error files


