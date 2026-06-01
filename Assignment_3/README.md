# AER1515 – Assignment 3: Perception for Robotics

This repository contains my solution for AER1515 Assignment 3.  
The goal is to process a small KITTI-style dataset and implement:

1. Depth estimation and error analysis  
2. 2D bounding box detection using YOLO  
3. Instance segmentation (classical and deep learning approaches)

---

## Repository structure

- `AER1515_Assignment3.pdf` – assignment handout  
- `kitti_dataHandler.py` – helper for loading KITTI-style data  
- `part1_estimate_depth.py` – depth estimation and depth error analysis  
- `part2_yolo.py` – YOLO-based 2D bounding box detection  
- `part3_segmentation.py` – classical instance segmentation (e.g., depth-based / heuristic)  
- `part3_segmentation_dl.py` – deep learning–based instance segmentation  
- `part1_additional_output/`
  - `depth_sensitivity.png` – depth sensitivity plot  
  - `fig_triplet_000001.png` – sample triplet (RGB, depth, error) used in the report  
- `yolo/`
  - `yolov3.cfg` – YOLOv3 configuration file  
  - `yolov3.weights` – YOLOv3 pretrained weights  
  - `coco.names` – COCO class labels  
- `data/`
  - `train/` – training images and ground truth
    - `left/` – left RGB images  
    - `disparity/` – disparity maps  
    - `gt_depth/` – ground-truth depth maps  
    - `gt_labels/` – ground-truth 2D bounding box labels  
    - `gt_segmentation/` – ground-truth segmentations  
    - `est_depth/` – estimated depth maps  
    - `depth_error/` – depth error images  
    - `est_labels/` – estimated bounding box labels  
    - `est_segmentation/` – instance segmentation (DL) results  
    - `est_segmentation_classic/` – instance segmentation (classical) results  
    - `left_labeled/` – RGB images with drawn bounding boxes  
  - `test/` – test images and predictions with the same structure as `train/` without ground truth folders

---

## Environment and dependencies

The code was tested with:

- Python 3.14.0

Install the required packages with:

```bash
pip install -r requirements.txt
```

## How to run
All commands below assume you are in the root folder of the repository.
1. Depth estimation and error analysis
- Set `SPLIT` to `"train"` or `"test"`.
- Run:
```bash
python part1_estimate_depth.py
```

Outputs:
data/train/est_depth/
data/test/est_depth/
data/train/depth_error/
part1_additional_output/depth_sensitivity.png
part1_additional_output/fig_triplet_000001.png

2. 2D bounding box detection (YOLO)
- Set `SPLIT` to `"train"` or `"test"`.
- Run:
```bash
python part2_yolo.py
```

Outputs:
data/train/left/
data/test/left/
data/train/est_labels/
data/test/est_labels/
data/train/left_labeled/
data/test/left_labeled/

3. Instance segmentation
There are two segmentation approaches.
3.1. Classical segmentation
- Set `SPLIT` to `"train"` or `"test"`.
- Run:
```bash
python part3_segmentation.py
```

Outputs:
data/train/est_segmentation_classic/
data/test/est_segmentation_classic/

3.2 Deep learning segmentation
- Set `SPLIT` to `"train"` or `"test"`.
- Run:
```bash
python part3_segmentation_dl.py
```

Outputs
data/train/est_segmentation/
data/test/est_segmentation/