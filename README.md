# AER1515 — Perception for Robotics

**University of Toronto (UTIAS) | MEng Aerospace Science & Engineering | Fall 2025**

A graduate course covering the perception stack for autonomous systems: image classification, feature matching, stereo depth estimation, object detection, and instance segmentation — culminating in a final project on pedestrian detection and action recognition.

---

## Assignments

| Folder | Topic | Key Methods |
|--------|-------|-------------|
| [Assignment_1](Assignment_1/) | Animal face classification | Custom CNN, batch normalization, PyTorch |
| [Assignment_2](Assignment_2/) | Feature matching + point cloud registration | SIFT/ORB, RANSAC, epipolar filtering, ICP |
| [Assignment_3](Assignment_3/) | Stereo depth, YOLO detection, segmentation | Stereo disparity, YOLOv3, classical + DL segmentation |

---

## Final Project

**Pedestrian Detection and Action Recognition on TITAN**

A two-stage pipeline: YOLO11n fine-tuned for pedestrian detection, followed by an R3D18 (3D ResNet) video backbone for multi-label action recognition across 5 behavioral categories (atomic actions, simple context, complex context, communicative, transportive). Trained on the TITAN autonomous driving dataset with focal loss and rare-class weighted sampling.

[![AER1515 Final Project Presentation](https://img.youtube.com/vi/CaRRNdxRcNQ/maxresdefault.jpg)](https://www.youtube.com/watch?v=CaRRNdxRcNQ)

→ [**Code repository**](https://github.com/adamakio/Pedestrian-Detection-and-Action-Recognition)  
→ [**Final report**](AER1515_FinalReport_ZouhairAdamHamaimou.pdf)

---

## Skills Demonstrated

- **Image classification:** CNN design, training pipelines, PyTorch
- **Feature matching:** SIFT/ORB detection, descriptor matching, RANSAC, epipolar geometry
- **3D perception:** Stereo depth estimation, ICP point cloud registration
- **Object detection:** YOLOv3 (inference), YOLO11n (fine-tuning on custom dataset)
- **Instance segmentation:** Classical (depth-based) and deep learning approaches
- **Video understanding:** 3D ResNet (R3D18), temporal clip sampling, multi-head classification

## Tools

Python · PyTorch · Ultralytics · OpenCV · NumPy · Matplotlib · torchvision
