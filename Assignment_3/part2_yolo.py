import numpy as np
import time
import cv2
import os

# ----------------- Detection + label saving ----------------- #

def detect_cars(image_path, out_img_path, out_label_path):
    ###########################################################
    # OPTIONS
    ###########################################################
    yolo_dir = 'yolo'

    # minimum probability to filter weak detections
    confidence_th = 0.5

    # threshold when applying non-maxima suppression
    threshold = 0.35
    ###########################################################

    # load the COCO class labels our YOLO model was trained on
    labelsPath = os.path.sep.join([yolo_dir, "coco.names"])
    LABELS = open(labelsPath).read().strip().split("\n")

    # initialize a list of colors to represent each possible class label
    np.random.seed(42)
    COLORS = np.random.randint(0, 255, size=(len(LABELS), 3), dtype="uint8")

    # derive the paths to the YOLO weights and model configuration
    weightsPath = os.path.sep.join([yolo_dir, "yolov3.weights"])
    configPath = os.path.sep.join([yolo_dir, "yolov3.cfg"])

    # load our YOLO object detector trained on COCO dataset (80 classes)
    print("[INFO] loading YOLO from disk...")
    net = cv2.dnn.readNetFromDarknet(configPath, weightsPath)

    # load our input image and grab its spatial dimensions
    image = cv2.imread(image_path)
    (H, W) = image.shape[:2]

    # determine only the *output* layer names that we need from YOLO
    ln = net.getLayerNames()
    ln = [ln[i - 1] for i in net.getUnconnectedOutLayers()]

    # construct a blob from the input image and then perform a forward pass
    blob = cv2.dnn.blobFromImage(image, 1 / 255.0, (416, 416),
                                 swapRB=True, crop=False)
    net.setInput(blob)
    start = time.time()
    layerOutputs = net.forward(ln)
    end = time.time()

    print("[INFO] YOLO took {:.6f} seconds".format(end - start))

    # initialize lists of detected bounding boxes, confidences, and class IDs
    boxes = []
    confidences = []
    classIDs = []

    # loop over each of the layer outputs
    for output in layerOutputs:
        for detection in output:
            scores = detection[5:]
            classID = np.argmax(scores)
            confidence = scores[classID]

            if confidence > confidence_th:
                # keep only cars
                if LABELS[classID] != 'car':
                    continue

                # YOLO returns center x,y,w,h (normalized to image size)
                box = detection[0:4] * np.array([W, H, W, H])
                (centerX, centerY, width, height) = box.astype("int")

                x = int(centerX - (width / 2))
                y = int(centerY - (height / 2))

                boxes.append([x, y, int(width), int(height)])
                confidences.append(float(confidence))
                classIDs.append(classID)

    # apply non-maxima suppression
    idxs = cv2.dnn.NMSBoxes(boxes, confidences, confidence_th, threshold)

    label_lines = []

    if len(idxs) > 0:
        for i in idxs.flatten():
            (x, y) = (boxes[i][0], boxes[i][1])
            (w, h) = (boxes[i][2], boxes[i][3])

            # draw box on image
            color = [int(c) for c in COLORS[classIDs[i]]]
            cv2.rectangle(image, (x, y), (x + w, y + h), color, 2)
            text = "car: {:.4f}".format(confidences[i])
            cv2.putText(image, text, (x, y - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

            # convert to (x_left, y_top, x_right, y_bottom) = KITTI order
            x_left   = x
            y_top    = y
            x_right  = x + w
            y_bottom = y + h

            # KITTI-style line:
            # type truncation occlusion alpha x_left y_top x_right y_bottom
            #   h w l x y z ry
            line = (
                "Car 0.00 0 0.00 "
                f"{x_left:.2f} {y_top:.2f} {x_right:.2f} {y_bottom:.2f} "
                "0.00 0.00 0.00 0.00 0.00 0.00 0.00\n"
            )
            label_lines.append(line)

    # save labeled image
    os.makedirs(os.path.dirname(out_img_path), exist_ok=True)
    cv2.imwrite(out_img_path, image)

    # save labels (one file per image)
    os.makedirs(os.path.dirname(out_label_path), exist_ok=True)
    with open(out_label_path, "w") as f:
        for line in label_lines:
            f.write(line)

# ----------------- Evaluation utilities ----------------- #

def parse_kitti_boxes(label_path):
    """
    Parse KITTI-style label file and return an array of 2D boxes
    [x_left, y_top, x_right, y_bottom] for 'Car' objects.
    """
    boxes = []
    if not os.path.exists(label_path):
        return np.zeros((0, 4), dtype=np.float32)

    with open(label_path, "r") as f:
        for line in f:
            if not line.strip():
                continue
            parts = line.split()
            obj_type = parts[0]
            if obj_type != "Car":
                continue
            x_left  = float(parts[4])
            y_top   = float(parts[5])
            x_right = float(parts[6])
            y_bottom = float(parts[7])
            boxes.append([x_left, y_top, x_right, y_bottom])

    if len(boxes) == 0:
        return np.zeros((0, 4), dtype=np.float32)
    return np.array(boxes, dtype=np.float32)


def compute_iou(boxA, boxB):
    """
    Compute IoU between two boxes [x1, y1, x2, y2].
    """
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])

    interW = max(0.0, xB - xA)
    interH = max(0.0, yB - yA)
    interArea = interW * interH

    if interArea <= 0:
        return 0.0

    boxAArea = max(0.0, (boxA[2] - boxA[0]) * (boxA[3] - boxA[1]))
    boxBArea = max(0.0, (boxB[2] - boxB[0]) * (boxB[3] - boxB[1]))

    union = boxAArea + boxBArea - interArea
    if union <= 0:
        return 0.0

    return interArea / union


def evaluate_detections(gt_dir, est_dir, image_names, iou_thresh=0.5):
    """
    Greedy matching of estimated boxes to GT boxes using IoU >= iou_thresh.
    Prints precision, recall, F1, and mean IoU over matched boxes.
    """
    total_TP = 0
    total_FP = 0
    total_FN = 0
    matched_ious = []

    for img_name in image_names:
        base = img_name.replace(".png", ".txt")
        gt_path = os.path.join(gt_dir, base)
        est_path = os.path.join(est_dir, base)

        gt_boxes = parse_kitti_boxes(gt_path)
        est_boxes = parse_kitti_boxes(est_path)

        if gt_boxes.shape[0] == 0 and est_boxes.shape[0] == 0:
            continue

        used_gt = set()

        # match each estimated box to the best unused GT box
        for e_idx, e_box in enumerate(est_boxes):
            best_iou = 0.0
            best_gt_idx = -1
            for g_idx, g_box in enumerate(gt_boxes):
                if g_idx in used_gt:
                    continue
                iou = compute_iou(e_box, g_box)
                if iou > best_iou:
                    best_iou = iou
                    best_gt_idx = g_idx

            if best_iou >= iou_thresh and best_gt_idx >= 0:
                total_TP += 1
                used_gt.add(best_gt_idx)
                matched_ious.append(best_iou)
            else:
                total_FP += 1

        # any GT box not matched is a FN
        total_FN += (gt_boxes.shape[0] - len(used_gt))

    precision = total_TP / (total_TP + total_FP) if (total_TP + total_FP) > 0 else 0.0
    recall = total_TP / (total_TP + total_FN) if (total_TP + total_FN) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    mean_iou = float(np.mean(matched_ious)) if len(matched_ious) > 0 else 0.0

    print("========== Detection evaluation (IoU >= {:.2f}) ==========".format(iou_thresh))
    print(f"True positives: {total_TP}")
    print(f"False positives: {total_FP}")
    print(f"False negatives: {total_FN}")
    print(f"Precision: {precision:.3f}")
    print(f"Recall:    {recall:.3f}")
    print(f"F1 score:  {f1:.3f}")
    print(f"Mean IoU (matched boxes): {mean_iou:.3f}")


# ----------------- Main ----------------- #

if __name__ == "__main__":
    SPLIT = 'train'  # 'train' or 'test'

    if SPLIT == 'train':
        images = ['{i:06d}.png'.format(i=i) for i in range(1, 11)]
    elif SPLIT == 'test':
        images = ['{i:06d}.png'.format(i=i) for i in range(11, 16)]
    else:
        raise ValueError("Invalid split")

    for img_name in images:
        print(f"Processing image: {img_name}")
        image_path = os.path.join('data', SPLIT, 'left', img_name)
        out_img_path = os.path.join('data', SPLIT, 'left_labeled', img_name)
        out_label_path = os.path.join('data', SPLIT, 'est_labels',
                                      img_name.replace('.png', '.txt'))
        detect_cars(image_path, out_img_path, out_label_path)

    # Only evaluate on the training split where GT labels are available
    if SPLIT == 'train':
        gt_dir = os.path.join('data', 'train', 'gt_labels')
        est_dir = os.path.join('data', 'train', 'est_labels')
        evaluate_detections(gt_dir, est_dir, images, iou_thresh=0.5)
