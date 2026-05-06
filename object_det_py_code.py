# Install (runs safely even if already installed)
!pip install ultralytics opencv-python matplotlib numpy -q

import cv2
import numpy as np
from ultralytics import YOLO
import matplotlib.pyplot as plt

def get_color(class_id):
    np.random.seed(class_id * 7 + 13)
    return tuple(int(x) for x in np.random.randint(100, 255, 3))

def detect_and_count(image_path, model_path="yolov8n.pt", conf=0.4):
    # Load model
    model = YOLO(model_path)

    # Load image
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")

    # Run inference
    results = model(img, conf=conf)[0]

    boxes = results.boxes
    class_names = model.names

    class_counts = {}
    object_number = 1

    # 🔲 Draw detections
    for box in boxes:
        cls_id = int(box.cls[0])
        label = class_names[cls_id]
        conf_score = float(box.conf[0])
        x1, y1, x2, y2 = map(int, box.xyxy[0])

        color = get_color(cls_id)

        # Bounding box
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)

        # Object number
        cv2.putText(img, f"#{object_number}", (x1, y1 - 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

        # Label + confidence
        cv2.putText(img, f"{label} {conf_score:.2f}", (x1, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        class_counts[label] = class_counts.get(label, 0) + 1
        object_number += 1

    # 📊 Summary panel
    total = object_number - 1
    panel_height = 30 + 22 * len(class_counts)

    cv2.rectangle(img, (0, 0), (400, panel_height), (0, 0, 0), -1)

    cv2.putText(img, f"Total objects: {total}", (10, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    y_offset = 44
    for cls, count in sorted(class_counts.items()):
        cv2.putText(img, f"{cls}: {count}", (10, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)
        y_offset += 22

    return img, class_counts, total


# 🚀 RUN (change image name if needed)
img, counts, total = detect_and_count("test1.jpg")

# 🖼 Display image in notebook
plt.figure(figsize=(12, 7))
plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
plt.axis('off')
plt.title("Detected Objects")
plt.show()

# 🖥 Print summary
print("\n" + "="*35)
print("OBJECT DETECTION SUMMARY")
print("="*35)
print(f"Total Objects Detected: {total}\n")

for cls, count in sorted(counts.items()):
    print(f"{cls.upper():<15}: {count}")

print("="*35)