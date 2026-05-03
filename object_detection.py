import cv2
from ultralytics import YOLO

model = YOLO("yolov8n.pt")
confidence_threshold = 0.45

important_classes = [
    "person",
    "car",
    "truck",
    "bus",
    "bicycle",
    "motorcycle"
]


def draw_center_zone(frame):
    height, width, _ = frame.shape

    zone_left = int(width * 0.42)
    zone_right = int(width * 0.58)

    cv2.rectangle(frame, (zone_left, 0), (zone_right, height), (255, 0, 0), 2)
    cv2.putText(frame, "CENTER ZONE", (zone_left, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)

    return zone_left, zone_right


def check_center(box_center_x, zone_left, zone_right):
    return zone_left <= box_center_x <= zone_right


def check_near(x1, y1, x2, y2, frame_height, frame_width):
    box_area = (x2 - x1) * (y2 - y1)
    frame_area = frame_height * frame_width

    if y2 > frame_height * 0.55:
        return True

    if box_area > frame_area * 0.02:
        return True

    return False


def choose_main_object(current_best, new_object):
    if current_best is None:
        return new_object

    def get_score(obj):
        score = 0

        if obj["in_center"]:
            score += 3
        if obj["near"]:
            score += 3

        if obj["label"] in ["car", "truck", "bus", "motorcycle", "bicycle"]:
            score += 3
        elif obj["label"] == "person":
            score += 1

        score += obj["confidence"]
        return score

    if get_score(new_object) > get_score(current_best):
        return new_object

    return current_best


def detect_objects(frame):
    object_detected = False
    object_in_center = False
    object_near = False
    obstacle_on_left = False
    obstacle_on_right = False
    main_object_label = "None"
    main_object_confidence = 0.0

    annotated_frame = frame.copy()
    zone_left, zone_right = draw_center_zone(annotated_frame)
    best_object = None

    results = model(annotated_frame, verbose=False)
    boxes = results[0].boxes

    frame_height, frame_width = annotated_frame.shape[:2]
    image_center = frame_width // 2

    for box in boxes:
        confidence = float(box.conf[0])
        class_id = int(box.cls[0])
        label = model.names[class_id]

        if label not in important_classes:
            continue

        if confidence < confidence_threshold:
            continue

        object_detected = True

        x1, y1, x2, y2 = map(int, box.xyxy[0])

        box_center_x = (x1 + x2) // 2
        in_center = check_center(box_center_x, zone_left, zone_right)
        near = check_near(x1, y1, x2, y2, frame_height, frame_width)

        if box_center_x < image_center:
            obstacle_on_left = True
        elif box_center_x > image_center:
            obstacle_on_right = True

        current_object = {
            "label": label,
            "confidence": confidence,
            "in_center": in_center,
            "near": near
        }

        best_object = choose_main_object(best_object, current_object)

        color = (0, 255, 0)
        if in_center and near:
            color = (0, 0, 255)
        elif in_center:
            color = (0, 165, 255)

        cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(annotated_frame, f"{label} {confidence:.2f}", (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        if in_center:
            cv2.putText(annotated_frame, "CENTER", (x1, y2 + 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        if near:
            cv2.putText(annotated_frame, "NEAR", (x1, y2 + 45),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    if best_object is not None:
        object_in_center = best_object["in_center"]
        object_near = best_object["near"]
        main_object_label = best_object["label"]
        main_object_confidence = best_object["confidence"]

    return (
        annotated_frame,
        object_detected,
        object_in_center,
        object_near,
        obstacle_on_left,
        obstacle_on_right,
        main_object_label,
        main_object_confidence
    )


def get_object_data(frame):
    annotated_frame, object_detected, object_in_center, object_near, obstacle_on_left, obstacle_on_right, main_object_label, main_object_confidence = detect_objects(frame)

    return {
        "object_detected": object_detected,
        "object_in_center": object_in_center,
        "object_near": object_near,
        "obstacle_on_left": obstacle_on_left,
        "obstacle_on_right": obstacle_on_right,
        "main_object_label": main_object_label,
        "main_object_confidence": main_object_confidence,
        "frame": annotated_frame
    }