import cv2
import os
import csv
from collections import deque, Counter
from decision_engine import DecisionEngine
from metrics import FPSCounter
from lane_detection import get_lane_data
from object_detection import get_object_data


def get_confidence_level(lane_found, object_detected, object_in_center, object_near):
    if lane_found and not object_detected:
        return "HIGH", (0, 255, 0)

    if lane_found and object_detected:
        if object_in_center and object_near:
            return "LOW", (0, 0, 255)
        return "MEDIUM", (0, 165, 255)

    if not lane_found and object_detected:
        return "LOW", (0, 0, 255)

    return "LOW", (0, 0, 255)


def get_status_level(object_detected, object_in_center, object_near):
    if object_detected and object_in_center and object_near:
        return "DANGER", (0, 0, 255)

    if object_detected:
        return "CAUTION", (0, 165, 255)

    return "SAFE", (0, 255, 0)


def draw_direction_arrow(frame, decision):
    h, w = frame.shape[:2]

    start_point = (w // 2, h - 40)
    color = (0, 255, 0)
    thickness = 4
    tip_length = 0.35

    if decision in ["FORWARD", "SLOW", "STOP"]:
        end_point = (w // 2, h - 120)

    elif decision in ["TURN LEFT", "MOVE LEFT", "SLIGHT LEFT"]:
        end_point = (w // 2 - 100, h - 120)

    elif decision in ["TURN RIGHT", "MOVE RIGHT", "SLIGHT RIGHT"]:
        end_point = (w // 2 + 100, h - 120)

    else:
        end_point = (w // 2, h - 120)

    if decision == "STOP":
        color = (0, 0, 255)
    elif decision == "SLOW":
        color = (0, 165, 255)

    cv2.arrowedLine(frame, start_point, end_point, color, thickness, tipLength=tip_length)
    return frame

def draw_dashboard(frame, lane_data, object_data, decision, reason, fps):
    green = (0, 255, 0)
    red = (0, 0, 255)
    yellow = (0, 255, 255)
    orange = (0, 165, 255)
    cyan = (255, 255, 0)
    white = (255, 255, 255)

    lane_found = lane_data["lane_found"]
    lane_offset = lane_data["lane_offset"]

    object_detected = object_data["object_detected"]
    object_in_center = object_data["object_in_center"]
    object_near = object_data["object_near"]
    obstacle_on_left = object_data["obstacle_on_left"]
    obstacle_on_right = object_data["obstacle_on_right"]

    confidence_text, confidence_color = get_confidence_level(
        lane_found, object_detected, object_in_center, object_near
    )

    status_text, status_color = get_status_level(
        object_detected, object_in_center, object_near
    )

    overlay = frame.copy()
    cv2.rectangle(overlay, (10, 10), (500, 430), (40, 40, 40), -1)
    frame = cv2.addWeighted(overlay, 0.35, frame, 0.65, 0)

    # Project title
    cv2.putText(frame, "HYBRID SELF-DRIVING SYSTEM", (20, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, cyan, 2)

    cv2.putText(frame, f"FPS: {fps}", (20, 65),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, white, 2)

    cv2.putText(frame, f"Lane Found: {lane_found}", (20, 100),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, green if lane_found else red, 2)

    cv2.putText(frame, f"Offset: {lane_offset}", (20, 135),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, yellow, 2)

    cv2.putText(frame, f"Object Detected: {object_detected}", (20, 170),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, yellow, 2)

    cv2.putText(frame, f"Object In Center: {object_in_center}", (20, 205),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, yellow, 2)

    cv2.putText(frame, f"Object Near: {object_near}", (20, 240),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, yellow, 2)

    cv2.putText(frame, f"Obstacle Left: {obstacle_on_left}", (20, 275),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, yellow, 2)

    cv2.putText(frame, f"Obstacle Right: {obstacle_on_right}", (20, 310),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, yellow, 2)

    cv2.putText(frame, f"Confidence: {confidence_text}", (20, 345),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, confidence_color, 2)

    cv2.putText(frame, f"Status: {status_text}", (20, 380),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, status_color, 2)

    cv2.putText(frame, f"Reason: {reason}", (20, 415),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, cyan, 2)

    decision_color = green
    if decision == "STOP":
        decision_color = red
    elif decision == "SLOW":
        decision_color = orange
    elif decision in ["TURN LEFT", "TURN RIGHT", "MOVE LEFT", "MOVE RIGHT", "SLIGHT LEFT", "SLIGHT RIGHT"]:
        decision_color = cyan

    cv2.putText(frame, f"FINAL DECISION: {decision}", (20, 465),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, decision_color, 3)

    frame = draw_direction_arrow(frame, decision)

    return frame

def plot_final_graphs(
        fps_values,
        decision_list,
        total_frames,
        lane_found_count,
        object_detected_count,
        object_center_count,
        object_near_count,
        video_name
):
    import os
    import matplotlib.pyplot as plt
    from collections import Counter

    if total_frames == 0:
        print("No frames processed. Graphs cannot be generated.")
        return

    os.makedirs("results", exist_ok=True)

    frame_numbers = list(range(1, len(fps_values) + 1))

    decision_counts = Counter(decision_list)

    lane_success_rate = (lane_found_count / total_frames) * 100
    lane_failure_rate = 100 - lane_success_rate

    object_response_values = [
        object_detected_count,
        object_center_count,
        object_near_count
    ]

    plt.figure(figsize=(14, 10))

    plt.subplot(2, 2, 1)
    plt.plot(frame_numbers, fps_values)
    plt.title("Graph 1: FPS Over Time")
    plt.xlabel("Frame Number")
    plt.ylabel("FPS")
    plt.grid(True)

    plt.subplot(2, 2, 2)
    plt.bar(decision_counts.keys(), decision_counts.values())
    plt.title("Graph 2: Decision Frequency")
    plt.xlabel("Driving Decision")
    plt.ylabel("Count")
    plt.xticks(rotation=30)

    plt.subplot(2, 2, 3)
    plt.bar(
        ["Lane Detection Success", "Lane Detection Failure"],
        [lane_success_rate, lane_failure_rate]
    )
    plt.title("Graph 3: Lane Detection Success Rate")
    plt.xlabel("Lane Detection Result")
    plt.ylabel("Percentage (%)")
    plt.ylim(0, 100)

    plt.subplot(2, 2, 4)
    plt.bar(
        ["Object Detected", "Object In Center", "Object Near"],
        object_response_values
    )
    plt.title("Graph 4: Object Response Accuracy")
    plt.xlabel("Object Response Type")
    plt.ylabel("Frame Count")
    plt.xticks(rotation=20)

    plt.tight_layout()

    graph_path = f"results/{video_name}_graphs.png"
    plt.savefig(graph_path, dpi=300)

    print(f"Graphs saved at: {graph_path}")

    plt.show()

def main():

    video_path = "data/input_video2.mp4"
    window_name = "Hybrid Self-Driving System"

    os.makedirs("results", exist_ok=True)

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print("Error: Could not open video file.")
        return

    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    fps_counter = FPSCounter()
    offset_history = deque(maxlen=5)

    engine = DecisionEngine(
        history_len=7,
        danger_persistence=2,
        caution_persistence=2
    )

    frame_count = 0

    prev_object_data = {
        "object_detected": False,
        "object_in_center": False,
        "object_near": False,
        "obstacle_on_left": False,
        "obstacle_on_right": False,
        "main_object_confidence": 0.0,
        "main_object_label": None,
        "frame": None
    }

    total_frames = 0
    lane_found_count = 0
    object_detected_count = 0
    object_center_count = 0
    object_near_count = 0

    fps_values = []
    decision_list = []
    lane_offset_values = []
    confidence_values = []

    stop_count = 0
    slow_count = 0
    forward_count = 0
    left_count = 0
    right_count = 0

    video_name = os.path.splitext(os.path.basename(video_path))[0]

    csv_path = f"results/{video_name}_performance_log.csv"
    log_file = open(csv_path, "w", newline="")
    csv_writer = csv.writer(log_file)

    csv_writer.writerow([
        "frame_number",
        "fps",
        "lane_found",
        "lane_offset",
        "object_detected",
        "object_in_center",
        "object_near",
        "obstacle_on_left",
        "obstacle_on_right",
        "object_confidence",
        "decision",
        "reason"
    ])

    while True:
        ret, frame = cap.read()

        if not ret:
            print("Video ended.")
            break

        if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
            print("Window closed by user.")
            break

        frame = cv2.resize(frame, (900, 600))

        lane_data = get_lane_data(frame)

        lane_found = lane_data.get("lane_found", False)
        lane_offset = lane_data.get("lane_offset", 0)
        lane_frame = lane_data.get("frame", frame.copy())

        offset_history.append(lane_offset)
        smoothed_offset = sum(offset_history) / len(offset_history)

        frame_count += 1

        run_yolo = frame_count % 2 == 0 or frame_count == 1

        if run_yolo:
            object_data = get_object_data(lane_frame)
            prev_object_data = {
                "object_detected": object_data.get("object_detected", False),
                "object_in_center": object_data.get("object_in_center", False),
                "object_near": object_data.get("object_near", False),
                "obstacle_on_left": object_data.get("obstacle_on_left", False),
                "obstacle_on_right": object_data.get("obstacle_on_right", False),
                "main_object_confidence": object_data.get("main_object_confidence", 0.0),
                "main_object_label": object_data.get("main_object_label", None),
                "frame": object_data.get("frame")
            }

            final_frame = object_data.get("frame")
            if final_frame is None:
                final_frame = lane_frame.copy()

        else:
            object_data = prev_object_data

            if prev_object_data.get("frame") is not None:
                final_frame = prev_object_data.get("frame").copy()
            else:
                final_frame = lane_frame.copy()

        object_detected = object_data.get("object_detected", False)
        object_in_center = object_data.get("object_in_center", False)
        object_near = object_data.get("object_near", False)
        obstacle_on_left = object_data.get("obstacle_on_left", False)
        obstacle_on_right = object_data.get("obstacle_on_right", False)
        object_confidence = object_data.get("main_object_confidence", 0.0)

        stable_decision, stable_reason = engine.update(
            lane_found=lane_found,
            lane_offset=smoothed_offset,
            frame_width=final_frame.shape[1],
            object_detected=object_detected,
            object_in_center=object_in_center,
            object_near=object_near,
            obstacle_on_left=obstacle_on_left,
            obstacle_on_right=obstacle_on_right,
            object_confidence=object_confidence
        )

        fps = fps_counter.update()

        total_frames += 1

        fps_values.append(fps)
        decision_list.append(stable_decision)
        lane_offset_values.append(smoothed_offset)
        confidence_values.append(object_confidence)

        if lane_found:
            lane_found_count += 1

        if object_detected:
            object_detected_count += 1

        if object_in_center:
            object_center_count += 1

        if object_near:
            object_near_count += 1

        if stable_decision == "STOP":
            stop_count += 1
        elif stable_decision == "SLOW":
            slow_count += 1
        elif stable_decision == "FORWARD":
            forward_count += 1
        elif "LEFT" in stable_decision:
            left_count += 1
        elif "RIGHT" in stable_decision:
            right_count += 1

        csv_writer.writerow([
            total_frames,
            round(fps, 2),
            lane_found,
            round(smoothed_offset, 2),
            object_detected,
            object_in_center,
            object_near,
            obstacle_on_left,
            obstacle_on_right,
            round(object_confidence, 2),
            stable_decision,
            stable_reason
        ])

        output_frame = draw_dashboard(
            final_frame.copy(),
            {
                "lane_found": lane_found,
                "lane_offset": int(smoothed_offset)
            },
            {
                "object_detected": object_detected,
                "object_in_center": object_in_center,
                "object_near": object_near,
                "obstacle_on_left": obstacle_on_left,
                "obstacle_on_right": obstacle_on_right
            },
            stable_decision,
            stable_reason,
            fps
        )

        cv2.imshow(window_name, output_frame)

        key = cv2.waitKey(25) & 0xFF

        if key == ord("q") or key == 27:
            print("Stopped by user.")
            break

    cap.release()
    log_file.close()
    cv2.destroyAllWindows()

    plot_final_graphs(
        fps_values=fps_values,
        decision_list=decision_list,
        total_frames=total_frames,
        lane_found_count=lane_found_count,
        object_detected_count=object_detected_count,
        object_center_count=object_center_count,
        object_near_count=object_near_count,
        video_name=video_name
    )

    if total_frames > 0:
        average_fps = sum(fps_values) / len(fps_values)
        min_fps = min(fps_values)
        max_fps = max(fps_values)

        lane_detection_rate = (lane_found_count / total_frames) * 100
        object_detection_rate = (object_detected_count / total_frames) * 100
        center_object_rate = (object_center_count / total_frames) * 100
        near_object_rate = (object_near_count / total_frames) * 100

        average_offset = sum(lane_offset_values) / len(lane_offset_values)
        average_confidence = sum(confidence_values) / len(confidence_values)

        decision_counts = Counter(decision_list)

        print("\n" + "=" * 70)
        print("FINAL PROJECT PERFORMANCE ANALYSIS")
        print("=" * 70)

        print(f"Total Frames Processed: {total_frames}")

        print("\n1. Real-Time Performance")
        print(f"Average FPS: {average_fps:.2f}")
        print(f"Minimum FPS: {min_fps:.2f}")
        print(f"Maximum FPS: {max_fps:.2f}")

        print("\n2. Lane Detection Performance")
        print(f"Lane Found Frames: {lane_found_count}")
        print(f"Lane Detection Rate: {lane_detection_rate:.2f}%")
        print(f"Average Lane Offset: {average_offset:.2f}")

        print("\n3. Object Detection Performance")
        print(f"Object Detected Frames: {object_detected_count}")
        print(f"Object Detection Rate: {object_detection_rate:.2f}%")
        print(f"Object In Center Frames: {object_center_count}")
        print(f"Object In Center Rate: {center_object_rate:.2f}%")
        print(f"Near Object Frames: {object_near_count}")
        print(f"Near Object Rate: {near_object_rate:.2f}%")
        print(f"Average Object Confidence: {average_confidence:.2f}")

        print("\n4. Decision-Making Summary")
        print(f"FORWARD Decisions: {forward_count}")
        print(f"SLOW Decisions: {slow_count}")
        print(f"STOP Decisions: {stop_count}")
        print(f"LEFT Movement Decisions: {left_count}")
        print(f"RIGHT Movement Decisions: {right_count}")

        print("\n5. Decision Frequency")
        for decision_name, count in decision_counts.items():
            percentage = (count / total_frames) * 100
            print(f"{decision_name}: {count} frames ({percentage:.2f}%)")

        print("\n6. Final Analysis")

        if average_fps >= 20:
            print("Real-Time Performance: Good real-time performance was achieved.")
        elif average_fps >= 10:
            print("Real-Time Performance: Pseudo-real-time performance was achieved, suitable for project demonstration.")
        else:
            print("Real-Time Performance: The system worked, but FPS can be improved through further optimization.")

        if lane_detection_rate >= 70:
            print("Lane Detection: Lane detection remained stable in most frames.")
        else:
            print("Lane Detection: Lane detection needs improvement under the tested conditions.")

        if object_detected_count > 0:
            print("Object Detection: YOLOv8 successfully detected road-relevant objects during testing.")
        else:
            print("Object Detection: No road-relevant object was detected in the tested video.")

        if stop_count > 0 or slow_count > 0 or left_count > 0 or right_count > 0:
            print("Decision Engine: The decision engine responded dynamically to lane and object conditions.")
        else:
            print("Decision Engine: The system mostly remained in forward-driving mode during this test.")

        print("\n7. Saved Files")
        print(f"Runtime log saved at: {csv_path}")

        print("=" * 70)

        summary_path = f"results/{video_name}_final_analysis.txt"

        with open(summary_path, "w") as file:
            file.write("FINAL PROJECT PERFORMANCE ANALYSIS\n")
            file.write("=" * 70 + "\n")
            file.write(f"Total Frames Processed: {total_frames}\n\n")

            file.write("1. Real-Time Performance\n")
            file.write(f"Average FPS: {average_fps:.2f}\n")
            file.write(f"Minimum FPS: {min_fps:.2f}\n")
            file.write(f"Maximum FPS: {max_fps:.2f}\n\n")

            file.write("2. Lane Detection Performance\n")
            file.write(f"Lane Found Frames: {lane_found_count}\n")
            file.write(f"Lane Detection Rate: {lane_detection_rate:.2f}%\n")
            file.write(f"Average Lane Offset: {average_offset:.2f}\n\n")

            file.write("3. Object Detection Performance\n")
            file.write(f"Object Detected Frames: {object_detected_count}\n")
            file.write(f"Object Detection Rate: {object_detection_rate:.2f}%\n")
            file.write(f"Object In Center Frames: {object_center_count}\n")
            file.write(f"Object In Center Rate: {center_object_rate:.2f}%\n")
            file.write(f"Near Object Frames: {object_near_count}\n")
            file.write(f"Near Object Rate: {near_object_rate:.2f}%\n")
            file.write(f"Average Object Confidence: {average_confidence:.2f}\n\n")

            file.write("4. Decision-Making Summary\n")
            file.write(f"FORWARD Decisions: {forward_count}\n")
            file.write(f"SLOW Decisions: {slow_count}\n")
            file.write(f"STOP Decisions: {stop_count}\n")
            file.write(f"LEFT Movement Decisions: {left_count}\n")
            file.write(f"RIGHT Movement Decisions: {right_count}\n\n")

            file.write("5. Decision Frequency\n")
            for decision_name, count in decision_counts.items():
                percentage = (count / total_frames) * 100
                file.write(f"{decision_name}: {count} frames ({percentage:.2f}%)\n")

        print(f"Final analysis saved at: {summary_path}")

    else:
        print("No frames were processed.")


if __name__ == "__main__":
    main()