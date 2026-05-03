import cv2
import numpy as np

def region_of_interest(img):
    height, width = img.shape[:2]
    mask = np.zeros_like(img)

    polygon = np.array([[
        (int(width * 0.08), height),
        (int(width * 0.42), int(height * 0.60)),
        (int(width * 0.58), int(height * 0.60)),
        (int(width * 0.92), height)
    ]], dtype=np.int32)

    if len(img.shape) == 2:
        cv2.fillPoly(mask, polygon, 255)
    else:
        cv2.fillPoly(mask, polygon, (255, 255, 255))

    masked = cv2.bitwise_and(img, mask)
    return masked


def separate_lines(lines, frame_width):
    left_lines = []
    right_lines = []

    if lines is None:
        return left_lines, right_lines

    center_x = frame_width // 2

    for line in lines:
        x1, y1, x2, y2 = line[0]

        if x2 - x1 == 0:
            continue

        slope = (y2 - y1) / (x2 - x1)
        intercept = y1 - slope * x1
        line_length = np.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)

        if abs(slope) < 0.4:
            continue

        if line_length < 40:
            continue

        if slope < 0 and x1 < center_x and x2 < center_x:
            left_lines.append((slope, intercept))
        elif slope > 0 and x1 > center_x and x2 > center_x:
            right_lines.append((slope, intercept))

    return left_lines, right_lines


def average_line(frame, line_parameters):
    if len(line_parameters) == 0:
        return None

    slope_avg = 0
    intercept_avg = 0

    for slope, intercept in line_parameters:
        slope_avg += slope
        intercept_avg += intercept

    slope_avg /= len(line_parameters)
    intercept_avg /= len(line_parameters)

    y1 = frame.shape[0]
    y2 = int(frame.shape[0] * 0.58)

    if slope_avg == 0:
        return None

    x1 = int((y1 - intercept_avg) / slope_avg)
    x2 = int((y2 - intercept_avg) / slope_avg)

    return np.array([x1, y1, x2, y2])


def draw_lane_lines(frame, left_line, right_line):
    line_image = np.zeros_like(frame)

    if left_line is not None:
        x1, y1, x2, y2 = left_line
        cv2.line(line_image, (x1, y1), (x2, y2), (0, 255, 0), 5)

    if right_line is not None:
        x1, y1, x2, y2 = right_line
        cv2.line(line_image, (x1, y1), (x2, y2), (0, 255, 0), 5)

    combined = cv2.addWeighted(frame, 0.8, line_image, 1, 1)
    return combined


def get_lane_info(frame, left_line, right_line):
    lane_found = False
    lane_center = None
    lane_offset = 0

    image_center = frame.shape[1] // 2

    if left_line is not None and right_line is not None:
        left_x_bottom = left_line[0]
        right_x_bottom = right_line[0]

        lane_center = (left_x_bottom + right_x_bottom) // 2
        lane_offset = lane_center - image_center
        lane_found = True

    return lane_found, lane_center, lane_offset


def detect_lanes(frame):
    blur = cv2.GaussianBlur(frame, (5, 5), 0)

    hls = cv2.cvtColor(blur, cv2.COLOR_BGR2HLS)

    lower_white = np.array([0, 180, 0], dtype=np.uint8)
    upper_white = np.array([255, 255, 255], dtype=np.uint8)
    white_mask = cv2.inRange(hls, lower_white, upper_white)

    roi = region_of_interest(white_mask)

    edges = cv2.Canny(roi, 50, 150)

    lines = cv2.HoughLinesP(
        edges,
        1,
        np.pi / 180,
        20,
        minLineLength=25,
        maxLineGap=120
    )

    left_lines, right_lines = separate_lines(lines, frame.shape[1])

    left_avg = average_line(frame, left_lines)
    right_avg = average_line(frame, right_lines)

    lane_output = draw_lane_lines(frame.copy(), left_avg, right_avg)
    lane_found, lane_center, lane_offset = get_lane_info(frame, left_avg, right_avg)

    image_center = frame.shape[1] // 2

    cv2.line(
        lane_output,
        (image_center, frame.shape[0]),
        (image_center, int(frame.shape[0] * 0.60)),
        (255, 0, 0),
        2
    )

    if lane_found:
        cv2.line(
            lane_output,
            (lane_center, frame.shape[0]),
            (lane_center, int(frame.shape[0] * 0.60)),
            (0, 0, 255),
            2
        )

    return lane_output, lane_found, lane_center, lane_offset, edges, roi


def get_lane_data(frame):
    lane_output, lane_found, lane_center, lane_offset, edges, roi = detect_lanes(frame)

    return {
        "lane_found": lane_found,
        "lane_offset": lane_offset,
        "frame": lane_output
    }