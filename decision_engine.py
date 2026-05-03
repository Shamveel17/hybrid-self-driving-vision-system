from collections import deque, Counter


class DecisionEngine:
    """
    Research-backed, practical rule-based decision engine for a monocular
    lane + object detection self-driving project.

    Core ideas used:
    1. Safety-first hierarchy: obstacle avoidance > lane keeping
    2. Normalized lane offset instead of raw pixel-only thresholds
    3. Persistence across frames to reduce flicker / one-frame false alarms
    4. Confidence-aware obstacle handling
    """

    def __init__(self, history_len=5, danger_persistence=2, caution_persistence=2):
        self.decision_history = deque(maxlen=history_len)
        self.reason_history = deque(maxlen=history_len)

        self.center_near_counter = 0
        self.center_counter = 0
        self.lane_missing_counter = 0

        self.danger_persistence = danger_persistence
        self.caution_persistence = caution_persistence

    def _lane_action_from_offset(self, lane_offset_px, frame_width):
        """
        Convert lane offset into a scale-independent ratio.
        """
        if frame_width <= 0:
            return "SLOW", "Invalid frame width"

        offset_ratio = lane_offset_px / frame_width

        # Thresholds chosen as practical lane-center deviation bands
        # and intended to reflect increasing lateral drift severity.
        slight = 0.03   # 3% of frame width
        medium = 0.07   # 7% of frame width
        large = 0.12    # 12% of frame width

        if offset_ratio <= -large:
            return "TURN LEFT", "Large left lane deviation"
        elif offset_ratio <= -medium:
            return "MOVE LEFT", "Moderate left lane deviation"
        elif offset_ratio <= -slight:
            return "SLIGHT LEFT", "Small left lane deviation"

        elif offset_ratio >= large:
            return "TURN RIGHT", "Large right lane deviation"
        elif offset_ratio >= medium:
            return "MOVE RIGHT", "Moderate right lane deviation"
        elif offset_ratio >= slight:
            return "SLIGHT RIGHT", "Small right lane deviation"

        return "FORWARD", "Vehicle close to lane center"

    def _smooth_output(self, decision, reason):
        self.decision_history.append(decision)
        self.reason_history.append(reason)

        stable_decision = Counter(self.decision_history).most_common(1)[0][0]
        stable_reason = Counter(self.reason_history).most_common(1)[0][0]
        return stable_decision, stable_reason

    def update(
        self,
        lane_found,
        lane_offset,
        frame_width,
        object_detected,
        object_in_center,
        object_near,
        obstacle_on_left=False,
        obstacle_on_right=False,
        object_confidence=0.0
    ):
        """
        Inputs:
            lane_found: bool
            lane_offset: signed pixel offset from image center
            frame_width: current frame width in pixels
            object_detected: bool
            object_in_center: bool
            object_near: bool
            obstacle_on_left: bool
            obstacle_on_right: bool
            object_confidence: float in [0,1]

        Returns:
            stable_decision, stable_reason
        """

        # -----------------------------
        # 1. Update persistence counters
        # -----------------------------
        if object_detected and object_in_center and object_near and object_confidence >= 0.40:
            self.center_near_counter += 1
        else:
            self.center_near_counter = 0

        if object_detected and object_in_center and object_confidence >= 0.35:
            self.center_counter += 1
        else:
            self.center_counter = 0

        if not lane_found:
            self.lane_missing_counter += 1
        else:
            self.lane_missing_counter = 0

        # -----------------------------
        # 2. Highest priority: imminent frontal conflict
        # Inspired by FCW/AEB style "too close / imminent" logic
        # -----------------------------
        if self.center_near_counter >= self.danger_persistence:
            return self._smooth_output("STOP", "Persistent near obstacle in travel path")

        # -----------------------------
        # 3. Center obstacle ahead but not critical yet
        # -----------------------------
        if self.center_counter >= self.caution_persistence:
            # If lane is available, bias gently away from obstacle
            if lane_found:
                if lane_offset < 0:
                    return self._smooth_output("MOVE LEFT", "Center obstacle ahead, left escape bias")
                elif lane_offset > 0:
                    return self._smooth_output("MOVE RIGHT", "Center obstacle ahead, right escape bias")
            return self._smooth_output("SLOW", "Obstacle ahead in central path")

        # -----------------------------
        # 4. Side obstacle handling
        # -----------------------------
        if object_detected and object_near and object_confidence >= 0.35:
            if obstacle_on_left and not obstacle_on_right:
                return self._smooth_output("SLIGHT RIGHT", "Avoiding nearby obstacle on left")
            if obstacle_on_right and not obstacle_on_left:
                return self._smooth_output("SLIGHT LEFT", "Avoiding nearby obstacle on right")
            return self._smooth_output("SLOW", "Nearby obstacle detected")

        # -----------------------------
        # 5. Lane missing handling
        # -----------------------------
        if self.lane_missing_counter >= 2:
            if object_detected:
                return self._smooth_output("STOP", "Lane lost and obstacle present")
            return self._smooth_output("SLOW", "Lane lost, proceeding cautiously")

        # -----------------------------
        # 6. Normal lane-following correction
        # -----------------------------
        if lane_found:
            decision, reason = self._lane_action_from_offset(lane_offset, frame_width)
            return self._smooth_output(decision, reason)

        # -----------------------------
        # 7. Fallback
        # -----------------------------
        return self._smooth_output("SLOW", "Fallback safe state")