import cv2
import numpy as np
import mediapipe as mp

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

# Each stroke = list of points
strokes = []
redo_stack = []
current_stroke = None

draw_color = (0, 0, 255)  # Red
thickness = 4

def smooth_points(points):
    if len(points) < 3:
        return points
    smoothed = []
    for i in range(1, len(points) - 1):
        x = int((points[i-1][0] + points[i][0] + points[i+1][0]) / 3)
        y = int((points[i-1][1] + points[i][1] + points[i+1][1]) / 3)
        smoothed.append((x, y))
    return smoothed

while True:
    success, frame = cap.read()
    if not success:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    if result.multi_hand_landmarks:
        for handLms in result.multi_hand_landmarks:
            lm = handLms.landmark

            index_finger = lm[8]
            middle_finger = lm[12]

            ix, iy = int(index_finger.x * w), int(index_finger.y * h)

            index_up = index_finger.y < lm[6].y
            middle_up = middle_finger.y < lm[10].y

            # Drawing mode: only index finger up
            if index_up and not middle_up:
                if current_stroke is None:
                    current_stroke = []
                    redo_stack.clear()  # new draw clears redo history
                current_stroke.append((ix, iy))

            # Finish stroke: both fingers up
            if index_up and middle_up:
                if current_stroke is not None and len(current_stroke) > 1:
                    strokes.append(smooth_points(current_stroke))
                current_stroke = None

            mp_draw.draw_landmarks(frame, handLms, mp_hands.HAND_CONNECTIONS)

    # Draw all stored strokes
    for stroke in strokes:
        for i in range(1, len(stroke)):
            cv2.line(frame, stroke[i-1], stroke[i], draw_color, thickness)

    # Draw current stroke
    if current_stroke:
        for i in range(1, len(current_stroke)):
            cv2.line(frame, current_stroke[i-1], current_stroke[i], draw_color, thickness)

    # UI text
    cv2.putText(frame, "Z: Undo | Y: Redo | C: Clear | Q: Quit",
                (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)

    cv2.imshow("Gesture Doodle", frame)

    key = cv2.waitKey(1) & 0xFF

    # Quit
    if key == ord('q') or key == ord('Q'):
        break

    # Undo
    if key == ord('z') or key == ord('Z'):
        if strokes:
            redo_stack.append(strokes.pop())

    # Redo
    if key == ord('y') or key == ord('Y'):
        if redo_stack:
            strokes.append(redo_stack.pop())

    # Clear all
    if key == ord('c') or key == ord('C'):
        strokes.clear()
        redo_stack.clear()
        current_stroke = None

cap.release()
cv2.destroyAllWindows()
