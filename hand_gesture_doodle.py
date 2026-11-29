import cv2
import mediapipe as mp
import numpy as np
import math
import os
import pytesseract
from PIL import Image
import time

# 🔴 SET THIS PATH IF NEEDED
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

# ---------------- GET SCREEN RESOLUTION ----------------
temp_cap = cv2.VideoCapture(0)
SCREEN_W = int(temp_cap.get(cv2.CAP_PROP_FRAME_WIDTH))
SCREEN_H = int(temp_cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
temp_cap.release()

# Fallback if camera doesn't give full resolution
if SCREEN_W < 800:
    SCREEN_W = 1920
    SCREEN_H = 1080

# ---------------- CONFIG ----------------
FRAME_W, FRAME_H = SCREEN_W, SCREEN_H
PALETTE_H = 60
DRAW_THICK = 11
ERASE_RADIUS = 30
# One Euro Filter parameters
MIN_CUTOFF = 0.5
BETA = 0.05
POINT_DIST_MIN = 3

# ---------------- COLORS ----------------
COLORS = [
    (0, 0, 255),
    (0, 165, 255),
    (0, 255, 255),
    (0, 255, 0),
    (255, 255, 0),
    (255, 0, 0),
    (255, 0, 255),
    (255, 255, 255),
    ("ERASE", (50, 50, 50))
]

draw_color = (255, 255, 255)
erase_mode = False
gold_color = (0, 215, 255)

# ---------------- MEDIAPIPE ----------------
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

# ---------------- DATA ----------------
strokes = []
current_stroke = None
# Filter instances
oef_x, oef_y = None, None
smooth_x, smooth_y = None, None
recognized_text = ""
letters = []
dragging_letter_index = None

# ---------------- ONE EURO FILTER ----------------
class OneEuroFilter:
    def __init__(self, t0, x0, min_cutoff=1.0, beta=0.0, d_cutoff=1.0):
        self.t_prev = t0
        self.x_prev = float(x0)
        self.dx_prev = 0.0
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff

    def smoothing_factor(self, t_e, cutoff):
        r = 2 * math.pi * cutoff * t_e
        return r / (r + 1)

    def exponential_smoothing(self, a, x, x_prev):
        return a * x + (1 - a) * x_prev

    def __call__(self, t, x):
        t_e = t - self.t_prev
        if t_e <= 0:
            return self.x_prev
            
        a_d = self.smoothing_factor(t_e, self.d_cutoff)
        dx = (x - self.x_prev) / t_e
        dx_hat = self.exponential_smoothing(a_d, dx, self.dx_prev)
        
        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        a = self.smoothing_factor(t_e, cutoff)
        
        x_hat = self.exponential_smoothing(a, x, self.x_prev)
        
        self.x_prev = x_hat
        self.dx_prev = dx_hat
        self.t_prev = t
        
        return x_hat

# ---------------- FUNCTIONS ----------------
def is_near_letter(x, y, letter_pos, threshold=30):
    lx, ly = letter_pos
    return math.hypot(x - lx, y - ly) < threshold

def draw_letters(img):
    for letter in letters:
        x, y = letter["pos"]
        cv2.putText(img, letter["char"], (x, y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.5, (0, 255, 255), 3, cv2.LINE_AA)

def fingers_up(hand):
    tips = [4, 8, 12, 16, 20]
    pips = [3, 6, 10, 14, 18]
    lm = hand.landmark
    fingers = [lm[tips[0]].x < lm[pips[0]].x]
    for i in range(1, 5):
        fingers.append(lm[tips[i]].y < lm[pips[i]].y)
    return fingers

def erase_at(x, y):
    global strokes
    new_strokes = []
    for s in strokes:
        pts = s["points"]
        kept = []
        segments = []
        for p in pts:
            if math.hypot(p[0]-x, p[1]-y) > ERASE_RADIUS:
                kept.append(p)
            else:
                if len(kept) > 1:
                    segments.append(kept)
                kept = []
        if len(kept) > 1:
            segments.append(kept)
        for seg in segments:
            new_strokes.append({
                "points": seg,
                "color": s["color"],
                "thick": s["thick"]
            })
    strokes = new_strokes

def draw_strokes(img):
    for s in strokes:
        pts = s["points"]
        if len(pts) < 2:
            continue
        for i in range(1, len(pts)):
            cv2.line(img, pts[i-1], pts[i],
                     s["color"], s["thick"], cv2.LINE_AA)

def recognize_canvas(canvas):
    gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
    _, th = cv2.threshold(gray, 20, 255, cv2.THRESH_BINARY)
    th = cv2.resize(th, None, fx=2, fy=2)
    img = Image.fromarray(th)
    text = pytesseract.image_to_string(
        img,
        config="--psm 6 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"
    )
    return text.strip()

def distance_pts(p1, p2):
    return math.hypot(p1[0]-p2[0], p1[1]-p2[1])

# ---------------- CAMERA ----------------
cap = cv2.VideoCapture(0)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_W)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)

# ---------------- RECORDING ----------------
recordings_folder = "recordings"
os.makedirs(recordings_folder, exist_ok=True)

existing_count = len([f for f in os.listdir(recordings_folder)
                      if f.endswith(".avi")])

video_filename = os.path.join(
    recordings_folder,
    f"live_doodle_{existing_count}.avi"
)

fourcc = cv2.VideoWriter_fourcc(*'XVID')

out = cv2.VideoWriter(
    video_filename,
    fourcc,
    20.0,
    (FRAME_W, FRAME_H)
)

# ---------------- FULLSCREEN WINDOW ----------------
cv2.namedWindow("Gesture Doodle - OCR", cv2.WINDOW_NORMAL)
cv2.setWindowProperty(
    "Gesture Doodle - OCR",
    cv2.WND_PROP_FULLSCREEN,
    cv2.WINDOW_FULLSCREEN
)

# ---------------- MAIN LOOP ----------------
with mp_hands.Hands(
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
) as hands:

    while True:

        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb)

        # Palette
        sec_w = FRAME_W // len(COLORS)

        for i, col_info in enumerate(COLORS):

            x1 = i * sec_w
            x2 = (i+1) * sec_w

            box_color = col_info[1] if isinstance(col_info[0], str) else col_info

            cv2.rectangle(frame, (x1,0), (x2,PALETTE_H),
                          box_color, -1)

            if isinstance(col_info[0], str):
                cv2.putText(frame, "DEL",
                            (x1+20, PALETTE_H-15),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.8, (255,255,255), 2)

            selected = (
                erase_mode and isinstance(col_info[0], str)
            ) or (
                not erase_mode and not isinstance(col_info[0], str)
                and draw_color == col_info
            )

            if selected:
                cv2.rectangle(frame,
                              (x1+3,3),
                              (x2-3,PALETTE_H-3),
                              gold_color, 4)

        # Hand tracking logic unchanged
        if result.multi_hand_landmarks:

            hand = result.multi_hand_landmarks[0]

            mp_draw.draw_landmarks(
                frame,
                hand,
                mp_hands.HAND_CONNECTIONS
            )

            h,w,_ = frame.shape

            fingers = fingers_up(hand)

            rx = int(hand.landmark[8].x * w)
            ry = int(hand.landmark[8].y * h)

            thumb_x = int(hand.landmark[4].x * w)
            thumb_y = int(hand.landmark[4].y * h)
            
            curr_time = time.time()
            
            # Initialize filters if needed
            if oef_x is None:
                oef_x = OneEuroFilter(curr_time, rx, min_cutoff=MIN_CUTOFF, beta=BETA)
                oef_y = OneEuroFilter(curr_time, ry, min_cutoff=MIN_CUTOFF, beta=BETA)
                smooth_x, smooth_y = rx, ry
            else:
                # Apply One Euro Filter
                smooth_x = int(oef_x(curr_time, rx))
                smooth_y = int(oef_y(curr_time, ry))

            x,y = smooth_x, smooth_y

            pinch_active = distance_pts(
                (thumb_x,thumb_y),(rx,ry)
            ) < 30

            if y < PALETTE_H:

                idx = x // sec_w

                if idx < len(COLORS):

                    if isinstance(COLORS[idx][0], str):
                        erase_mode = True
                    else:
                        draw_color = COLORS[idx]
                        erase_mode = False

                current_stroke = None

            else:

                if dragging_letter_index is None:

                    if fingers[1] and not any(fingers[2:]):

                        if erase_mode:
                            erase_at(x,y)

                        else:

                            if current_stroke is None:

                                current_stroke = {
                                    "points":[(x,y)],
                                    "color":draw_color,
                                    "thick":DRAW_THICK
                                }

                                strokes.append(current_stroke)

                            else:

                                if distance_pts(
                                    current_stroke["points"][-1],
                                    (x,y)
                                ) > POINT_DIST_MIN:

                                    current_stroke["points"].append((x,y))

                    else:
                        current_stroke = None

        canvas = np.zeros((FRAME_H,FRAME_W,3),
                          dtype=np.uint8)

        draw_letters(canvas)
        draw_strokes(canvas)

        final = cv2.addWeighted(frame,0.4,canvas,0.6,0)

        out.write(final)

        cv2.putText(final,
                    f"Recognized: {recognized_text}",
                    (50,FRAME_H-40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0,255,255),
                    3)

        cv2.imshow("Gesture Doodle - OCR", final)

        key = cv2.waitKey(1) & 0xFF

        if key == ord('r'):
            recognized_text = recognize_canvas(canvas)

        elif key == ord('c'):
            strokes.clear()

        elif key == ord('q'):
            break

out.release()
cap.release()
cv2.destroyAllWindows()
