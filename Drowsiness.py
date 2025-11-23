import cv2
import mediapipe as mp
import numpy as np
import threading
import time
import winsound
_alarm_on = False
def alarm_beep_loop():
    """Play a repeating beep while _alarm_on is True."""
    while _alarm_on:
        # frequency, duration (ms)
        winsound.Beep(1000, 400)
        time.sleep(0.2)

def start_alarm():
    global _alarm_on
    if not _alarm_on:
        _alarm_on = True
        t = threading.Thread(target=alarm_beep_loop, daemon=True)
        t.start()

def stop_alarm():
    global _alarm_on
    _alarm_on = False
LEFT_EYE = [33, 160, 158, 133, 153, 144]   # [p1, p2, p3, p4, p5, p6]
RIGHT_EYE = [263, 387, 385, 362, 380, 373] # [p1, p2, p3, p4, p5, p6]

# Mouth indices: upper lip (13), lower lip (14), left corner (61), right corner (291)
MOUTH_UP = 13
MOUTH_DOWN = 14
MOUTH_LEFT = 61
MOUTH_RIGHT = 291

def euclidean(a, b):
    return np.linalg.norm(np.array(a) - np.array(b))

def eye_aspect_ratio(landmarks, eye_indices, frame_w, frame_h):
    # Convert normalized landmarks to pixel coords
    pts = [(landmarks[i].x * frame_w, landmarks[i].y * frame_h) for i in eye_indices]
    # p1 p2 p3 p4 p5 p6 mapping as used commonly
    p1, p2, p3, p4, p5, p6 = pts
    # vertical distances
    A = euclidean(p2, p6)
    B = euclidean(p3, p5)
    # horizontal distance
    C = euclidean(p1, p4)
    if C == 0:
        return 0.0
    ear = (A + B) / (2.0 * C)
    return ear

def mouth_aspect_ratio(landmarks, frame_w, frame_h):
    up = landmarks[MOUTH_UP]
    down = landmarks[MOUTH_DOWN]
    left = landmarks[MOUTH_LEFT]
    right = landmarks[MOUTH_RIGHT]
    vert = euclidean((up.x * frame_w, up.y * frame_h), (down.x * frame_w, down.y * frame_h))
    hor = euclidean((left.x * frame_w, left.y * frame_h), (right.x * frame_w, right.y * frame_h))
    if hor == 0:
        return 0.0
    return vert / hor

# -------------------------
# Parameters (adjustable)
# -------------------------
EAR_THRESH = 0.21       # below this -> eye considered closed
EAR_CONSEC_FRAMES = 20  # number of consecutive frames for drowsiness alarm (~0.6s-1s depending on FPS)

MAR_THRESH = 0.6        # above this -> yawn
MAR_CONSEC_FRAMES = 15  # consecutive frames for yawning detection

# -------------------------
# Main loop: capture + process
# -------------------------
mp_face = mp.solutions.face_mesh
mp_drawing = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("ERROR: Could not open webcam. Exiting.")
    exit(1)

frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

ear_counter = 0
mar_counter = 0
drowsy = False
yawning = False

with mp_face.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
) as face_mesh:
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Flip for a mirror view (optional)
        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(rgb)

        if results.multi_face_landmarks:
            landmarks = results.multi_face_landmarks[0].landmark

            # EAR left + right
            left_ear = eye_aspect_ratio(landmarks, LEFT_EYE, frame_w, frame_h)
            right_ear = eye_aspect_ratio(landmarks, RIGHT_EYE, frame_w, frame_h)
            ear = (left_ear + right_ear) / 2.0

            # MAR
            mar = mouth_aspect_ratio(landmarks, frame_w, frame_h)

            # Draw some landmarks for feedback (eyes and mouth)
            for idx in LEFT_EYE + RIGHT_EYE + [MOUTH_UP, MOUTH_DOWN, MOUTH_LEFT, MOUTH_RIGHT]:
                lm = landmarks[idx]
                x, y = int(lm.x * frame_w), int(lm.y * frame_h)
                cv2.circle(frame, (x, y), 2, (0, 255, 0), -1)

            # EAR logic
            if ear < EAR_THRESH:
                ear_counter += 1
            else:
                ear_counter = 0
                if drowsy:
                    drowsy = False
                    stop_alarm()

            # MAR logic
            if mar > MAR_THRESH:
                mar_counter += 1
            else:
                mar_counter = 0
                if yawning:
                    yawning = False

            # Check conditions for alarms
            if ear_counter >= EAR_CONSEC_FRAMES:
                drowsy = True
            if mar_counter >= MAR_CONSEC_FRAMES:
                yawning = True

            # Visual and sound alert
            if drowsy:
                cv2.putText(frame, "DROWSINESS ALERT!", (30, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
                start_alarm()
            else:
                cv2.putText(frame, "Alertness: OK", (30, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)

            if yawning:
                cv2.putText(frame, "YAWN ALERT!", (30, 110),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)

            # Debug info
            cv2.putText(frame, f"EAR:{ear:.3f}", (30, frame_h - 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 0), 2)
            cv2.putText(frame, f"MAR:{mar:.3f}", (30, frame_h - 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 0), 2)

        else:
            # no face found -> reset counters
            ear_counter = 0
            mar_counter = 0
            stop_alarm()

        cv2.imshow("Driver Drowsiness Detector (MediaPipe)", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == 27:  # ESC to quit
            break

# Cleanup
stop_alarm()
cap.release()
cv2.destroyAllWindows()
