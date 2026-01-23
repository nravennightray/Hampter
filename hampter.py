import cv2
import mediapipe as mp

# --- Load Images ---
base = cv2.imread("hampter/normal.jpeg")
good = cv2.imread("hampter/good.jpeg")
holup = cv2.imread("hampter/holup.jpeg")
peace = cv2.imread("hampter/peace.jpeg")

if base is None or good is None or holup is None or peace is None:
    print("Error: one or more images not found")
    exit()

current_img = base.copy()

#shortcut
mp_face = mp.solutions.face_mesh
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

# face detection
face_mesh = mp_face.FaceMesh(
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# hand detection
hands = mp_hands.Hands(
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# call webcam
cap = cv2.VideoCapture(0)

finger_count = 0
mouth_open = False

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    finger_count = 0
    mouth_open = False

    hand_result = hands.process(rgb)

    if hand_result.multi_hand_landmarks:
        for hand_landmarks in hand_result.multi_hand_landmarks:
            lm = hand_landmarks.landmark

            if lm[4].x < lm[3].x:
                finger_count += 1

            tips = [8, 12, 16, 20]
            pips = [6, 10, 14, 18]

            for tip, pip in zip(tips, pips):
                if lm[tip].y < lm[pip].y:
                    finger_count += 1

            mp_draw.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

    face_result = face_mesh.process(rgb)

    if face_result.multi_face_landmarks:
        for face_landmarks in face_result.multi_face_landmarks:
            lm = face_landmarks.landmark

            upper_lip = lm[13]
            lower_lip = lm[14]

            if abs(upper_lip.y - lower_lip.y) > 0.03:
                mouth_open = True

    if finger_count == 2:
        current_img = peace
    elif finger_count == 5:
        current_img = good
    elif mouth_open:
        current_img = holup
    else:
        current_img = base

    img_resized = cv2.resize(current_img, (200, 200))
    frame[10:210, 10:210] = img_resized

    cv2.putText(
        frame,
        f"Fingers: {finger_count}",
        (10, 240),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2
    )

    cv2.imshow("Gesture Control", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()


