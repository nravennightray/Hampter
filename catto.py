import cv2
import mediapipe as mp

# --- Load Images ---
normal = cv2.imread("catto/normal.jpeg")
smile = cv2.imread("catto/smile.jpeg")
bleh = cv2.imread("catto/bleh.jpeg")
eugh = cv2.imread("catto/eugh.jpeg")
fakyu = cv2.imread("catto/fakyu.jpeg")

if normal is None or smile is None or bleh is None or eugh is None or fakyu is None:
    print("Error: one or more images not found")
    exit()

current_img = normal.copy()

#shortcut
mp_face = mp.solutions.face_mesh
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

# face detection
face_mesh = mp_face.FaceMesh(
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# call webcam
cap = cv2.VideoCapture(0)

finger_count = 0

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
    
    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    finger_count = 0
    
    face_result = face_mesh.process(rgb)
    
    if face_result.multi_face_landmarks:
        for face_landmarks in face_result.multi_face_landmarks:
            mouth_open = False
            mouth_smile = False
            mouth_bleh = False
            
            lm = face_landmarks.landmark
            
            upper_lip = lm[13]
            lower_lip = lm[14]
            left_lip_coner = lm[61]
            right_lip_corner = lm[291]
            
            lip_distance = abs(upper_lip.y - lower_lip.y)
            mouth_width = abs(left_lip_coner.x - right_lip_corner.x)
            
            # print("open: ", lip_distance, "width: ", mouth_width)
            
            if lip_distance > 0.06:
                mouth_open = True
            
            if mouth_open == False and mouth_width > 0.08:
                mouth_smile = True
                
            if mouth_smile:
                current_img = smile
            else:
                current_img = normal
            
            # if mouth_open == True:
            
    # hand_result = hand_result.process(rgb)
    
    # if hand_result.multi_hand_landmarks:
    #     for hand_landmarks in hand_result.multi_hand_landmarks:
    #         lm = hand_landmarks.landmark
            
    #         if lm[4].x < lm[3].x:
    #             finger_count += 1
            
    #         tips = [8, 12, 16, 20]
    #         pips = [6, 10, 14, 18]
            
    #         for tip, pip in zip(tips, pips):
    #             if lm[tip].y < lm[tip].y:
    #                 finger_count += 1
                    
    #         mp_draw.draw_landmarks(
    #             frame,
    #             hand_landmarks,
    #             mp_hands.HAND_CONNECTION
    #         )
    
    img_resized = cv2.resize(current_img, (500, 500))
    frame[10:510, 10:510] = img_resized
    cv2.imshow("window name", frame)
    
    if cv2.waitKey(1) & 0xFF == 27:
        break

                