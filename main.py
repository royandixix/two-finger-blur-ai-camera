import math
import time
from pathlib import Path

import cv2
import mediapipe as mp


CAMERA_INDEX = 0
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720
WINDOW_NAME = "Two Finger Blur AI"

BLUR_KERNEL = (99, 99)
FACE_PADDING = 45
HAND_PADDING = 35
SAVE_DIR = Path("screenshots")

BALL_RADIUS = 35
BALL_FRICTION = 0.985
BALL_BOUNCE = 0.82
BALL_MAX_SPEED = 45
HIT_DISTANCE = 95
HIT_POWER = 1.35
MIN_HIT_SPEED = 8


mp_hands = mp.solutions.hands
mp_face_detection = mp.solutions.face_detection
mp_face_mesh = mp.solutions.face_mesh
mp_drawing = mp.solutions.drawing_utils
mp_styles = mp.solutions.drawing_styles


def clamp(value, minimum, maximum):
    return max(minimum, min(int(value), maximum))


def distance(a, b):
    return math.sqrt((a.x - b.x) ** 2 + (a.y - b.y) ** 2)


def distance_xy(x1, y1, x2, y2):
    return math.sqrt((x1 - x2) ** 2 + (y1 - y2) ** 2)


def blur_region(frame, x1, y1, x2, y2):
    h, w = frame.shape[:2]

    x1 = clamp(x1, 0, w - 1)
    y1 = clamp(y1, 0, h - 1)
    x2 = clamp(x2, 0, w)
    y2 = clamp(y2, 0, h)

    if x2 <= x1 or y2 <= y1:
        return frame

    roi = frame[y1:y2, x1:x2]

    if roi.size == 0:
        return frame

    frame[y1:y2, x1:x2] = cv2.GaussianBlur(roi, BLUR_KERNEL, 0)

    return frame


def get_hand_bbox(hand_landmarks, frame_shape):
    h, w = frame_shape[:2]

    xs = [lm.x * w for lm in hand_landmarks.landmark]
    ys = [lm.y * h for lm in hand_landmarks.landmark]

    x1 = min(xs) - HAND_PADDING
    y1 = min(ys) - HAND_PADDING
    x2 = max(xs) + HAND_PADDING
    y2 = max(ys) + HAND_PADDING

    return int(x1), int(y1), int(x2), int(y2)


def get_face_bbox(detection, frame_shape):
    h, w = frame_shape[:2]
    bbox = detection.location_data.relative_bounding_box

    x1 = bbox.xmin * w - FACE_PADDING
    y1 = bbox.ymin * h - FACE_PADDING
    x2 = (bbox.xmin + bbox.width) * w + FACE_PADDING
    y2 = (bbox.ymin + bbox.height) * h + FACE_PADDING

    return int(x1), int(y1), int(x2), int(y2)


def landmark_to_pixel(landmark, frame_shape):
    h, w = frame_shape[:2]

    x = clamp(landmark.x * w, 0, w - 1)
    y = clamp(landmark.y * h, 0, h - 1)

    return x, y


def finger_is_extended(lm, tip_id, pip_id, mcp_id):
    wrist = lm[0]
    tip = lm[tip_id]
    pip = lm[pip_id]
    mcp = lm[mcp_id]

    return (
        distance(wrist, tip) > distance(wrist, pip) * 1.08
        and distance(mcp, tip) > distance(mcp, pip) * 1.15
    )


def get_finger_status(hand_landmarks):
    lm = hand_landmarks.landmark

    return {
        "TELUNJUK": finger_is_extended(lm, 8, 6, 5),
        "TENGAH": finger_is_extended(lm, 12, 10, 9),
        "MANIS": finger_is_extended(lm, 16, 14, 13),
        "KELINGKING": finger_is_extended(lm, 20, 18, 17),
    }


def is_two_finger_pose(hand_landmarks):
    lm = hand_landmarks.landmark
    palm_size = distance(lm[0], lm[9])

    if palm_size < 0.045:
        return False

    finger_status = get_finger_status(hand_landmarks)

    index_up = finger_status["TELUNJUK"]
    middle_up = finger_status["TENGAH"]
    ring_up = finger_status["MANIS"]
    pinky_up = finger_status["KELINGKING"]

    finger_gap = distance(lm[8], lm[12]) > palm_size * 0.08

    return index_up and middle_up and not ring_up and not pinky_up and finger_gap


def draw_text_box(frame, text, x, y, color):
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.48
    thickness = 1

    text_size, _ = cv2.getTextSize(text, font, scale, thickness)
    text_w, text_h = text_size

    x1 = x
    y1 = y - text_h - 10
    x2 = x + text_w + 14
    y2 = y + 8

    h, w = frame.shape[:2]

    if x2 > w:
        x1 = w - text_w - 20
        x2 = w - 6

    if y1 < 0:
        y1 = y + 8
        y2 = y + text_h + 26

    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 0), -1)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 1)
    cv2.putText(frame, text, (x1 + 7, y2 - 8), font, scale, color, thickness, cv2.LINE_AA)

    return frame


def draw_finger_validation(frame, hand_landmarks):
    lm = hand_landmarks.landmark
    finger_status = get_finger_status(hand_landmarks)

    finger_points = {
        "JEMPOL": 4,
        "TELUNJUK": 8,
        "TENGAH": 12,
        "MANIS": 16,
        "KELINGKING": 20,
    }

    for name, tip_id in finger_points.items():
        x, y = landmark_to_pixel(lm[tip_id], frame.shape)

        if name == "JEMPOL":
            text = "JEMPOL"
            color = (255, 255, 255)
        else:
            is_open = finger_status[name]
            status = "TERBUKA" if is_open else "TUTUP"
            text = f"{name}: {status}"
            color = (0, 255, 0) if is_open else (0, 0, 255)

        cv2.circle(frame, (x, y), 7, color, -1)
        frame = draw_text_box(frame, text, x + 10, y - 10, color)

    return frame


def draw_face_validation(frame, face_landmarks):
    lm = face_landmarks.landmark

    face_points = {
        "WAJAH": 10,
        "MATA KIRI": 33,
        "MATA KANAN": 263,
        "HIDUNG": 1,
        "MULUT": 13,
    }

    colors = {
        "WAJAH": (255, 255, 0),
        "MATA KIRI": (0, 255, 0),
        "MATA KANAN": (0, 255, 0),
        "HIDUNG": (255, 0, 255),
        "MULUT": (0, 128, 255),
    }

    for name, landmark_id in face_points.items():
        x, y = landmark_to_pixel(lm[landmark_id], frame.shape)
        color = colors[name]

        cv2.circle(frame, (x, y), 6, color, -1)
        frame = draw_text_box(frame, name, x + 10, y - 10, color)

    return frame


def limit_speed(vx, vy, max_speed):
    speed = math.sqrt(vx * vx + vy * vy)

    if speed > max_speed:
        scale = max_speed / speed
        vx *= scale
        vy *= scale

    return vx, vy


def get_hand_hit_points(hand_results, frame_shape):
    if not hand_results.multi_hand_landmarks:
        return []

    points = []

    for hand_index, hand_landmarks in enumerate(hand_results.multi_hand_landmarks):
        lm = hand_landmarks.landmark

        hit_landmarks = {
            "TELUNJUK": 8,
            "TENGAH": 12,
            "MANIS": 16,
            "KELINGKING": 20,
            "TELAPAK": 9,
        }

        for name, landmark_id in hit_landmarks.items():
            x, y = landmark_to_pixel(lm[landmark_id], frame_shape)

            points.append({
                "id": f"{hand_index}_{name}",
                "name": name,
                "x": x,
                "y": y,
            })

    return points


def update_ball_by_hit(ball, hand_results, frame_shape, previous_points):
    h, w = frame_shape[:2]

    hit_points = get_hand_hit_points(hand_results, frame_shape)
    new_previous_points = {}

    ball["hit"] = False
    ball["hit_name"] = ""

    for point in hit_points:
        point_id = point["id"]
        x = point["x"]
        y = point["y"]

        new_previous_points[point_id] = (x, y)

        if point_id not in previous_points:
            continue

        prev_x, prev_y = previous_points[point_id]

        move_x = x - prev_x
        move_y = y - prev_y
        move_speed = math.sqrt(move_x * move_x + move_y * move_y)

        distance_to_ball = distance_xy(ball["x"], ball["y"], x, y)

        if distance_to_ball <= BALL_RADIUS + HIT_DISTANCE and move_speed >= MIN_HIT_SPEED:
            ball["vx"] += move_x * HIT_POWER
            ball["vy"] += move_y * HIT_POWER
            ball["hit"] = True
            ball["hit_name"] = point["name"]

    ball["vx"], ball["vy"] = limit_speed(ball["vx"], ball["vy"], BALL_MAX_SPEED)

    ball["x"] += ball["vx"]
    ball["y"] += ball["vy"]

    ball["vx"] *= BALL_FRICTION
    ball["vy"] *= BALL_FRICTION

    if ball["x"] - BALL_RADIUS < 0:
        ball["x"] = BALL_RADIUS
        ball["vx"] *= -BALL_BOUNCE

    if ball["x"] + BALL_RADIUS > w:
        ball["x"] = w - BALL_RADIUS
        ball["vx"] *= -BALL_BOUNCE

    if ball["y"] - BALL_RADIUS < 0:
        ball["y"] = BALL_RADIUS
        ball["vy"] *= -BALL_BOUNCE

    if ball["y"] + BALL_RADIUS > h:
        ball["y"] = h - BALL_RADIUS
        ball["vy"] *= -BALL_BOUNCE

    return ball, new_previous_points


def draw_hit_area(frame, hand_results):
    hit_points = get_hand_hit_points(hand_results, frame.shape)

    for point in hit_points:
        x = point["x"]
        y = point["y"]

        cv2.circle(frame, (x, y), 8, (0, 255, 255), -1)
        cv2.circle(frame, (x, y), HIT_DISTANCE, (0, 255, 255), 1)

    return frame


def draw_ball(frame, ball):
    x = int(ball["x"])
    y = int(ball["y"])

    if ball["hit"]:
        color = (0, 0, 255)
        text = f"BOLA DIPUKUL: {ball['hit_name']}"
    else:
        color = (0, 165, 255)
        text = "PUKUL BOLA PAKAI JARI / TELAPAK"

    cv2.circle(frame, (x, y), BALL_RADIUS + 8, (255, 255, 255), 2)
    cv2.circle(frame, (x, y), BALL_RADIUS, color, -1)
    cv2.circle(frame, (x - 10, y - 10), 8, (255, 255, 255), -1)
    cv2.circle(frame, (x, y), BALL_RADIUS, (0, 0, 0), 2)

    frame = draw_text_box(frame, text, x + BALL_RADIUS + 12, y, color)

    return frame


def draw_status(frame, two_finger_detected, fps, total_hands, total_faces):
    h, w = frame.shape[:2]

    text = "DUA JARI TERDETEKSI - BLUR AKTIF" if two_finger_detected else "TUNJUKKAN POSE DUA JARI"
    color = (0, 0, 255) if two_finger_detected else (0, 255, 255)

    overlay = frame.copy()

    cv2.rectangle(overlay, (20, 20), (min(w - 20, 900), 120), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)

    cv2.putText(frame, text, (35, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2, cv2.LINE_AA)

    info = f"FPS: {fps:.1f} | Tangan: {total_hands} | Wajah: {total_faces} | Q/ESC: keluar | S: screenshot"
    cv2.putText(frame, info, (35, 98), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)

    return frame


def open_camera():
    cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_AVFOUNDATION)

    if not cap.isOpened():
        cap = cv2.VideoCapture(CAMERA_INDEX)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    return cap


def main():
    cap = open_camera()

    if not cap.isOpened():
        print("Kamera tidak bisa dibuka.")
        return

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)

    prev_time = time.time()
    fps = 0.0

    ball = {
        "x": FRAME_WIDTH / 2,
        "y": FRAME_HEIGHT / 2,
        "vx": 0.0,
        "vy": 0.0,
        "hit": False,
        "hit_name": "",
    }

    previous_points = {}

    with mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=4,
        model_complexity=1,
        min_detection_confidence=0.65,
        min_tracking_confidence=0.60,
    ) as hands, mp_face_detection.FaceDetection(
        model_selection=0,
        min_detection_confidence=0.55,
    ) as face_detector, mp_face_mesh.FaceMesh(
        static_image_mode=False,
        max_num_faces=2,
        refine_landmarks=True,
        min_detection_confidence=0.55,
        min_tracking_confidence=0.55,
    ) as face_mesh:

        while True:
            success, frame = cap.read()

            if not success:
                break

            frame = cv2.flip(frame, 1)

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False

            hand_results = hands.process(rgb)
            face_results = face_detector.process(rgb)
            face_mesh_results = face_mesh.process(rgb)

            two_finger_detected = False
            hand_boxes = []
            total_hands = 0
            total_faces = 0

            if hand_results.multi_hand_landmarks:
                total_hands = len(hand_results.multi_hand_landmarks)

                for hand_landmarks in hand_results.multi_hand_landmarks:
                    hand_boxes.append(get_hand_bbox(hand_landmarks, frame.shape))

                    if is_two_finger_pose(hand_landmarks):
                        two_finger_detected = True

            if face_mesh_results.multi_face_landmarks:
                total_faces = len(face_mesh_results.multi_face_landmarks)

            if two_finger_detected:
                if face_results.detections:
                    for detection in face_results.detections:
                        x1, y1, x2, y2 = get_face_bbox(detection, frame.shape)
                        frame = blur_region(frame, x1, y1, x2, y2)

                for x1, y1, x2, y2 in hand_boxes:
                    frame = blur_region(frame, x1, y1, x2, y2)

            ball, previous_points = update_ball_by_hit(ball, hand_results, frame.shape, previous_points)
            frame = draw_hit_area(frame, hand_results)
            frame = draw_ball(frame, ball)

            if face_mesh_results.multi_face_landmarks:
                for face_landmarks in face_mesh_results.multi_face_landmarks:
                    mp_drawing.draw_landmarks(
                        frame,
                        face_landmarks,
                        mp_face_mesh.FACEMESH_CONTOURS,
                        None,
                        mp_styles.get_default_face_mesh_contours_style(),
                    )

                    frame = draw_face_validation(frame, face_landmarks)

            if hand_results.multi_hand_landmarks:
                for hand_landmarks in hand_results.multi_hand_landmarks:
                    mp_drawing.draw_landmarks(
                        frame,
                        hand_landmarks,
                        mp_hands.HAND_CONNECTIONS,
                        mp_styles.get_default_hand_landmarks_style(),
                        mp_styles.get_default_hand_connections_style(),
                    )

                    frame = draw_finger_validation(frame, hand_landmarks)

            now = time.time()
            delta_time = now - prev_time
            prev_time = now

            if delta_time > 0:
                current_fps = 1.0 / delta_time
                fps = current_fps if fps == 0 else fps * 0.9 + current_fps * 0.1

            frame = draw_status(frame, two_finger_detected, fps, total_hands, total_faces)

            cv2.imshow(WINDOW_NAME, frame)

            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), ord("Q"), 27):
                break

            if key in (ord("s"), ord("S")):
                SAVE_DIR.mkdir(exist_ok=True)
                filename = SAVE_DIR / f"screenshot_{int(time.time())}.jpg"
                cv2.imwrite(str(filename), frame)
                print(f"Screenshot disimpan: {filename}")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()