import cv2, mediapipe as mp, time
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python.vision import PoseLandmarker, PoseLandmarkerOptions, RunningMode
from pythonosc import udp_client
import numpy as np

# --- TouchDesigner OSC setup (TD default port 7000)
osc = udp_client.SimpleUDPClient("127.0.0.1", 7000)

# --- Load the Mediapipe model
MODEL = r"C:\Users\bieke\OneDrive\Documents\Touchdesigner\squidgame\mediapipe\pose_landmarker_full.task"
base = mp_python.BaseOptions(model_asset_path=MODEL)
options = PoseLandmarkerOptions(
    base_options=base,
    running_mode=RunningMode.VIDEO,
    num_poses=2,
)
landmarker = PoseLandmarker.create_from_options(options)

# --- Joints to track (name → index)
JOINTS = {
    "nose": 0,
    "left_shoulder": 11,
    "right_shoulder": 12,
    "left_elbow": 13,
    "right_elbow": 14,
    "left_wrist": 15,
    "right_wrist": 16,
    "left_hip": 23,
    "right_hip": 24,
    "left_knee": 25,
}

# --- State tracking
last_positions = {0: None, 1: None}
last_move_time = {0: time.time(), 1: time.time()}
MOVE_THRESHOLD = 0.06  # higher = less sensitive

cap = cv2.VideoCapture(0)
print("✅ Red Light / Green Light pose tracker running. Press ESC to quit.")

while True:
    ok, frame = cap.read()
    if not ok:
        break

    h, w, _ = frame.shape
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    timestamp = int(time.time() * 1000)
    result = landmarker.detect_for_video(mp_img, timestamp)

    visible_flags = [0, 0]

    if result.pose_landmarks:
        # --- Only process first person
        for pid, person in enumerate(result.pose_landmarks[:1]):
            visible_flags[pid] = 1
            coords = np.array([[p.x, p.y, p.z] for p in person])
            color = (0, 255, 0) if pid == 0 else (255, 0, 0)

            moved = False
            speed = 0.0

            # --- Compare positions
            if last_positions[pid] is not None:
                diff = np.linalg.norm(coords - last_positions[pid], axis=1)
                speed = float(np.mean(diff))
                moved = np.any(diff > MOVE_THRESHOLD)

            # --- Track time since last movement
            if moved:
                last_move_time[pid] = time.time()
            time_still = time.time() - last_move_time[pid]
            nose_y = coords[JOINTS["nose"]][1]

            # --- Send OSC for Player 1
            osc.send_message(f"/p{pid+1}/state", int(moved))
            osc.send_message(f"/p{pid+1}/speed", round(speed, 4))
            osc.send_message(f"/p{pid+1}/time_still", round(time_still, 2))
            osc.send_message(f"/p{pid+1}/nose_y", round(nose_y, 4))
            osc.send_message(f"/p{pid+1}/visible", 1)

            # --- Mirror Player 1 data to Player 2
            osc.send_message("/p2/state", int(moved))
            osc.send_message("/p2/speed", round(speed, 4))
            osc.send_message("/p2/time_still", round(time_still, 2))
            osc.send_message("/p2/nose_y", round(nose_y, 4))
            osc.send_message("/p2/visible", 1)

            # --- Draw info on frame
            state_color = (0, 255, 0) if moved else (0, 0, 255)
            cv2.putText(frame, f"Person {pid+1}: {'MOVED' if moved else 'STILL'}",
                        (10, 30 + pid * 100), cv2.FONT_HERSHEY_SIMPLEX, 0.8, state_color, 2)
            cv2.putText(frame, f"Speed: {speed:.3f} | Time still: {time_still:.1f}s",
                        (10, 60 + pid * 100), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

            # --- Draw joints
            for name, idx in JOINTS.items():
                joint = person[idx]
                x, y = int(joint.x * w), int(joint.y * h)
                cv2.circle(frame, (x, y), 5, color, -1)
                text = f"{name} ({joint.x:.2f},{joint.y:.2f})"
                cv2.putText(frame, text, (x + 10, y - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)

            last_positions[pid] = coords

    # --- Fake both players visible for TouchDesigner testing
    both_visible = 1
    osc.send_message("/game/players_detected", both_visible)

    cv2.imshow("Red Light Green Light Pose Tracker", frame)
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
