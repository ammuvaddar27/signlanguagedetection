import pickle
import time
import json
import os
import random
import threading

import cv2
import mediapipe as mp
import numpy as np
import pyttsx3

# ── 1. Progress Tracker Functions ─────────────────────────────────────────────

PROGRESS_FILE = "progress.json"

def load_progress(labels: list) -> dict:
    progress = {}
    if os.path.exists(PROGRESS_FILE):
        try:
            with open(PROGRESS_FILE, "r") as f:
                progress = json.load(f)
        except json.JSONDecodeError:
            pass
    # Initialize missing labels
    for label in labels:
        if label not in progress:
            progress[label] = {"attempts": 0, "correct": 0}
    return progress

def save_progress(progress: dict):
    with open(PROGRESS_FILE, "w") as f:
        json.dump(progress, f, indent=4)

def update_progress(progress: dict, letter: str, correct: bool):
    progress[letter]["attempts"] += 1
    if correct:
        progress[letter]["correct"] += 1
    save_progress(progress)

def get_weak_letters(progress: dict, pool: list, threshold=0.7) -> list:
    weak = []
    for letter in pool:
        stats = progress.get(letter, {"attempts": 0, "correct": 0})
        if stats["attempts"] > 0:
            acc = stats["correct"] / stats["attempts"]
            if acc < threshold:
                weak.append(letter)
    return weak

def print_progress(progress: dict, pool: list):
    print("\n" + "=" * 48)
    print("  📊 YOUR PROGRESS")
    print("=" * 48)
    for letter in sorted(pool):
        stats = progress.get(letter, {"attempts": 0, "correct": 0})
        acc = stats["correct"] / stats["attempts"] if stats["attempts"] > 0 else 0
        filled = int(acc * 10)
        bar = "█" * filled + "░" * (10 - filled)
        print(f"  {letter:<5} [{bar}] {acc*100:3.0f}%  ({stats['correct']}/{stats['attempts']})")
    print("=" * 48 + "\n")

# ── 2. Text-to-Speech Helper ──────────────────────────────────────────────────

def speak(text: str):
    def _run():
        try:
            tts = pyttsx3.init()
            tts.setProperty("rate", 150)
            tts.setProperty("volume", 1.0)
            tts.say(text)
            tts.runAndWait()
            tts.stop()
        except Exception as e:
            print(f"  ⚠ TTS error: {e}")
    threading.Thread(target=_run, daemon=True).start()

# ── 3. Main Quiz Mode Loop ────────────────────────────────────────────────────

def main():
    # Load trained model
    print("Loading model.p...")
    try:
        model_dict = pickle.load(open('./model.p', 'rb'))
        model = model_dict['model']
    except FileNotFoundError:
        print("❌ Error: model.p not found. Train the model first.")
        return

    # In main branch, the labels are known
    labels_dict = {0: 'A', 1: 'B', 2: 'C', 3: 'D', 4: 'E', 5: 'F', 6: 'G', 7: 'H', 8: 'I', 9: 'J', 10: 'K', 11: 'L' , 12: 'M', 13: 'N', 14: 'O', 15: 'P', 16: 'Q', 17: 'R', 18: 'S', 19: 'T', 20: 'U', 21: 'V', 22:'W', 23: 'X', 24: 'Y', 25: 'Z'}
    available_letters = list(labels_dict.values())
    
    progress = load_progress(available_letters)
    print_progress(progress, available_letters)

    # Initialize Camera
    cap = cv2.VideoCapture(0)
    import time as _time
    _max_retries = 5
    for _attempt in range(_max_retries):
        if cap.isOpened():
            break
        print(f"  ⏳ Waiting for camera... (attempt {_attempt + 1}/{_max_retries})")
        _time.sleep(1)
        cap.release()
        cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("❌ ERROR: Could not open camera.")
        return

    mp_hands = mp.solutions.hands
    mp_drawing = mp.solutions.drawing_utils
    mp_drawing_styles = mp.solutions.drawing_styles
    hands = mp_hands.Hands(static_image_mode=False, min_detection_confidence=0.3)

    print("\n🎓 QUIZ MODE STARTED!")
    print("  Press 'P' in OpenCV window to print progress.")
    print("  Press 'Q' to quit.")
    
    # Quiz State
    def pick_next_target():
        # 30% chance to pick a weak letter (if any)
        weak = get_weak_letters(progress, available_letters)
        if weak and random.random() < 0.3:
            return random.choice(weak)
        return random.choice(available_letters)

    target_letter = pick_next_target()
    speak(f"Sign {target_letter}")
    
    stable_count = 0
    last_char = None
    flash_frames = 0
    flash_color = (0, 0, 0)
    score = 0
    total = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        frame = cv2.flip(frame, 1)  # Mirror frame
        H, W, _ = frame.shape
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(frame_rgb)
        
        predicted_character = None

        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                mp_drawing.draw_landmarks(
                    frame,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS,
                    mp_drawing_styles.get_default_hand_landmarks_style(),
                    mp_drawing_styles.get_default_hand_connections_style())

                data_aux = []
                x_ = []
                y_ = []
                
                for i in range(len(hand_landmarks.landmark)):
                    x = hand_landmarks.landmark[i].x
                    y = hand_landmarks.landmark[i].y
                    x_.append(x)
                    y_.append(y)

                for i in range(len(hand_landmarks.landmark)):
                    x = hand_landmarks.landmark[i].x
                    y = hand_landmarks.landmark[i].y
                    data_aux.append(x - min(x_))
                    data_aux.append(y - min(y_))

                prediction = model.predict([np.asarray(data_aux)])
                predicted_character = labels_dict[int(prediction[0])]
                
                # Draw bounding box
                x1 = int(min(x_) * W) - 10
                y1 = int(min(y_) * H) - 10
                x2 = int(max(x_) * W) + 10
                y2 = int(max(y_) * H) + 10
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 0), 4)
                cv2.putText(frame, predicted_character, (x1, y1 - 10), 
                            cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 0, 0), 3, cv2.LINE_AA)

        # Logic: stability check
        if predicted_character is not None:
            if predicted_character == last_char:
                stable_count += 1
            else:
                stable_count = 1
            last_char = predicted_character
        else:
            stable_count = 0
            last_char = None

        # Render Flash
        if flash_frames > 0:
            overlay = frame.copy()
            cv2.rectangle(overlay, (0, 0), (W, H), flash_color, -1)
            cv2.addWeighted(overlay, 0.3, frame, 0.7, 0, frame)
            flash_frames -= 1

        # Check Win Condition
        if stable_count > 15:
            if last_char == target_letter:
                print(f"✅ Correct! You signed {target_letter}.")
                speak("Correct")
                update_progress(progress, target_letter, True)
                score += 1
                total += 1
                flash_color = (0, 255, 0)
                flash_frames = 15
                target_letter = pick_next_target()
                stable_count = 0
                last_char = None
                speak(f"Sign {target_letter}")
            else:
                # If they hold the WRONG sign stably for 25 frames
                if stable_count > 25:
                    print(f"❌ Oops, you signed {last_char} instead of {target_letter}.")
                    update_progress(progress, target_letter, False)
                    total += 1
                    flash_color = (0, 0, 255)
                    flash_frames = 15
                    target_letter = pick_next_target()
                    stable_count = 0
                    last_char = None
                    speak(f"Sign {target_letter}")

        # Render UI
        cv2.putText(frame, f"Target: {target_letter}", (20, 50), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 0, 0), 4, cv2.LINE_AA)
        
        acc_str = f"Score: {score}/{total}"
        cv2.putText(frame, acc_str, (W - 250, 50), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2, cv2.LINE_AA)
        
        # Stability Bar
        bar_len = min(int((stable_count / 15) * 200), 200)
        cv2.rectangle(frame, (20, 80), (20 + 200, 100), (50, 50, 50), -1)
        if bar_len > 0:
            c = (0, 255, 0) if last_char == target_letter else (0, 165, 255)
            cv2.rectangle(frame, (20, 80), (20 + bar_len, 100), c, -1)

        cv2.imshow('SignSpeak Quiz Mode', frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('p'):
            print_progress(progress, available_letters)

    cap.release()
    cv2.destroyAllWindows()
    print("\nFinal Progress:")
    print_progress(progress, available_letters)

if __name__ == "__main__":
    main()
