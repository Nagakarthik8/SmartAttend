import argparse
import json
import os

import cv2
import numpy as np

DATASET_DIR = "dataset"          
MODEL_FILE = "trainer.yml"       
LABELS_FILE = "labels.json"     
FACE_SIZE = (200, 200)          
CONFIDENCE_THRESHOLD = 70        

CASCADE_NAME = "haarcascade_frontalface_default.xml"


def _find_cascade():
    candidates = [
        os.path.join(os.path.dirname(os.path.abspath(__file__)), CASCADE_NAME),  
        os.path.join(os.getcwd(), CASCADE_NAME),                                  
        os.path.join(os.path.dirname(cv2.__file__), "data", CASCADE_NAME),
        "/usr/share/opencv4/haarcascades/" + CASCADE_NAME,                        
        "/usr/share/opencv/haarcascades/" + CASCADE_NAME,
        "/usr/local/share/opencv4/haarcascades/" + CASCADE_NAME,
    ]
    if hasattr(cv2, "data"):
        candidates.insert(0, os.path.join(cv2.data.haarcascades, CASCADE_NAME))
    for path in candidates:
        if os.path.isfile(path):
            return path
    raise RuntimeError(
        f"Could not find {CASCADE_NAME}. Download it from the OpenCV GitHub repo "
        "(data/haarcascades folder) and put it in the same folder as this script."
    )


_cascade_path = _find_cascade()
face_detector = cv2.CascadeClassifier(_cascade_path)
if face_detector.empty():
    raise RuntimeError(f"Could not load Haar cascade from: {_cascade_path}")


def detect_faces(gray):
    """Return a list of (x, y, w, h) face boxes found in a grayscale image."""
    gray = cv2.equalizeHist(gray)
    return face_detector.detectMultiScale(
        gray, scaleFactor=1.2, minNeighbors=5, minSize=(80, 80)
    )


def collect(name, samples, camera_index):
    person_dir = os.path.join(DATASET_DIR, name)
    os.makedirs(person_dir, exist_ok=True)
    count = len(os.listdir(person_dir))
    target = count + samples

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError("Could not open the camera.")

    print(f"Collecting {samples} images for '{name}'. Press 'q' to stop early.")
    while count < target:
        ok, frame = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        for (x, y, w, h) in detect_faces(gray):
            face = cv2.resize(gray[y:y + h, x:x + w], FACE_SIZE)
            count += 1
            cv2.imwrite(os.path.join(person_dir, f"{count}.jpg"), face)
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(frame, f"{count}/{target}", (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            break  # one face per frame is enough

        cv2.imshow("Collecting faces", frame)
        key = cv2.waitKey(100) & 0xFF
        if key in (ord("q"), 27):  # 'q' or Esc
            break
        # Stop when the window's X button is clicked
        if cv2.getWindowProperty("Collecting faces", cv2.WND_PROP_VISIBLE) < 1:
            break

    cap.release()
    cv2.destroyAllWindows()
    print(f"Saved images to {person_dir}")


def train():
    if not os.path.isdir(DATASET_DIR):
        raise RuntimeError(f"'{DATASET_DIR}' folder not found. Run 'collect' first.")

    faces, ids, labels = [], [], {}
    for label_id, name in enumerate(sorted(os.listdir(DATASET_DIR))):
        person_dir = os.path.join(DATASET_DIR, name)
        if not os.path.isdir(person_dir):
            continue
        labels[label_id] = name
        for file in os.listdir(person_dir):
            img = cv2.imread(os.path.join(person_dir, file), cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            faces.append(cv2.resize(img, FACE_SIZE))
            ids.append(label_id)

    if not faces:
        raise RuntimeError("No training images found.")

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.train(faces, np.array(ids))
    recognizer.write(MODEL_FILE)
    with open(LABELS_FILE, "w") as f:
        json.dump(labels, f)

    print(f"Trained on {len(faces)} images of {len(labels)} people: {list(labels.values())}")


def recognize(camera_index):
    if not (os.path.exists(MODEL_FILE) and os.path.exists(LABELS_FILE)):
        raise RuntimeError("Model not found. Run 'train' first.")

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read(MODEL_FILE)
    with open(LABELS_FILE) as f:
        labels = {int(k): v for k, v in json.load(f).items()}

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError("Could not open the camera.")

    print("Running recognition. Press 'q' to quit.")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        for (x, y, w, h) in detect_faces(gray):
            face = cv2.resize(gray[y:y + h, x:x + w], FACE_SIZE)
            label_id, distance = recognizer.predict(face)

            if distance < CONFIDENCE_THRESHOLD:
                name = labels.get(label_id, "Unknown")
                color = (0, 255, 0)
            else:
                name = "Unknown"
                color = (0, 0, 255)

            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            cv2.putText(frame, f"{name} ({distance:.0f})", (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        cv2.imshow("Face Recognition", frame)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):  # 'q' or Esc
            break
        # Stop when the window's X button is clicked
        if cv2.getWindowProperty("Face Recognition", cv2.WND_PROP_VISIBLE) < 1:
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="OpenCV face recognition")
    parser.add_argument("mode", choices=["collect", "train", "recognize"])
    parser.add_argument("--name", help="Person's name (for 'collect')")
    parser.add_argument("--samples", type=int, default=50, help="Images to capture")
    parser.add_argument("--camera", type=int, default=0, help="Camera index")
    args = parser.parse_args()

    if args.mode == "collect":
        if not args.name:
            parser.error("--name is required for 'collect'")
        collect(args.name, args.samples, args.camera)
    elif args.mode == "train":
        train()
    else:
        recognize(args.camera)