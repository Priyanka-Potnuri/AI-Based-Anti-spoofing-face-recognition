import os, sys, time
from collections import deque
import cv2, numpy as np, joblib
from skimage.feature import local_binary_pattern

DATA, MODEL = "dataset", "texture_model.pkl"
CLASSES = ["real", "photo", "video", "mask"]
TARGET_PER_CLASS = 250
RECORD_SECONDS = 30
INSTR = {
    "real":  "Show your real face to the camera. Tilt your head a little and blink.",
    "photo": "Hold a photo of yourself (on your phone or printed) in front of the camera.",
    "video": "Play a video of yourself on your phone and show it to the camera.",
    "mask":  "Hold a printed face cut-out in front of your face like a paper mask.",
}

_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

# ---------------- common ----------------
def open_camera():
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(1, cv2.CAP_DSHOW)
    if not cap.isOpened():
        sys.exit("Could not open the camera. Close Zoom/Teams/Chrome and check that "
                 "Windows camera privacy is ON for desktop apps.")
    print("Camera opened. Click on the window and press SPACE.")
    return cap

def detect_face(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = _cascade.detectMultiScale(gray, 1.2, 5, minSize=(100, 100))
    if len(faces) == 0:
        return None
    return max(faces, key=lambda f: f[2] * f[3])

def _lbp_hist(ch):
    lbp = local_binary_pattern(ch, 8, 1, "uniform")
    hist, _ = np.histogram(lbp, bins=10, range=(0, 10), density=True)
    return hist

def texture_features(face_bgr):
    face = cv2.resize(face_bgr, (128, 128))
    feats = []
    for conv in (cv2.COLOR_BGR2YCrCb, cv2.COLOR_BGR2HSV):
        img = cv2.cvtColor(face, conv)
        for c in range(3):
            feats.extend(_lbp_hist(img[:, :, c]))
    gray = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
    feats.append(cv2.Laplacian(gray, cv2.CV_64F).var() / 1000.0)
    return np.array(feats)

def show(frame, lines, color=(255, 255, 255)):
    v = frame.copy()
    for i, t in enumerate(lines):
        cv2.putText(v, t, (10, 30 + 28 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    cv2.imshow("Anti-Spoofing", v)

# ---------------- 1) collect ----------------
def collect():
    cap = open_camera()
    for split in ("train", "val"):
        for cls in CLASSES:
            out = f"{DATA}/{split}/{cls}"
            os.makedirs(out, exist_ok=True)
            n = len(os.listdir(out))
            extra = ""
            if split == "val" and cls == CLASSES[0]:
                extra = "VAL round: CHANGE lighting / background / position!"

            # wait for SPACE
            while True:
                ok, f = cap.read()
                if not ok:
                    print("Could not read a frame from the camera.")
                    return
                show(f, [f"[{split.upper()}] {cls.upper()}", INSTR[cls], extra,
                         "SPACE = start   ESC = quit"], (0, 255, 255))
                k = cv2.waitKey(1) & 0xFF
                if k == 32:
                    break
                if k == 27:
                    print("ESC pressed, stopping.")
                    return

            # 5 sec countdown
            t0 = time.time()
            while time.time() - t0 < 5:
                ok, f = cap.read()
                if not ok:
                    print("Could not read a frame during countdown.")
                    return
                show(f, [f"Get ready... {5 - int(time.time() - t0)}", INSTR[cls]], (0, 165, 255))
                cv2.waitKey(1)

            # record
            t0, i, saved = time.time(), 0, 0
            while time.time() - t0 < RECORD_SECONDS and saved < TARGET_PER_CLASS:
                ok, f = cap.read()
                if not ok:
                    break
                box = detect_face(f)
                v = f.copy()
                if box is not None:
                    x, y, w, h = box
                    cv2.rectangle(v, (x, y), (x + w, y + h), (0, 255, 0), 2)
                    if i % 3 == 0:
                        cv2.imwrite(f"{out}/{n}.jpg", f[y:y + h, x:x + w])
                        n += 1
                        saved += 1
                i += 1
                show(v, [f"RECORDING {cls.upper()} ({split})",
                         f"saved {saved}/{TARGET_PER_CLASS}   time left {int(RECORD_SECONDS - (time.time() - t0))}s"],
                     (0, 255, 0))
                cv2.waitKey(1)
            print(f"{split}/{cls}: {saved} images saved")
    cap.release()
    cv2.destroyAllWindows()
    print("\nCollection finished. Next: python app.py train")

# ---------------- 2) train ----------------
def load(split):
    X, y, kind = [], [], []
    base = f"{DATA}/{split}"
    if not os.path.isdir(base):
        sys.exit(f"{base} not found. Run `python app.py collect` first.")
    for label in os.listdir(base):
        for f in os.listdir(f"{base}/{label}"):
            img = cv2.imread(f"{base}/{label}/{f}")
            if img is None:
                continue
            X.append(texture_features(img))
            y.append(1 if label == "real" else 0)   # real=1, spoof=0
            kind.append(label)
    return np.array(X), np.array(y), np.array(kind)

def train():
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    from sklearn.metrics import confusion_matrix

    Xtr, ytr, _ = load("train")
    Xva, yva, kva = load("val")
    print(f"Train: {len(ytr)} samples, Val: {len(yva)} samples")

    model = make_pipeline(StandardScaler(),
                          SVC(kernel="rbf", C=10, gamma="scale", probability=True))
    model.fit(Xtr, ytr)
    pred = model.predict(Xva)

    print(f"\nValidation accuracy: {(pred == yva).mean() * 100:.1f}%")
    cm = confusion_matrix(yva, pred, labels=[0, 1])
    print("Confusion matrix [rows=actual spoof,real | cols=predicted spoof,real]:\n", cm)
    far = ((pred == 1) & (yva == 0)).sum() / max((yva == 0).sum(), 1)
    frr = ((pred == 0) & (yva == 1)).sum() / max((yva == 1).sum(), 1)
    print(f"FAR (spoof accepted as real): {far*100:.1f}%   FRR (real rejected as spoof): {frr*100:.1f}%")
    print("\nPer-attack accuracy:")
    for k in np.unique(kva):
        m = kva == k
        print(f"  {k:6s}: {(pred[m] == yva[m]).mean() * 100:.1f}%  ({m.sum()} samples)")
    joblib.dump(model, MODEL)
    print(f"\nModel saved: {MODEL}. Next: python app.py live")

# ---------------- 3) live ----------------
def ear(p):
    a = np.linalg.norm(p[1] - p[5])
    b = np.linalg.norm(p[2] - p[4])
    c = np.linalg.norm(p[0] - p[3])
    return (a + b) / (2.0 * c)

def live():
    try:
        import mediapipe as mp
    except ImportError:
        sys.exit("mediapipe is not installed. It needs Python 3.10/3.11 (not 3.13).")
    if not os.path.exists(MODEL):
        sys.exit("Model not found. Run `python app.py train` first.")
    model = joblib.load(MODEL)
    mesh = mp.solutions.face_mesh.FaceMesh(max_num_faces=1, refine_landmarks=True)
    LEFT, RIGHT = [362, 385, 387, 263, 373, 380], [33, 160, 158, 133, 153, 144]
    EAR_T, BLINKS_NEEDED, WINDOW = 0.21, 1, 10
    blinks, closed, scores = [], False, deque(maxlen=10)

    cap = open_camera()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        h, w = frame.shape[:2]
        now = time.time()

        res = mesh.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if res.multi_face_landmarks:
            lm = res.multi_face_landmarks[0].landmark
            pts = lambda idx: np.array([[lm[i].x * w, lm[i].y * h] for i in idx])
            avg = (ear(pts(LEFT)) + ear(pts(RIGHT))) / 2
            if avg < EAR_T:
                closed = True
            elif closed:
                blinks.append(now)
                closed = False
        blinks = [t for t in blinks if now - t < WINDOW]
        blink_ok = len(blinks) >= BLINKS_NEEDED

        box = detect_face(frame)
        if box is not None:
            x, y, bw, bh = box
            scores.append(model.predict_proba(
                [texture_features(frame[y:y + bh, x:x + bw])])[0][1])
            texture_ok = np.mean(scores) > 0.5
            if not texture_ok:
                label, color = "FAKE (texture)", (0, 0, 255)
            elif not blink_ok:
                label, color = "Blink to verify", (0, 165, 255)
            else:
                label, color = "REAL", (0, 200, 0)
            cv2.rectangle(frame, (x, y), (x + bw, y + bh), color, 2)
            cv2.putText(frame, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
            cv2.putText(frame, f"texture:{np.mean(scores):.2f} blinks:{len(blinks)}",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.imshow("Face Anti-Spoofing", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    {"collect": collect, "train": train, "live": live}.get(
        cmd, lambda: print("Use: python app.py collect | train | live"))()