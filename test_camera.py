
import cv2
import time
from insightface.app import FaceAnalysis

# ========================================
# KONFIGURASI
# ========================================

CAMERA_INDEX = 0
FRAME_WIDTH = 640
FRAME_HEIGHT = 480

DETECTION_WIDTH = 320
DETECT_EVERY = 4

# ========================================
# LOAD MODEL DETEKSI
# ========================================

print("Memuat model AKSARA...")

model = FaceAnalysis(
    name="buffalo_l",
    providers=["CPUExecutionProvider"],
    allowed_modules=["detection"]
)

model.prepare(
    ctx_id=-1,
    det_size=(320, 320)
)

print("Model berhasil dimuat.")

# ========================================
# BUKA KAMERA
# ========================================

camera = cv2.VideoCapture(
    CAMERA_INDEX,
    cv2.CAP_DSHOW
)

if not camera.isOpened():
    camera = cv2.VideoCapture(CAMERA_INDEX)

if not camera.isOpened():
    raise RuntimeError(
        "Kamera tidak dapat dibuka."
    )

camera.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

# Kurangi buffering jika didukung driver.
camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)

# ========================================
# VARIABEL
# ========================================

frame_count = 0
last_boxes = []

previous_time = time.perf_counter()
fps = 0

print("Kamera aktif.")
print("Tekan Q untuk keluar.")

# ========================================
# LOOP KAMERA
# ========================================

try:
    while True:
        success, frame = camera.read()

        if not success:
            print("Gagal membaca frame.")
            break

        frame_count += 1

        height, width = frame.shape[:2]

        # ------------------------------------
        # DETEKSI SETIAP 4 FRAME
        # ------------------------------------

        if frame_count % DETECT_EVERY == 0:

            scale = DETECTION_WIDTH / width

            small = cv2.resize(
                frame,
                (
                    DETECTION_WIDTH,
                    int(height * scale)
                )
            )

            faces = model.get(small)

            new_boxes = []

            for face in faces:
                x1, y1, x2, y2 = face.bbox

                # Ubah koordinat ke
                # ukuran frame asli.
                box = (
                    int(x1 / scale),
                    int(y1 / scale),
                    int(x2 / scale),
                    int(y2 / scale)
                )

                new_boxes.append(box)

            last_boxes = new_boxes

        # ------------------------------------
        # GAMBAR KOTAK TERAKHIR
        # ------------------------------------

        for x1, y1, x2, y2 in last_boxes:
            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

        # ------------------------------------
        # HITUNG FPS
        # ------------------------------------

        current_time = time.perf_counter()

        elapsed = current_time - previous_time

        if elapsed > 0:
            instant_fps = 1 / elapsed

            fps = (
                0.85 * fps +
                0.15 * instant_fps
            ) if fps else instant_fps

        previous_time = current_time

        # ------------------------------------
        # INFORMASI LAYAR
        # ------------------------------------

        cv2.putText(
            frame,
            f"Wajah: {len(last_boxes)}",
            (15, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            f"FPS: {fps:.1f}",
            (15, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

        cv2.imshow(
            "AKSARA - Face Detection Optimized",
            frame
        )

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    camera.release()
    cv2.destroyAllWindows()

print("Kamera ditutup.")
