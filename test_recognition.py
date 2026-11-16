
import os
import time
import cv2
import numpy as np

from insightface.app import FaceAnalysis

# ========================================
# KONFIGURASI AKSARA
# ========================================

NAMA_PENGUJI = "PENGUJI AKSARA"

DATA_FILE = "test_face_embedding.npy"

JUMLAH_SAMPEL = 5
INTERVAL_SAMPEL = 1.0

# Nilai awal eksperimen, bukan
# ambang akurasi yang sudah tervalidasi.
MATCH_THRESHOLD = 0.45

DETECT_EVERY = 4
FRAME_WIDTH = 640
FRAME_HEIGHT = 480

# ========================================
# INISIALISASI MODEL
# ========================================

print("Memuat Face Recognition AKSARA...")

model = FaceAnalysis(
    name="buffalo_l",
    providers=["CPUExecutionProvider"]
)

model.prepare(
    ctx_id=-1,
    det_size=(320, 320)
)

print("Model siap.")

# ========================================
# FUNGSI KAMERA
# ========================================

def open_camera():
    camera = cv2.VideoCapture(
        0,
        cv2.CAP_DSHOW
    )

    if not camera.isOpened():
        camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        raise RuntimeError(
            "Kamera tidak dapat dibuka."
        )

    camera.set(
        cv2.CAP_PROP_FRAME_WIDTH,
        FRAME_WIDTH
    )

    camera.set(
        cv2.CAP_PROP_FRAME_HEIGHT,
        FRAME_HEIGHT
    )

    return camera


# ========================================
# NORMALISASI EMBEDDING
# ========================================

def normalize_embedding(embedding):
    vector = np.asarray(
        embedding,
        dtype=np.float32
    )

    norm = np.linalg.norm(vector)

    if norm < 1e-8:
        raise ValueError(
            "Embedding wajah tidak valid."
        )

    return vector / norm


# ========================================
# DETEKSI SATU WAJAH
# ========================================

def get_single_face(frame):
    faces = model.get(frame)

    if len(faces) != 1:
        return None, len(faces)

    face = faces[0]

    if face.embedding is None:
        return None, len(faces)

    return face, 1


# ========================================
# MODE 1: PENDAFTARAN WAJAH
# ========================================

def register_face():
    print("\n=== PENDAFTARAN WAJAH ===")
    print("Hadapkan wajah ke kamera.")
    print("Gerakkan kepala sedikit antar sampel.")
    print("Tekan Q untuk membatalkan.")

    camera = open_camera()

    embeddings = []
    last_capture = 0

    try:
        while len(embeddings) < JUMLAH_SAMPEL:
            success, frame = camera.read()

            if not success:
                break

            now = time.monotonic()

            # Ambil sampel hanya jika
            # interval sudah terpenuhi.
            if (
                now - last_capture >=
                INTERVAL_SAMPEL
            ):
                face, count = get_single_face(
                    frame
                )

                if face is not None:
                    vector = normalize_embedding(
                        face.embedding
                    )

                    embeddings.append(vector)
                    last_capture = now

                    print(
                        f"Sampel "
                        f"{len(embeddings)}/"
                        f"{JUMLAH_SAMPEL}"
                    )

                    x1, y1, x2, y2 = (
                        face.bbox.astype(int)
                    )

                    cv2.rectangle(
                        frame,
                        (x1, y1),
                        (x2, y2),
                        (0, 255, 0),
                        2
                    )

            cv2.putText(
                frame,
                (
                    "Registrasi: "
                    f"{len(embeddings)}/"
                    f"{JUMLAH_SAMPEL}"
                ),
                (15, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

            cv2.imshow(
                "AKSARA - Registrasi Wajah",
                frame
            )

            if cv2.waitKey(1) & 0xFF == ord("q"):
                print("Registrasi dibatalkan.")
                return

        if len(embeddings) != JUMLAH_SAMPEL:
            print("Sampel tidak mencukupi.")
            return

        # Rata-rata embedding sampel.
        average_embedding = np.mean(
            embeddings,
            axis=0
        )

        average_embedding = normalize_embedding(
            average_embedding
        )

        # Hanya untuk pengujian lokal.
        # File ini TIDAK terenkripsi.
        np.save(
            DATA_FILE,
            average_embedding,
            allow_pickle=False
        )

        print("\nRegistrasi berhasil.")
        print(
            f"Data pengujian tersimpan: "
            f"{DATA_FILE}"
        )

    finally:
        camera.release()
        cv2.destroyAllWindows()


# ========================================
# MODE 2: PENGENALAN WAJAH
# ========================================

def recognize_face():
    if not os.path.exists(DATA_FILE):
        print(
            "Belum ada wajah yang terdaftar."
        )
        print(
            "Jalankan mode registrasi dahulu."
        )
        return

    registered = np.load(
        DATA_FILE,
        allow_pickle=False
    )

    registered = normalize_embedding(
        registered
    )

    camera = open_camera()

    print("\n=== PENGENALAN WAJAH ===")
    print("Hadapkan wajah ke kamera.")
    print("Tekan Q untuk keluar.")

    frame_count = 0
    last_boxes = []
    last_result = "MENUNGGU WAJAH"
    last_similarity = 0.0

    try:
        while True:
            success, frame = camera.read()

            if not success:
                print("Gagal membaca kamera.")
                break

            frame_count += 1

            # Proses model setiap 4 frame
            # agar lebih ringan untuk CPU.
            if frame_count % DETECT_EVERY == 0:
                faces = model.get(frame)

                last_boxes = []

                if len(faces) == 1:
                    face = faces[0]

                    if face.embedding is not None:
                        current = normalize_embedding(
                            face.embedding
                        )

                        # Cosine similarity.
                        similarity = float(
                            np.dot(
                                registered,
                                current
                            )
                        )

                        last_similarity = similarity

                        if similarity >= MATCH_THRESHOLD:
                            last_result = "WAJAH DIKENALI"
                        else:
                            last_result = "TIDAK DIKENALI"

                        box = face.bbox.astype(int)
                        last_boxes.append(
                            tuple(box)
                        )
                    else:
                        last_result = "GAGAL MEMBACA WAJAH"

                elif len(faces) > 1:
                    last_result = "TERDETEKSI LEBIH DARI 1 WAJAH"
                    last_similarity = 0.0

                else:
                    last_result = "MENUNGGU WAJAH"
                    last_similarity = 0.0

            matched = (
                last_result == "WAJAH DIKENALI"
            )

            color = (
                (0, 255, 0)
                if matched
                else (0, 0, 255)
            )

            for x1, y1, x2, y2 in last_boxes:
                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    color,
                    2
                )

            cv2.putText(
                frame,
                last_result,
                (15, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                color,
                2
            )

            cv2.putText(
                frame,
                (
                    "Similarity: "
                    f"{last_similarity:.3f}"
                ),
                (15, 65),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                color,
                2
            )

            if matched:
                cv2.putText(
                    frame,
                    NAMA_PENGUJI,
                    (15, 95),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    color,
                    2
                )

            cv2.imshow(
                "AKSARA - Face Recognition",
                frame
            )

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        camera.release()
        cv2.destroyAllWindows()

    print("Pengujian selesai.")


# ========================================
# MENU UTAMA
# ========================================

def main():
    print("\n============================")
    print(" AKSARA FACE RECOGNITION")
    print("============================")
    print("1. Daftarkan Wajah")
    print("2. Kenali Wajah")
    print("3. Hapus Data Uji")
    print("0. Keluar")

    choice = input(
        "\nPilih menu (0-3): "
    ).strip()

    if choice == "1":
        register_face()

    elif choice == "2":
        recognize_face()

    elif choice == "3":
        confirm = input(
            "Hapus embedding lokal? (y/n): "
        ).strip().lower()

        if confirm == "y":
            if os.path.exists(DATA_FILE):
                os.remove(DATA_FILE)

            print("Data pengujian dihapus.")

    elif choice == "0":
        print("Keluar.")

    else:
        print("Pilihan tidak valid.")


if __name__ == "__main__":
    main()
