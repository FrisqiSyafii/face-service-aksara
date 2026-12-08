# ==============================================
# 1. IMPORT LIBRARY
# ==============================================
import os
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from insightface.app import FaceAnalysis
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    roc_auc_score
)
# ==============================================
# 2. KONFIGURASI EVALUASI
# ==============================================
MODEL_NAME = "buffalo_l"
MODEL_VERSION = "buffalo_l"
DETECTION_SIZE = (320, 320)
MIN_FACE_SIZE = 60
# Threshold demonstrasi dari main.py
DEMO_THRESHOLD = 0.45
# Jumlah dataset yang diharapkan
EXPECTED_STUDENTS = 5
EXPECTED_PHOTOS = 50
EXPECTED_POSITIVE = 225
EXPECTED_NEGATIVE = 1000
EXPECTED_PAIRS = 1225
# Lokasi folder utama
BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)
# Lokasi file pasangan gambar
PAIRS_FILE = os.path.join(
    BASE_DIR,
    "pairs.csv"
)
# Lokasi folder hasil evaluasi
OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "evaluation_results"
)
# Membuat folder hasil evaluasi
os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)
# ==============================================
# 3. LOAD MODEL INSIGHTFACE
# ==============================================
print("\n======================================")
print("MEMUAT MODEL FACE RECOGNITION AKSARA")
print("======================================")
face_model = FaceAnalysis(
    name=MODEL_NAME,
    providers=["CPUExecutionProvider"]
)
face_model.prepare(
    ctx_id=-1,
    det_size=DETECTION_SIZE
)
print("Model InsightFace berhasil dimuat.")
# ==============================================
# 4. NORMALISASI FACE EMBEDDING
# ==============================================
def normalize_embedding(embedding):
    # Mengubah embedding menjadi array NumPy
    vector = np.asarray(
        embedding,
        dtype=np.float32
    )
    # Memeriksa validitas embedding
    if (
        vector.ndim != 1
        or vector.size == 0
        or not np.all(np.isfinite(vector))
    ):
        raise ValueError(
            "Embedding wajah tidak valid."
        )
    # Menghitung panjang vektor
    norm = float(
        np.linalg.norm(vector)
    )
    if norm < 1e-8:
        raise ValueError(
            "Embedding wajah kosong."
        )
    # Melakukan normalisasi L2
    return vector / norm
# ==============================================
# 5. EKSTRAKSI WAJAH DARI GAMBAR
# ==============================================
def extract_embedding(image_path):
    # Membaca gambar dari lokasi dataset
    frame = cv2.imread(image_path)
    if frame is None:
        raise ValueError(
            f"Gambar tidak ditemukan: {image_path}"
        )
    # Mendeteksi wajah menggunakan InsightFace
    faces = face_model.get(frame)
    # Memastikan terdapat satu wajah
    if len(faces) == 0:
        raise ValueError(
            f"Tidak ada wajah terdeteksi: {image_path}"
        )
    if len(faces) > 1:
        raise ValueError(
            f"Terdapat lebih dari satu wajah: {image_path}"
        )
    face = faces[0]
    # Memeriksa ketersediaan embedding
    if face.embedding is None:
        raise ValueError(
            f"Embedding gagal dibuat: {image_path}"
        )
    # Mengambil koordinat wajah
    x1, y1, x2, y2 = [
        int(value) for value in face.bbox
    ]
    # Menghitung ukuran wajah
    face_width = x2 - x1
    face_height = y2 - y1
    # Memastikan ukuran wajah mencukupi
    if (
        face_width < MIN_FACE_SIZE
        or face_height < MIN_FACE_SIZE
    ):
        raise ValueError(
            f"Ukuran wajah terlalu kecil: {image_path}"
        )
    # Mengambil dan menormalisasi embedding
    embedding = normalize_embedding(
        face.embedding
    )
    return embedding
# ==============================================
# 6. MENGHITUNG COSINE SIMILARITY
# ==============================================
def calculate_similarity(
    embedding_a,
    embedding_b
):
    # Karena kedua embedding sudah dinormalisasi,
    # dot product menghasilkan cosine similarity.
    similarity = float(
        np.dot(
            embedding_a,
            embedding_b
        )
    )
    return similarity
# ==============================================
# 7. MEMBACA DATA PASANGAN GAMBAR
# ==============================================
print("\nMembaca pairs.csv...")
# Memastikan file CSV tersedia
if not os.path.exists(PAIRS_FILE):
    raise FileNotFoundError(
        "File pairs.csv tidak ditemukan."
    )
# Membaca dataset pasangan gambar
df = pd.read_csv(PAIRS_FILE)
# Memastikan kolom CSV sesuai
required_columns = [
    "image1",
    "image2",
    "label"
]
for column in required_columns:
    if column not in df.columns:
        raise ValueError(
            f"Kolom {column} tidak ditemukan."
        )
# Memastikan data tidak kosong
if df.empty:
    raise ValueError(
        "pairs.csv tidak memiliki data."
    )
# Mengubah label menjadi numerik
df["label"] = pd.to_numeric(
    df["label"],
    errors="raise"
)
# Memastikan label hanya 0 dan 1
if not df["label"].isin([0, 1]).all():
    raise ValueError(
        "Label hanya boleh bernilai 0 atau 1."
    )
# Memastikan tidak ada lokasi gambar kosong
if df[["image1", "image2"]].isnull().any().any():
    raise ValueError(
        "Terdapat lokasi gambar yang kosong."
    )
# Menghitung jumlah pasangan positif dan negatif
positive_count = int(
    (df["label"] == 1).sum()
)
negative_count = int(
    (df["label"] == 0).sum()
)
# ==============================================
# 8. VALIDASI JUMLAH DATASET
# ==============================================
print("\n======================================")
print("VALIDASI DATASET PENGUJIAN")
print("======================================")
print(
    f"Jumlah seluruh pasangan : {len(df)}"
)
print(
    f"Pasangan wajah sama     : {positive_count}"
)
print(
    f"Pasangan wajah berbeda  : {negative_count}"
)
# Memastikan jumlah pasangan sesuai target
if len(df) != EXPECTED_PAIRS:
    raise ValueError(
        f"Jumlah pasangan harus {EXPECTED_PAIRS}, "
        f"tetapi ditemukan {len(df)}."
    )
if positive_count != EXPECTED_POSITIVE:
    raise ValueError(
        "Jumlah pasangan positif tidak sesuai."
    )
if negative_count != EXPECTED_NEGATIVE:
    raise ValueError(
        "Jumlah pasangan negatif tidak sesuai."
    )
if df["label"].nunique() != 2:
    raise ValueError(
        "Data harus memiliki pasangan positif "
        "dan negatif."
    )
# Memastikan setiap file gambar tersedia
for column in ["image1", "image2"]:
    for relative_path in df[column]:
        full_path = os.path.abspath(
            os.path.join(
                BASE_DIR,
                str(relative_path)
            )
        )
        # Mencegah lokasi file keluar dari folder proyek
        if os.path.commonpath(
            [BASE_DIR, full_path]
        ) != BASE_DIR:
            raise ValueError(
                f"Lokasi gambar tidak valid: {relative_path}"
            )
        if not os.path.isfile(full_path):
            raise FileNotFoundError(
                f"Gambar tidak ditemukan: {full_path}"
            )
print("\nValidasi dataset berhasil.")
print(
    f"Jumlah siswa yang ditargetkan: {EXPECTED_STUDENTS}"
)
print(
    f"Jumlah foto yang ditargetkan : {EXPECTED_PHOTOS}"
)
# ==============================================
# 9. EKSTRAKSI EMBEDDING DAN SIMILARITY
# ==============================================
print("\n======================================")
print("MEMULAI PENGUJIAN PASANGAN WAJAH")
print("======================================")
# Menyimpan embedding agar foto yang sama
# tidak perlu diproses berulang kali
embedding_cache = {}
similarity_scores = []
true_labels = []
# Memproses seluruh pasangan gambar
for index, row in df.iterrows():
    # Mengambil lokasi gambar pertama
    image1 = os.path.abspath(
        os.path.join(
            BASE_DIR,
            str(row["image1"])
        )
    )
    # Mengambil lokasi gambar kedua
    image2 = os.path.abspath(
        os.path.join(
            BASE_DIR,
            str(row["image2"])
        )
    )
    # Mengambil label sebenarnya
    label = int(row["label"])
    print(
        f"Menguji pasangan {index + 1}/{len(df)}"
    )
    # Ekstraksi embedding gambar pertama
    if image1 not in embedding_cache:
        embedding_cache[image1] = extract_embedding(
            image1
        )
    # Ekstraksi embedding gambar kedua
    if image2 not in embedding_cache:
        embedding_cache[image2] = extract_embedding(
            image2
        )
    # Menghitung cosine similarity
    similarity = calculate_similarity(
        embedding_cache[image1],
        embedding_cache[image2]
    )
    # Menyimpan skor similarity
    similarity_scores.append(similarity)
    # Menyimpan label sebenarnya
    true_labels.append(label)
# Mengubah hasil menjadi array NumPy
y_true = np.array(
    true_labels
)
y_scores = np.array(
    similarity_scores
)
print("\nEkstraksi embedding selesai.")
print(
    f"Jumlah gambar berhasil diproses: {len(embedding_cache)}"
)
# ==============================================
# 10. MENENTUKAN THRESHOLD TERBAIK
# ==============================================
print("\n======================================")
print("MENENTUKAN THRESHOLD EVALUASI")
print("======================================")
# Menghitung kurva ROC
fpr, tpr, thresholds = roc_curve(
    y_true,
    y_scores
)
# Menghitung Youden's J Statistic
youden_index = tpr - fpr
# Mengabaikan threshold tak hingga
valid_indices = np.where(
    np.isfinite(thresholds)
)[0]
if len(valid_indices) == 0:
    raise ValueError(
        "Threshold evaluasi tidak dapat ditentukan."
    )
# Memilih threshold dengan Youden's J tertinggi
best_index = valid_indices[
    np.argmax(
        youden_index[valid_indices]
    )
]
# Menyimpan threshold terbaik
BEST_THRESHOLD = float(
    thresholds[best_index]
)
print(
    f"Threshold demonstrasi : {DEMO_THRESHOLD:.4f}"
)
print(
    f"Threshold terbaik     : {BEST_THRESHOLD:.4f}"
)
# ==============================================
# 11. PREDIKSI HASIL FACE RECOGNITION
# ==============================================
# Prediksi menggunakan threshold demonstrasi
y_pred_demo = (
    y_scores >= DEMO_THRESHOLD
).astype(int)
# Prediksi menggunakan threshold terbaik
y_pred_best = (
    y_scores >= BEST_THRESHOLD
).astype(int)
# ==============================================
# 12. MENGHITUNG METRIK EVALUASI
# ==============================================
def calculate_metrics(y_true, y_pred):
    # Menghitung confusion matrix
    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    ).ravel()
    # Menghitung accuracy
    accuracy = accuracy_score(
        y_true,
        y_pred
    )
    # Menghitung precision
    precision = precision_score(
        y_true,
        y_pred,
        zero_division=0
    )
    # Menghitung recall
    recall = recall_score(
        y_true,
        y_pred,
        zero_division=0
    )
    # Menghitung F1-score
    f1 = f1_score(
        y_true,
        y_pred,
        zero_division=0
    )
    # Mengembalikan seluruh hasil evaluasi
    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp
    }
# Menghitung metrik threshold demonstrasi
demo_metrics = calculate_metrics(
    y_true,
    y_pred_demo
)
# Menghitung metrik threshold terbaik
best_metrics = calculate_metrics(
    y_true,
    y_pred_best
)
# ==============================================
# 13. MENGHITUNG ROC DAN AUC
# ==============================================
print("\nMenghitung nilai ROC dan AUC...")
# Menghitung nilai AUC
auc_score = roc_auc_score(
    y_true,
    y_scores
)
print(
    f"AUC Score berhasil dihitung: {auc_score:.4f}"
)
# ==============================================
# 14. MENAMPILKAN HASIL EVALUASI
# ==============================================
print("\n======================================")
print("HASIL EVALUASI FACE RECOGNITION AKSARA")
print("======================================")
print("\n--- THRESHOLD DEMONSTRASI ---")
print(
    f"Accuracy  : {demo_metrics['accuracy']:.4f}"
)
print(
    f"Precision : {demo_metrics['precision']:.4f}"
)
print(
    f"Recall    : {demo_metrics['recall']:.4f}"
)
print(
    f"F1-Score  : {demo_metrics['f1_score']:.4f}"
)
print("\n--- THRESHOLD TERBAIK ---")
print(
    f"Accuracy  : {best_metrics['accuracy']:.4f}"
)
print(
    f"Precision : {best_metrics['precision']:.4f}"
)
print(
    f"Recall    : {best_metrics['recall']:.4f}"
)
print(
    f"F1-Score  : {best_metrics['f1_score']:.4f}"
)
# ==============================================
# 15. MENAMPILKAN CONFUSION MATRIX
# ==============================================
print("\n======================================")
print("CONFUSION MATRIX")
print("======================================")
cm = confusion_matrix(
    y_true,
    y_pred_best,
    labels=[0, 1]
)
print(
    "\n                 PREDIKSI"
)
print(
    "              Berbeda  Sama"
)
print(
    f"Aktual Berbeda    {cm[0][0]}      {cm[0][1]}"
)
print(
    f"Aktual Sama       {cm[1][0]}      {cm[1][1]}"
)
print("\nKeterangan:")
print(
    f"True Negative  (TN): {best_metrics['tn']}"
)
print(
    f"False Positive (FP): {best_metrics['fp']}"
)
print(
    f"False Negative (FN): {best_metrics['fn']}"
)
print(
    f"True Positive  (TP): {best_metrics['tp']}"
)
# ==============================================
# 16. CLASSIFICATION REPORT
# ==============================================
print("\n======================================")
print("CLASSIFICATION REPORT")
print("======================================")
report = classification_report(
    y_true,
    y_pred_best,
    labels=[0, 1],
    target_names=[
        "Wajah Berbeda",
        "Wajah Sama"
    ],
    zero_division=0
)
print(report)
# ==============================================
# 17. MEMBUAT GRAFIK ROC CURVE
# ==============================================
print("\nMembuat grafik ROC Curve...")
plt.figure(
    figsize=(8, 6)
)
# Menggambar kurva ROC
plt.plot(
    fpr,
    tpr,
    label=f"ROC Curve (AUC = {auc_score:.4f})"
)
# Garis pembanding klasifikasi acak
plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Random Classifier"
)
# Memberikan keterangan sumbu
plt.xlabel(
    "False Positive Rate"
)
plt.ylabel(
    "True Positive Rate"
)
plt.title(
    "ROC Curve - AKSARA Face Recognition"
)
plt.legend()
plt.grid(True)
# Menyimpan grafik ROC
roc_path = os.path.join(
    OUTPUT_DIR,
    "roc_curve.png"
)
plt.savefig(
    roc_path,
    dpi=300,
    bbox_inches="tight"
)
plt.close()
print(
    f"Grafik ROC tersimpan: {roc_path}"
)
# ==============================================
# 18. MENYIMPAN HASIL PENGUJIAN CSV
# ==============================================
print("\nMenyimpan hasil pengujian CSV...")
# Membuat salinan data pasangan
results_df = df.copy()
# Menambahkan skor similarity
results_df["similarity"] = y_scores
# Menambahkan hasil prediksi threshold demonstrasi
results_df["prediction_demo"] = y_pred_demo
# Menambahkan hasil prediksi threshold terbaik
results_df["prediction_best"] = y_pred_best
# Menambahkan keterangan prediksi
results_df["result_demo"] = np.where(
    y_pred_demo == 1,
    "Wajah Sama",
    "Wajah Berbeda"
)
results_df["result_best"] = np.where(
    y_pred_best == 1,
    "Wajah Sama",
    "Wajah Berbeda"
)
# Menyimpan hasil ke CSV
results_path = os.path.join(
    OUTPUT_DIR,
    "pair_results.csv"
)
results_df.to_csv(
    results_path,
    index=False
)
print(
    f"Hasil CSV tersimpan: {results_path}"
)
# ==============================================
# 19. MENYIMPAN RINGKASAN EVALUASI
# ==============================================
print("\nMenyimpan ringkasan evaluasi...")
summary_path = os.path.join(
    OUTPUT_DIR,
    "evaluation_summary.txt"
)
with open(
    summary_path,
    "w",
    encoding="utf-8"
) as file:
    # Informasi umum pengujian
    file.write(
        "HASIL EVALUASI FACE RECOGNITION AKSARA\n"
    )
    file.write(
        "=" * 50 + "\n\n"
    )
    file.write(
        f"Model: {MODEL_NAME}\n"
    )
    file.write(
        f"Jumlah siswa: {EXPECTED_STUDENTS}\n"
    )
    file.write(
        f"Jumlah foto: {EXPECTED_PHOTOS}\n"
    )
    file.write(
        f"Jumlah pasangan: {len(df)}\n"
    )
    file.write(
        f"Pasangan positif: {positive_count}\n"
    )
    file.write(
        f"Pasangan negatif: {negative_count}\n\n"
    )
    # Informasi threshold
    file.write(
        "INFORMASI THRESHOLD\n"
    )
    file.write(
        f"Threshold demonstrasi: {DEMO_THRESHOLD:.4f}\n"
    )
    file.write(
        f"Threshold terbaik: {BEST_THRESHOLD:.4f}\n\n"
    )
    # Hasil threshold demonstrasi
    file.write(
        "HASIL THRESHOLD DEMONSTRASI\n"
    )
    file.write(
        "-" * 40 + "\n"
    )
    for key, value in demo_metrics.items():
        file.write(
            f"{key}: {value}\n"
        )
    # Hasil threshold terbaik
    file.write(
        "\nHASIL THRESHOLD TERBAIK\n"
    )
    file.write(
        "-" * 40 + "\n"
    )
    for key, value in best_metrics.items():
        file.write(
            f"{key}: {value}\n"
        )
    # Nilai AUC
    file.write(
        f"\nAUC Score: {auc_score:.4f}\n"
    )
    # Classification report
    file.write(
        "\nCLASSIFICATION REPORT\n"
    )
    file.write(
        report
    )
# ==============================================
# 20. MENAMPILKAN RINGKASAN AKHIR
# ==============================================
print("\n======================================")
print("EVALUASI FACE RECOGNITION SELESAI")
print("======================================")
print(
    f"Jumlah siswa       : {EXPECTED_STUDENTS}"
)
print(
    f"Jumlah foto        : {EXPECTED_PHOTOS}"
)
print(
    f"Jumlah pasangan    : {len(df)}"
)
print(
    f"Threshold terbaik  : {BEST_THRESHOLD:.4f}"
)
print(
    f"AUC Score          : {auc_score:.4f}"
)
print("\nFILE HASIL EVALUASI:")
print(
    f"Pair Results : {results_path}"
)
print(
    f"ROC Curve    : {roc_path}"
)
print(
    f"Summary      : {summary_path}"
)
print("\n======================================")
print("SELURUH PROSES PENGUJIAN BERHASIL")
print("======================================")
