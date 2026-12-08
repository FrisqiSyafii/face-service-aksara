
# ==============================================
# 1. IMPORT LIBRARY
# ==============================================

import csv
import random
from pathlib import Path
from itertools import combinations


# ==============================================
# 2. KONFIGURASI DATASET
# ==============================================

BASE_DIR = Path(__file__).resolve().parent

DATASET_DIR = BASE_DIR / "dataset_evaluasi"

OUTPUT_FILE = BASE_DIR / "pairs.csv"

# Jumlah foto yang diharapkan untuk setiap siswa
EXPECTED_PHOTOS = 10

# Mengatur random seed agar hasil pengacakan konsisten
random.seed(42)


# ==============================================
# 3. MEMBACA FOTO SETIAP SISWA
# ==============================================

print("\n======================================")
print("MEMERIKSA DATASET WAJAH AKSARA")
print("======================================")

student_images = {}

student_folders = sorted(
    folder for folder in DATASET_DIR.iterdir()
    if folder.is_dir()
)

# Memastikan folder siswa tersedia
if len(student_folders) != 5:
    raise ValueError(
        f"Dataset harus memiliki 5 folder siswa. "
        f"Ditemukan: {len(student_folders)}"
    )

# Membaca seluruh foto JPG setiap siswa
for folder in student_folders:

    images = sorted(
        list(folder.glob("*.jpg")) +
        list(folder.glob("*.jpeg"))
    )

    print(
        f"{folder.name}: {len(images)} foto"
    )

    # Memastikan setiap siswa memiliki 10 foto
    if len(images) != EXPECTED_PHOTOS:
        raise ValueError(
            f"{folder.name} harus memiliki "
            f"{EXPECTED_PHOTOS} foto JPG."
        )

    student_images[folder.name] = images


# ==============================================
# 4. MEMBUAT PASANGAN WAJAH YANG SAMA
# POSITIVE PAIRS / LABEL 1
# ==============================================

print("\nMembuat pasangan wajah yang sama...")

positive_pairs = []

for student, images in student_images.items():

    # Menggabungkan seluruh kombinasi dua foto
    for image1, image2 in combinations(images, 2):

        positive_pairs.append([
            image1.relative_to(BASE_DIR).as_posix(),
            image2.relative_to(BASE_DIR).as_posix(),
            1
        ])


# ==============================================
# 5. MEMBUAT PASANGAN WAJAH BERBEDA
# NEGATIVE PAIRS / LABEL 0
# ==============================================

print("Membuat pasangan wajah berbeda...")

negative_pairs = []

# Mengambil kombinasi dua siswa berbeda
for student_a, student_b in combinations(
    student_images.keys(), 2
):

    images_a = student_images[student_a]

    images_b = student_images[student_b]

    # Menggabungkan seluruh kombinasi foto
    for image1 in images_a:

        for image2 in images_b:

            negative_pairs.append([
                image1.relative_to(BASE_DIR).as_posix(),
                image2.relative_to(BASE_DIR).as_posix(),
                0
            ])


# ==============================================
# 6. MENGGABUNGKAN DAN MENGACAK PASANGAN
# ==============================================

all_pairs = positive_pairs + negative_pairs

random.shuffle(all_pairs)


# ==============================================
# 7. MENYIMPAN PASANGAN KE PAIRS.CSV
# ==============================================

print("\nMenyimpan pairs.csv...")

with open(
    OUTPUT_FILE,
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.writer(file)

    # Menulis nama kolom CSV
    writer.writerow([
        "image1",
        "image2",
        "label"
    ])

    # Menulis seluruh pasangan gambar
    writer.writerows(all_pairs)


# ==============================================
# 8. MENAMPILKAN RINGKASAN DATASET
# ==============================================

print("\n======================================")
print("PEMBUATAN PAIRS CSV BERHASIL")
print("======================================")

print(f"Jumlah siswa          : {len(student_images)}")

print(f"Jumlah foto           : {sum(len(v) for v in student_images.values())}")

print(f"Pasangan wajah sama   : {len(positive_pairs)}")

print(f"Pasangan wajah berbeda: {len(negative_pairs)}")

print(f"Total pasangan        : {len(all_pairs)}")

print(f"\nFile tersimpan: {OUTPUT_FILE}")

print("\nProses selesai.")
