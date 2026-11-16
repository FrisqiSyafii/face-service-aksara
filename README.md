# AKSARA Face Recognition Service

**AKSARA (Aplikasi Kehadiran Siswa dan Rekapitulasi Absensi)** merupakan aplikasi pengelolaan kehadiran siswa berbasis web yang dikembangkan untuk membantu proses pencatatan dan rekapitulasi absensi di SMKS Al-Kirom Seputih Mataram.

Repository ini merupakan layanan Face Recognition yang bertugas melakukan proses deteksi dan pengenalan wajah siswa sebagai bagian dari sistem autentikasi kehadiran pada aplikasi AKSARA.

## 🚀 Teknologi yang Digunakan

- **Python** – Bahasa pemrograman utama.
- **FastAPI** – Framework untuk membangun REST API.
- **OpenCV** – Pemrosesan citra dan pengolahan wajah.
- **NumPy** – Pengolahan data numerik dan representasi fitur wajah.
- **Uvicorn** – ASGI server untuk menjalankan aplikasi FastAPI.

## ✨ Fitur Utama

- Pemrosesan gambar wajah.
- Deteksi wajah melalui kamera atau input gambar.
- Ekstraksi fitur wajah (*Face Embedding*).
- Pengenalan wajah berdasarkan data fitur yang tersimpan.
- Pencocokan wajah dengan data referensi siswa.
- Integrasi layanan pengenalan wajah dengan backend AKSARA.

## 📁 Struktur Project

```text
face-service/
├── main.py
├── requirements.txt
├── test_api.py
├── test_camera.py
├── test_model.py
├── test_recognition.py
├── .gitignore
└── README.md
```

## ⚙️ Instalasi dan Konfigurasi

### 1. Clone Repository

```bash
git clone https://github.com/FrisqiSyafii/face-service-aksara.git
```

### 2. Masuk ke Direktori Project

```bash
cd face-service-aksara
```

### 3. Buat Virtual Environment

```bash
python -m venv .venv
```

### 4. Aktifkan Virtual Environment

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### 5. Instal Dependencies

```bash
pip install -r requirements.txt
```

### 6. Jalankan Face Recognition Service

```bash
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

Service akan berjalan pada:

```text
http://localhost:8000
```

Dokumentasi API FastAPI dapat diakses melalui:

```text
http://localhost:8000/docs
```

## 🧪 Pengujian

Project menyediakan beberapa file pengujian untuk membantu proses pengembangan dan pemeriksaan layanan:

```bash
python test_api.py
python test_camera.py
python test_model.py
python test_recognition.py
```

Sesuaikan pengujian dengan kebutuhan dan konfigurasi perangkat yang digunakan.

## 🔗 Integrasi Sistem AKSARA

Face Recognition Service berkomunikasi dengan backend utama untuk mendukung proses pengenalan wajah siswa dalam pencatatan kehadiran.

Arsitektur sistem terdiri dari:

| Komponen | Teknologi |
|---|---|
| Frontend | React.js dan Vite |
| Backend | Node.js dan Express.js |
| Database | MySQL |
| Face Recognition Service | Python dan FastAPI |

## 🔐 Keamanan

- Data biometrik wajah harus dikelola secara aman.
- File embedding wajah tidak disimpan dalam repository publik.
- Konfigurasi sensitif tidak disertakan dalam source code.
- Akses layanan perlu dibatasi melalui mekanisme autentikasi dan otorisasi.
- Data wajah siswa hanya digunakan untuk kebutuhan sistem kehadiran sesuai ketentuan yang berlaku.

## 🎓 Informasi Pengembangan

**Nama Aplikasi:** AKSARA  
**Kepanjangan:** Aplikasi Kehadiran Siswa dan Rekapitulasi Absensi  
**Komponen:** Face Recognition Service  
**Platform:** REST API  
**Framework:** FastAPI  
**Bahasa Pemrograman:** Python  
**Repository:** face-service-aksara

---

© 2026 AKSARA. All Rights Reserved.
