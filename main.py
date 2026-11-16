
import base64
import binascii
import os
from contextlib import asynccontextmanager
from typing import Optional

import cv2
import numpy as np

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from insightface.app import FaceAnalysis


# ========================================
# KONFIGURASI
# ========================================

MODEL_NAME = "buffalo_l"
MODEL_VERSION = "buffalo_l"

DETECTION_SIZE = (320, 320)

MAX_IMAGE_BYTES = 5 * 1024 * 1024
MAX_IMAGE_DIMENSION = 1920
MIN_FACE_SIZE = 60

# Ambang untuk eksperimen,
# bukan nilai produksi tervalidasi.
DEMO_THRESHOLD = 0.45

face_model = None


# ========================================
# MODEL REQUEST
# ========================================

class ImageRequest(BaseModel):
    image: str = Field(min_length=20)


class CompareRequest(BaseModel):
    image_a: str = Field(min_length=20)
    image_b: str = Field(min_length=20)


# ========================================
# LOAD MODEL SEKALI SAAT START
# ========================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    global face_model

    print("Memuat InsightFace AKSARA...")

    face_model = FaceAnalysis(
        name=MODEL_NAME,
        providers=["CPUExecutionProvider"]
    )

    face_model.prepare(
        ctx_id=-1,
        det_size=DETECTION_SIZE
    )

    print("InsightFace siap.")

    yield

    face_model = None


app = FastAPI(
    title="AKSARA Face Recognition Service",
    version="0.2.0",
    lifespan=lifespan
)


# ========================================
# DECODE GAMBAR
# ========================================

def decode_image(image_string: str):
    if not isinstance(image_string, str):
        raise HTTPException(
            status_code=400,
            detail="Format gambar tidak valid."
        )

    # Dukungan format React canvas:
    # data:image/jpeg;base64,...
    if image_string.startswith("data:"):
        try:
            header, encoded = image_string.split(",", 1)
        except ValueError:
            raise HTTPException(
                status_code=400,
                detail="Data gambar tidak valid."
            )

        if header not in (
            "data:image/jpeg;base64",
            "data:image/png;base64"
        ):
            raise HTTPException(
                status_code=400,
                detail="Hanya JPEG dan PNG yang didukung."
            )
    else:
        encoded = image_string

    if len(encoded) > (MAX_IMAGE_BYTES * 4 // 3 + 16):
        raise HTTPException(
            status_code=413,
            detail="Ukuran gambar terlalu besar."
        )

    try:
        image_bytes = base64.b64decode(
            encoded,
            validate=True
        )
    except (ValueError, binascii.Error):
        raise HTTPException(
            status_code=400,
            detail="Base64 gambar tidak valid."
        )

    if len(image_bytes) > MAX_IMAGE_BYTES:
        raise HTTPException(
            status_code=413,
            detail="Gambar melebihi 5 MB."
        )

    buffer = np.frombuffer(
        image_bytes,
        dtype=np.uint8
    )

    frame = cv2.imdecode(
        buffer,
        cv2.IMREAD_COLOR
    )

    if frame is None:
        raise HTTPException(
            status_code=400,
            detail="Gambar tidak dapat dibaca."
        )

    height, width = frame.shape[:2]

    if (
        width > MAX_IMAGE_DIMENSION
        or height > MAX_IMAGE_DIMENSION
    ):
        raise HTTPException(
            status_code=400,
            detail="Resolusi gambar terlalu besar."
        )

    return frame


# ========================================
# NORMALISASI EMBEDDING
# ========================================

def normalize_embedding(embedding):
    vector = np.asarray(
        embedding,
        dtype=np.float32
    )

    if (
        vector.ndim != 1
        or vector.size == 0
        or not np.all(np.isfinite(vector))
    ):
        raise HTTPException(
            status_code=422,
            detail="Embedding wajah tidak valid."
        )

    norm = float(np.linalg.norm(vector))

    if norm < 1e-8:
        raise HTTPException(
            status_code=422,
            detail="Embedding wajah kosong."
        )

    return vector / norm


# ========================================
# EKSTRAK SATU WAJAH
# ========================================

def extract_face(image_string: str):
    if face_model is None:
        raise HTTPException(
            status_code=503,
            detail="Model belum siap."
        )

    frame = decode_image(image_string)

    faces = face_model.get(frame)

    if len(faces) == 0:
        raise HTTPException(
            status_code=422,
            detail="Tidak ada wajah terdeteksi."
        )

    if len(faces) > 1:
        raise HTTPException(
            status_code=422,
            detail=(
                "Terdeteksi lebih dari satu wajah. "
                "Pastikan hanya satu orang di kamera."
            )
        )

    face = faces[0]

    if face.embedding is None:
        raise HTTPException(
            status_code=422,
            detail="Model gagal menghasilkan embedding."
        )

    x1, y1, x2, y2 = [
        int(value)
        for value in face.bbox
    ]

    face_width = x2 - x1
    face_height = y2 - y1

    if (
        face_width < MIN_FACE_SIZE
        or face_height < MIN_FACE_SIZE
    ):
        raise HTTPException(
            status_code=422,
            detail=(
                "Wajah terlalu kecil. "
                "Dekatkan wajah ke kamera."
            )
        )

    embedding = normalize_embedding(
        face.embedding
    )

    confidence = float(
        face.det_score
    )

    return {
        "embedding": embedding,
        "bbox": [x1, y1, x2, y2],
        "detection_confidence": confidence
    }


# ========================================
# HEALTH CHECK
# ========================================

@app.get("/health")
def health():
    return {
        "success": True,
        "service": "AKSARA Face Service",
        "status": "running",
        "model": MODEL_NAME,
        "face_recognition_ready": (
            face_model is not None
        ),
        "liveness_ready": False,
        "attendance_ready": False
    }


# ========================================
# ANALISIS SATU WAJAH
# ========================================

@app.post("/analyze")
def analyze(payload: ImageRequest):
    result = extract_face(payload.image)

    return {
        "success": True,
        "message": "Satu wajah berhasil dianalisis.",
        "data": {
            "model_version": MODEL_VERSION,
            "bbox": result["bbox"],
            "detection_confidence":
                result["detection_confidence"],
            "embedding": (
                result["embedding"].tolist()
            )
        }
    }


# ========================================
# PERBANDINGAN DUA GAMBAR
# DEMONSTRASI SAJA
# ========================================

@app.post("/compare")
def compare(payload: CompareRequest):
    face_a = extract_face(payload.image_a)
    face_b = extract_face(payload.image_b)

    similarity = float(
        np.dot(
            face_a["embedding"],
            face_b["embedding"]
        )
    )

    demo_match = (
        similarity >= DEMO_THRESHOLD
    )

    return {
        "success": True,
        "message": "Perbandingan selesai.",
        "data": {
            "similarity": round(similarity, 4),
            "threshold_demo": DEMO_THRESHOLD,
            "demo_match": bool(demo_match),
            "note": (
                "Hasil hanya untuk pengujian. "
                "Belum terdapat anti-spoofing "
                "dan ambang belum dikalibrasi."
            )
        }
    }
