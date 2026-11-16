
from insightface.app import FaceAnalysis

print("Memuat model Face Recognition AKSARA...")

model = FaceAnalysis(
    name="buffalo_l",
    providers=["CPUExecutionProvider"]
)

model.prepare(
    ctx_id=-1,
    det_size=(640, 640)
)

print("Model Face Recognition berhasil dimuat!")
print("AKSARA siap untuk pengujian deteksi wajah.")
