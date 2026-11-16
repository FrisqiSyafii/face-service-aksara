import base64
import json
import urllib.request
import urllib.error
import cv2


API_URL = "http://127.0.0.1:8001/analyze"


def capture_image(camera, label):
    input(
        f"\n{label}: hadapkan wajah ke kamera, "
        "lalu tekan ENTER..."
    )

    # Buang frame lama dari buffer kamera
    for _ in range(5):
        camera.read()

    success, frame = camera.read()

    if not success:
        raise RuntimeError(
            "Gagal mengambil gambar kamera."
        )

    # Kompres gambar menjadi JPG
    success, encoded = cv2.imencode(
        ".jpg",
        frame,
        [
            cv2.IMWRITE_JPEG_QUALITY,
            85
        ]
    )

    if not success:
        raise RuntimeError(
            "Gagal mengubah gambar menjadi JPG."
        )

    # Encode menjadi base64
    image_base64 = base64.b64encode(
        encoded.tobytes()
    ).decode("utf-8")


    # Format sesuai FastAPI
    return (
        "data:image/jpeg;base64,"
        + image_base64
    )



def main():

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
        640
    )

    camera.set(
        cv2.CAP_PROP_FRAME_HEIGHT,
        480
    )


    try:

        print("============================")
        print(" TEST ANALYZE AKSARA FACE ")
        print("============================")

        image = capture_image(
            camera,
            "Ambil gambar wajah"
        )


    finally:

        camera.release()



    payload = json.dumps(
        {
            "image": image
        }
    ).encode("utf-8")



    request = urllib.request.Request(
        API_URL,
        data=payload,
        headers={
            "Content-Type": "application/json"
        },
        method="POST"
    )



    print("\nMengirim gambar ke FastAPI...")



    try:

        with urllib.request.urlopen(
            request,
            timeout=90
        ) as response:

            result = json.load(response)



        print("\n============================")
        print(" HASIL ANALYZE ")
        print("============================")


        print(
            json.dumps(
                result,
                indent=4
            )
        )


        # Cek embedding jika tersedia

        if "embedding" in result:

            print(
                "\nJumlah dimensi embedding:",
                len(result["embedding"])
            )


        elif "data" in result and "embedding" in result["data"]:

            print(
                "\nJumlah dimensi embedding:",
                len(result["data"]["embedding"])
            )



    except urllib.error.HTTPError as error:

        print(
            "\nHTTP ERROR:",
            error.code
        )

        print(
            error.read().decode("utf-8")
        )


    except urllib.error.URLError as error:

        print(
            "\nTidak dapat terhubung ke FastAPI:",
            error.reason
        )



if __name__ == "__main__":
    main()