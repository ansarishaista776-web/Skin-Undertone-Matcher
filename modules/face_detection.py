import cv2
import mediapipe as mp

MODEL_PATH = "models/face_landmarker.task"


def detect_faces(image_bgr):
    """Return one list of (x, y) pixel points for every face found."""
    options = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=MODEL_PATH),
        num_faces=2,  # 2, so that we can notice multiple faces
    )

    # MediaPipe needs RGB, OpenCV gives BGR
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

    with mp.tasks.vision.FaceLandmarker.create_from_options(options) as landmarker:
        result = landmarker.detect(mp_image)

    height, width = image_bgr.shape[:2]
    faces = []
    for face in result.face_landmarks:
        # Landmarks are between 0 and 1, so convert them to pixels
        points = [(int(p.x * width), int(p.y * height)) for p in face]
        faces.append(points)
    return faces


if __name__ == "__main__":
    image = cv2.imread("dataset/photos/test.jpg")
    if image is None:
        raise SystemExit("Photo not found")

    faces = detect_faces(image)
    print("Faces found:", len(faces))

    for points in faces:
        print("Landmarks:", len(points))
        for point in points:
            cv2.circle(image, point, 5, (0, 255, 0), -1)

    preview = cv2.resize(image, None, fx=0.3, fy=0.3)
    cv2.imshow("Landmarks - press any key", preview)
    cv2.waitKey(0)
    cv2.destroyAllWindows()