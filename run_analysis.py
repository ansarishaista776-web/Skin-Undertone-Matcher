import cv2

from modules.color_extraction import extract_skin_colour
from modules.face_detection import detect_faces
from modules.skin_segmentation import create_skin_mask
from modules.undertone_prediction import predict_skin

image = cv2.imread("dataset/photos/test.jpg")
if image is None:
    raise SystemExit("Photo not found")

faces = detect_faces(image)
if len(faces) != 1:
    raise SystemExit(f"Need exactly 1 face, found {len(faces)}")

colour = extract_skin_colour(image, create_skin_mask(image, faces[0]))
prediction = predict_skin(colour["lab"])

print("\n===== SKINMATCH AI RESULT =====")
print("HEX        :", colour["hex"])
print("RGB        :", colour["rgb"])
print("LAB        :", colour["lab"])
print("Skin depth :", prediction["depth"])
print("Undertone  :", prediction["undertone"])
print("Note: prototype model trained on synthetic data")