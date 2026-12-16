import cv2
import numpy as np
from skimage import color
from sklearn.cluster import KMeans

from modules.face_detection import detect_faces
from modules.skin_segmentation import create_skin_mask


def extract_skin_colour(image_bgr, mask):
    # Shave off the region edges (hair, face outline)
    mask = cv2.erode(mask, np.ones((9, 9), np.uint8))

    rgb = image_bgr[mask == 255][:, ::-1]  # BGR -> RGB
    lab = color.rgb2lab(rgb.reshape(-1, 1, 3)).reshape(-1, 3)

    # Drop the darkest 10% (shadows) and brightest 10% (shine)
    low, high = np.percentile(lab[:, 0], [10, 90])
    lab = lab[(lab[:, 0] >= low) & (lab[:, 0] <= high)]

    kmeans = KMeans(n_clusters=3, n_init=10, random_state=42)
    labels = kmeans.fit_predict(lab)
    counts = np.bincount(labels)
    main_lab = kmeans.cluster_centers_[counts.argmax()]

    main_rgb = color.lab2rgb(main_lab.reshape(1, 1, 3))[0, 0] * 255
    r, g, b = (int(round(float(v))) for v in main_rgb)

    return {
        "rgb": (r, g, b),
        "hex": f"#{r:02X}{g:02X}{b:02X}",
        "lab": tuple(round(float(v), 1) for v in main_lab),
        "shares": [round(float(c) / len(labels) * 100, 1) for c in counts],
    }


if __name__ == "__main__":
    image = cv2.imread("dataset/photos/test.jpg")
    if image is None:
        raise SystemExit("Photo not found")

    faces = detect_faces(image)
    if len(faces) != 1:
        raise SystemExit(f"Need exactly 1 face, found {len(faces)}")

    result = extract_skin_colour(image, create_skin_mask(image, faces[0]))
    for name, value in result.items():
        print(name, ":", value)

    r, g, b = result["rgb"]
    swatch = np.full((300, 300, 3), (b, g, r), dtype=np.uint8)
    cv2.imshow("Skin colour - press any key", swatch)
    cv2.waitKey(0)
    cv2.destroyAllWindows()