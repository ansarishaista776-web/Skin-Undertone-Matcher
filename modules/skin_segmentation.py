import cv2
import numpy as np

from modules.face_detection import detect_faces

# Landmark numbers that form the corners of each region
REGIONS = {
    "forehead": [109, 10, 338, 337, 336, 9, 107, 108],
    "left_cheek": [117, 118, 101, 36, 205, 187, 123],
    "right_cheek": [346, 347, 330, 266, 425, 411, 352],
}


def create_skin_mask(image_bgr, points):
    """White (255) inside the three skin regions, black (0) elsewhere."""
    mask = np.zeros(image_bgr.shape[:2], dtype=np.uint8)
    for numbers in REGIONS.values():
        corners = np.array([points[n] for n in numbers], dtype=np.int32)
        cv2.fillPoly(mask, [corners], 255)
    return mask


if __name__ == "__main__":
    image = cv2.imread("dataset/photos/test.jpg")
    if image is None:
        raise SystemExit("Photo not found")

    faces = detect_faces(image)
    if len(faces) != 1:
        raise SystemExit(f"Need exactly 1 face, found {len(faces)}")

    mask = create_skin_mask(image, faces[0])
    print("Skin pixels:", np.count_nonzero(mask))

    # Show the regions in green, next to the mask
    overlay = image.copy()
    overlay[mask == 255] = (0, 255, 0)
    blended = cv2.addWeighted(overlay, 0.4, image, 0.6, 0)
    mask_bgr = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
    combined = np.hstack([blended, mask_bgr])

    preview = cv2.resize(combined, None, fx=0.25, fy=0.25)
    cv2.imshow("Skin regions - press any key", preview)
    cv2.waitKey(0)
    cv2.destroyAllWindows()