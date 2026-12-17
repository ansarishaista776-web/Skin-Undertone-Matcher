import cv2
import numpy as np

from modules.face_detection import detect_faces
from modules.skin_segmentation import create_skin_mask

ADVICE = ("Upload a clear photograph in natural daylight without "
          "beauty filters or heavy makeup.")


def check_quality(image, faces):
    """Return errors (stop) and warnings (continue with care)."""
    errors, warnings, metrics = [], [], {}
    height, width = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    if min(height, width) < 300:
        errors.append("Image is too small (minimum 300 x 300).")

    # Brightness of the whole photo, so deep skin is not called "dark photo"
    metrics["mean_brightness"] = round(float(gray.mean()), 1)
    brightest = float(np.percentile(gray, 95))
    if brightest < 100 or gray.mean() < 60:
        errors.append("Photo is underexposed (too dark).")
    if gray.mean() > 195:
        errors.append("Photo is overexposed (too bright).")

    # One colour much stronger than the others
    means = image.reshape(-1, 3).mean(axis=0)
    metrics["colour_cast"] = round(float(means.max() / max(means.min(), 1)), 2)
    if metrics["colour_cast"] > 1.3:
        warnings.append("Strong colour in the lighting or background.")

    if len(faces) != 1:
        errors.append(f"Need exactly one face, found {len(faces)}.")
    else:
        points = np.array(faces[0])
        x1, y1 = np.clip(points.min(axis=0), 0, [width - 1, height - 1])
        x2, y2 = np.clip(points.max(axis=0), 0, [width - 1, height - 1])

        if x2 - x1 < 200:
            errors.append("Face is too small. Move closer to the camera.")
        else:
            # Blur: measured on the face, resized to a fixed width
            face = gray[y1:y2 + 1, x1:x2 + 1]
            new_height = int(face.shape[0] * 500 / face.shape[1])
            face = cv2.resize(face, (500, new_height))
            metrics["sharpness"] = round(float(cv2.Laplacian(face, cv2.CV_64F).var()), 1)
            if metrics["sharpness"] < 25:
                errors.append("Photo is blurry.")

            skin = image[create_skin_mask(image, faces[0]) == 255]
            metrics["skin_pixels"] = len(skin)
            if len(skin) < 2000:
                errors.append("Not enough skin is visible.")
            elif (skin.max(axis=1) >= 250).mean() > 0.3:
                errors.append("Skin is washed out by strong light.")

    return {"suitable": not errors, "errors": errors,
            "warnings": warnings, "metrics": metrics}


if __name__ == "__main__":
    original = cv2.imread("dataset/photos/test.jpg")
    if original is None:
        raise SystemExit("Photo not found")

    # Make bad copies of the photo to test the checks
    tests = {
        "original": original,
        "dark": cv2.convertScaleAbs(original, alpha=0.25),
        "bright": cv2.convertScaleAbs(original, alpha=1.6, beta=40),
        "blurry": cv2.GaussianBlur(original, (0, 0), 8),
    }
    for name, image in tests.items():
        report = check_quality(image, detect_faces(image))
        print(f"\n--- {name} --- suitable: {report['suitable']}")
        print("errors  :", report["errors"])
        print("warnings:", report["warnings"])
        print("metrics :", report["metrics"])
        if not report["suitable"]:
            print(ADVICE)