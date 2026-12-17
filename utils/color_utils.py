import numpy as np


def normalize_lighting(image_bgr, strength=0.8):
    """Reduce a colour cast (Shades of Gray method). Returns a new image."""
    pixels = image_bgr.reshape(-1, 3).astype(np.float64)

    # Ignore pure black and washed-out pixels
    usable = pixels[(pixels.max(axis=1) < 250) & (pixels.min(axis=1) > 5)]
    if len(usable) == 0:
        return image_bgr.copy()

    # Estimate the colour of the light for B, G and R
    light = np.mean(usable ** 6, axis=0) ** (1 / 6)

    gains = 1 + strength * (light.mean() / light - 1)
    gains = np.clip(gains, 0.8, 1.25)  # never change too much
    return np.clip(image_bgr * gains, 0, 255).astype(np.uint8)


if __name__ == "__main__":
    import cv2
    from skimage import color

    from modules.color_extraction import extract_skin_colour
    from modules.face_detection import detect_faces
    from modules.skin_segmentation import create_skin_mask

    original = cv2.imread("dataset/photos/test.jpg")
    if original is None:
        raise SystemExit("Photo not found")

    # Fake a yellow bulb: less blue, more red
    yellow = np.clip(original * np.array([0.82, 0.97, 1.08]), 0, 255).astype(np.uint8)
    mask = create_skin_mask(original, detect_faces(original)[0])

    def skin_lab(image):
        return np.array(extract_skin_colour(image, mask)["lab"])

    before = color.deltaE_ciede2000(skin_lab(original), skin_lab(yellow))
    after = color.deltaE_ciede2000(skin_lab(normalize_lighting(original)),
                                   skin_lab(normalize_lighting(yellow)))
    print("Difference without correction:", round(float(before), 2))
    print("Difference with correction   :", round(float(after), 2))