import cv2

path = "dataset/photos/test.jpg"
image = cv2.imread(path)

if image is None:
    print("Photo not found or not readable:", path)
else:
    height, width, channels = image.shape
    print("Width:", width, "Height:", height, "Channels:", channels)

    # OpenCV stores colours as Blue, Green, Red
    blue, green, red = image[height // 2, width // 2]
    print("Centre pixel -> R:", red, "G:", green, "B:", blue)

    # Shrink large photos so they fit on screen
    scale = min(1.0, 700 / max(height, width))
    preview = cv2.resize(image, None, fx=scale, fy=scale)

    cv2.imshow("Preview - press any key to close", preview)
    cv2.waitKey(0)
    cv2.destroyAllWindows()