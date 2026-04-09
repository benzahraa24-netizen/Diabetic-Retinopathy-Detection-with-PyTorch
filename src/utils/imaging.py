import cv2
import numpy as np

def crop_circle(img):
    """Crop the circular fundus region to remove black borders."""
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5,5), 0)
    rows = gray.shape[0]
    circles = cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT, 1, rows/8,
                               param1=100, param2=30,
                               minRadius=int(min(h,w)*0.3), maxRadius=int(min(h,w)*0.6))
    if circles is not None:
        circles = np.uint16(np.around(circles))
        for c in circles[0, :]:
            x, y, r = c
            mask = np.zeros((h,w), dtype=np.uint8)
            cv2.circle(mask, (x,y), r, 255, -1)
            masked = cv2.bitwise_and(img, img, mask=mask)
            x1, x2 = max(0, x-r), min(w, x+r)
            y1, y2 = max(0, y-r), min(h, y+r)
            return masked[y1:y2, x1:x2]
    # fallback: center crop square
    m = min(h,w)
    y1 = (h-m)//2; x1 = (w-m)//2
    return img[y1:y1+m, x1:x1+m]

def shade_correction(img, blur_ksize=51):
    """Subtract low-frequency illumination (shade), then normalize."""
    rgb = img.astype(np.float32)
    for c in range(3):
        bg = cv2.GaussianBlur(rgb[:,:,c], (blur_ksize, blur_ksize), 0)
        rgb[:,:,c] = cv2.addWeighted(rgb[:,:,c], 1.5, -bg, 0.5, 0)
    rgb = np.clip(rgb, 0, 255).astype(np.uint8)
    return rgb

def apply_clahe(img):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    l2 = clahe.apply(l)
    lab2 = cv2.merge((l2, a, b))
    return cv2.cvtColor(lab2, cv2.COLOR_LAB2BGR)

def variance_of_laplacian(image):
    """Focus measure: higher is sharper."""
    return cv2.Laplacian(image, cv2.CV_64F).var()

def preprocess_image(img_bgr, size=512):
    """Full pipeline: crop -> shade-correct -> CLAHE -> resize -> RGB float [0,1]."""
    x = crop_circle(img_bgr)
    x = shade_correction(x)
    x = apply_clahe(x)
    x = cv2.resize(x, (size, size), interpolation=cv2.INTER_AREA)
    x = cv2.cvtColor(x, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return x
