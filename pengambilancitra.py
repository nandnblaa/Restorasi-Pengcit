import cv2
import numpy as np
import matplotlib.pyplot as plt
import random
import math

# ================================
#      NOISE FUNCTIONS
# ================================

def add_salt_pepper_gray(img, prob):
    noisy = img.copy()
    h, w = img.shape
    num_salt = int(prob * h * w)
    num_pepper = int(prob * h * w)

    for _ in range(num_salt):
        x = random.randint(0, h-1)
        y = random.randint(0, w-1)
        noisy[x, y] = 255

    for _ in range(num_pepper):
        x = random.randint(0, h-1)
        y = random.randint(0, w-1)
        noisy[x, y] = 0

    return noisy


def add_salt_pepper_rgb(img, prob):
    noisy = img.copy()
    h, w, c = noisy.shape
    num_salt = int(prob * h * w)
    num_pepper = int(prob * h * w)

    for _ in range(num_salt):
        x = random.randint(0, h-1)
        y = random.randint(0, w-1)
        noisy[x, y] = [255, 255, 255]

    for _ in range(num_pepper):
        x = random.randint(0, h-1)
        y = random.randint(0, w-1)
        noisy[x, y] = [0, 0, 0]

    return noisy


def add_gaussian_gray(img, std):
    noise = np.random.normal(0, std, img.shape)
    noisy = img + noise
    return np.clip(noisy, 0, 255).astype(np.uint8)


def add_gaussian_rgb(img, std):
    noise = np.random.normal(0, std, img.shape)
    noisy = img + noise
    return np.clip(noisy, 0, 255).astype(np.uint8)


# ================================
#      FILTER FUNCTIONS
# ================================

def apply_filter_gray(img, size, mode):
    pad = size // 2
    h, w = img.shape
    padded = np.pad(img, pad, mode="edge")
    result = np.zeros_like(img)

    for i in range(h):
        for j in range(w):
            window = padded[i:i+size, j:j+size].flatten()

            if mode == "min":
                result[i, j] = np.min(window)
            elif mode == "max":
                result[i, j] = np.max(window)
            elif mode == "mean":
                result[i, j] = np.mean(window)
            elif mode == "median":
                result[i, j] = np.median(window)

    return result


def apply_filter_rgb(img, size, mode):
    r, g, b = cv2.split(img)

    r_f = apply_filter_gray(r, size, mode)
    g_f = apply_filter_gray(g, size, mode)
    b_f = apply_filter_gray(b, size, mode)

    return cv2.merge([r_f, g_f, b_f])


# ================================
#                MAIN
# ================================

image_files = [
    "kucing.jpeg",
    "senja.jpeg"
]

salt_pepper_levels = [0.05, 0.15]
gaussian_levels = [15, 35]
filters = ["min", "max", "mean", "median"]


for path in image_files:

    # Load RGB image
    rgb = cv2.imread(path)
    rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)

    # Convert to grayscale
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    print("\n=====================================")
    print("CITRA:", path)
    print("=====================================")

    # ================================
    #  BAGIAN AWAL: RGB → GRAYSCALE
    # ================================

    plt.figure(figsize=(10, 4))
    plt.suptitle(f"Citra Asli → Grayscale ({path})", fontsize=14)

    plt.subplot(1, 2, 1)
    plt.title("Citra Asli (RGB)")
    plt.imshow(rgb)
    plt.axis("off")

    plt.subplot(1, 2, 2)
    plt.title("Citra Grayscale")
    plt.imshow(gray, cmap="gray")
    plt.axis("off")

    plt.tight_layout()
    plt.show()

    # ================================
    #           SALT & PEPPER
    # ================================
    p1, p2 = salt_pepper_levels

    noisy1_gray = add_salt_pepper_gray(gray, p1)
    noisy2_gray = add_salt_pepper_gray(gray, p2)

    noisy1_rgb = add_salt_pepper_rgb(rgb, p1)
    noisy2_rgb = add_salt_pepper_rgb(rgb, p2)

    for f in filters:

        f1_rgb = apply_filter_rgb(noisy1_rgb, 3, f)
        f2_rgb = apply_filter_rgb(noisy2_rgb, 3, f)

        f1_gray = apply_filter_gray(noisy1_gray, 3, f)
        f2_gray = apply_filter_gray(noisy2_gray, 3, f)

        # ============= DISPLAY 2x2 (SEPERTI PDF) =============

        plt.figure(figsize=(12, 8))
        plt.suptitle(f"{f.upper()} FILTER — Salt & Pepper {p1} vs {p2}", fontsize=15)

        plt.subplot(2, 2, 1)
        plt.title(f"RGB {p1}")
        plt.imshow(f1_rgb)
        plt.axis("off")

        plt.subplot(2, 2, 2)
        plt.title(f"RGB {p2}")
        plt.imshow(f2_rgb)
        plt.axis("off")

        plt.subplot(2, 2, 3)
        plt.title(f"Gray {p1}")
        plt.imshow(f1_gray, cmap="gray")
        plt.axis("off")

        plt.subplot(2, 2, 4)
        plt.title(f"Gray {p2}")
        plt.imshow(f2_gray, cmap="gray")
        plt.axis("off")

        plt.tight_layout()
        plt.show()


    # ================================
    #           GAUSSIAN
    # ================================
    g1, g2 = gaussian_levels

    noisy1_gray = add_gaussian_gray(gray, g1)
    noisy2_gray = add_gaussian_gray(gray, g2)

    noisy1_rgb = add_gaussian_rgb(rgb, g1)
    noisy2_rgb = add_gaussian_rgb(rgb, g2)

    for f in filters:

        f1_rgb = apply_filter_rgb(noisy1_rgb, 3, f)
        f2_rgb = apply_filter_rgb(noisy2_rgb, 3, f)

        f1_gray = apply_filter_gray(noisy1_gray, 3, f)
        f2_gray = apply_filter_gray(noisy2_gray, 3, f)

        plt.figure(figsize=(12, 8))
        plt.suptitle(f"{f.upper()} FILTER — Gaussian {g1} vs {g2}", fontsize=15)

        plt.subplot(2, 2, 1)
        plt.title(f"RGB std={g1}")
        plt.imshow(f1_rgb)
        plt.axis("off")

        plt.subplot(2, 2, 2)
        plt.title(f"RGB std={g2}")
        plt.imshow(f2_rgb)
        plt.axis("off")

        plt.subplot(2, 2, 3)
        plt.title(f"Gray std={g1}")
        plt.imshow(f1_gray, cmap="gray")
        plt.axis("off")

        plt.subplot(2, 2, 4)
        plt.title(f"Gray std={g2}")
        plt.imshow(f2_gray, cmap="gray")
        plt.axis("off")

        plt.tight_layout()
        plt.show()

        # ================================
        #          OUTPUT GAUSSIAN  
        # ================================
        plt.figure(figsize=(12, 8))
        plt.suptitle(f"Hasil Filter Gaussian — {f.upper()} Filter", fontsize=15)

        # RGB std kecil
        plt.subplot(2, 2, 1)
        plt.title(f"RGB Gaussian std={g1}")
        plt.imshow(f1_rgb)
        plt.axis("off")

        # RGB std besar
        plt.subplot(2, 2, 2)
        plt.title(f"RGB Gaussian std={g2}")
        plt.imshow(f2_rgb)
        plt.axis("off")

        # Grayscale std kecil
        plt.subplot(2, 2, 3)
        plt.title(f"Gray Gaussian std={g1}")
        plt.imshow(f1_gray, cmap="gray")
        plt.axis("off")

        # Grayscale std besar
        plt.subplot(2, 2, 4)
        plt.title(f"Gray Gaussian std={g2}")
        plt.imshow(f2_gray, cmap="gray")
        plt.axis("off")

        plt.tight_layout()
        plt.show()

