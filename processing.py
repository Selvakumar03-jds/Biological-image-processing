import numpy as np
import cv2
import matplotlib.pyplot as plt


# STEP 2 — Load Biological Image (OpenCV)
image = cv2.imread("sample1.jpeg")

# Convert BGR to RGB for correct color display
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


# STEP 3 — Convert Image to Grayscale (OpenCV)
gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


# STEP 4 — Convert Image to NumPy Array
img_array = np.array(gray_image)

print("Image Shape:", img_array.shape)


# STEP 5 — Normalize Pixel Values (NumPy)
normalized_img = img_array / 255.0


# STEP 6 — Horizontal Gradient Calculation (NumPy)
gx = np.diff(normalized_img, axis=1)


# STEP 7 — Vertical Gradient Calculation (NumPy)
gy = np.diff(normalized_img, axis=0)


# STEP 8 — Edge Strength Calculation (NumPy)
edges = np.sqrt(gx[:-1, :]**2 + gy[:, :-1]**2)


# STEP 9 — Threshold Edge Detection (NumPy)
threshold = 0.2
binary_edges = edges > threshold


# STEP 10 — Display Results (PyPlot)
plt.figure(figsize=(12,4))

plt.subplot(1,3,1)
plt.title("Original Biological Image")
plt.imshow(image_rgb)
plt.axis("off")

plt.subplot(1,3,2)
plt.title("Grayscale Image")
plt.imshow(gray_image, cmap="gray")
plt.axis("off")

plt.subplot(1,3,3)
plt.title("Detected Biological Edges")
plt.imshow(binary_edges, cmap="gray")
plt.axis("off")

plt.show()
