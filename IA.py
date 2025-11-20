import numpy as np
import matplotlib.pyplot as plt
from skimage.io import imread
from skimage.color import rgb2gray
from skimage.filters import threshold_otsu
from skimage.transform import resize

def box_count(binary_image, box_size):
    """
    Counts the number of non-empty boxes in a binary image for a given box size.
    """
    size = binary_image.shape[0]  # Assuming square image
    count = 0
    for i in range(0, size, box_size):
        for j in range(0, size, box_size):
            if binary_image[i:i+box_size, j:j+box_size].any():
                count += 1
    return count

# Step 1: Load the Image
image_path = 'treeimage8.jpg'  # Replace with the correct file path
try:
    image = imread(image_path)
except FileNotFoundError:
    raise FileNotFoundError(f"Error: The file '{image_path}' does not exist.")
# Step 2: Convert to Grayscale
if len(image.shape) == 3:  # RGB or RGBA image
    if image.shape[-1] == 4:  # If RGBA, remove alpha channel
        image = image[:, :, :3]
    gray_image = rgb2gray(image)
else:  # Already grayscale
    gray_image = image

# Step 2: Convert to Grayscale if Needed
if len(image.shape) == 3:  # RGB image
    gray_image = rgb2gray(image)
else:  # Already grayscale
    gray_image = image

# Step 3: Resize Image for Consistent Analysis
desired_size = 512  # Resize to 512x512 to ensure uniformity
gray_image_resized = resize(gray_image, (desired_size, desired_size), anti_aliasing=True)

# Step 4: Apply Otsu's Thresholding to Binarize Image
threshold = threshold_otsu(gray_image_resized)
binary_image = (gray_image_resized < threshold).astype(np.float32)  # Ensure binary structure

# Step 5: Display the Binary Image for Verification
plt.figure(figsize=(6, 6))
plt.imshow(binary_image, cmap='gray')
plt.title('Binary Image')
plt.axis('off')
plt.show()

# Step 6: Perform Box-Counting Method
box_sizes = [1, 2, 4, 8, 16, 32, 64, 128]  # Smaller box sizes for better detail
counts = [box_count(binary_image, size) for size in box_sizes]

print(counts)
# Step 6: Log-Log Transformations
log_box_sizes = np.log(1 / np.array(box_sizes))
log_counts = np.log(counts)

# Step 7: Linear Regression to Calculate Fractal Dimension
slope, intercept = np.polyfit(log_box_sizes, log_counts, 1)
fractal_dimension = -slope

# Step 8: Log-Log Plot
plt.figure(figsize=(8, 6))
plt.plot(log_box_sizes, log_counts, 'o-', label="Box-Counting Data")
plt.plot(log_box_sizes, slope * log_box_sizes + intercept, 'r--', label=f"Fit: D = {fractal_dimension:.2f}")
plt.xlabel("log(1 / box size)")
plt.ylabel("log(Number of boxes)")
plt.title("Log-Log Plot for Fractal Dimension")
plt.legend()
plt.grid(True, which="both", linestyle="--", linewidth=0.5)
plt.show()

# Step 9: Print Results
print("Box Size (Pixels) | Number of Boxes (N(r))")
print("------------------------------------------")
for size, count in zip(box_sizes, counts):
    print(f"{size:>16} | {count}")