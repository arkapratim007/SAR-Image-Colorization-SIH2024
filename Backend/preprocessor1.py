from google.colab import files
uploaded = files.upload()

filename = list(uploaded.keys())[0]

import cv2
import numpy as np
from google.colab.patches import cv2_imshow # Import the Colab patch for image display

# Load the SAR image
image = cv2.imread(filename, cv2.IMREAD_GRAYSCALE)

# Normalize the image (optional)
normalized_image = cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX)

# Apply a median filter to reduce speckle noise
denoised_image = cv2.medianBlur(normalized_image, 3)

# Apply Gaussian blur for additional noise reduction (optional)
blurred_image = cv2.GaussianBlur(denoised_image, (3, 3), 0)

# Apply edge detection (optional)
edges = cv2.Canny(blurred_image, 100, 200)

# Enhance contrast using Histogram Equalization (optional)
enhanced_image = cv2.equalizeHist(blurred_image)


cv2_imshow(image) # Use cv2_imshow instead of cv2.imshow
cv2_imshow(denoised_image)
cv2_imshow(blurred_image)
cv2_imshow(edges)
cv2_imshow(enhanced_image)

# cv2.waitKey(0)  # These functions are not needed in Colab
# cv2.destroyAllWindows()

# Save the processed images
cv2.imwrite('normalized_image.jpg', normalized_image)
cv2.imwrite('denoised_image.jpg', denoised_image)
cv2.imwrite('blurred_image.jpg', blurred_image)
cv2.imwrite('edges.jpg', edges)
cv2.imwrite('enhanced_image.jpg', enhanced_image)