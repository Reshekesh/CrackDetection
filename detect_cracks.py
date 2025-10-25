from PIL import Image, ImageFilter, ImageDraw
import numpy as np

# Load image
image_path = "pavement.jpg"
image = Image.open(image_path).convert("L")  # Convert to grayscale

# Apply edge detection (Sobel)
def sobel_edge_detection(img):
    img_array = np.array(img, dtype=float)
    
    # Sobel kernels
    Kx = np.array([[-1,0,1],[-2,0,2],[-1,0,1]])
    Ky = np.array([[-1,-2,-1],[0,0,0],[1,2,1]])
    
    # Pad image
    padded = np.pad(img_array, ((1,1),(1,1)), mode='edge')
    
    Gx = np.zeros_like(img_array)
    Gy = np.zeros_like(img_array)
    
    # Convolve
    for i in range(img_array.shape[0]):
        for j in range(img_array.shape[1]):
            region = padded[i:i+3, j:j+3]
            Gx[i,j] = np.sum(Kx*region)
            Gy[i,j] = np.sum(Ky*region)
    
    # Gradient magnitude
    G = np.hypot(Gx, Gy)
    G = G / G.max() * 255
    return Image.fromarray(G.astype(np.uint8))

# Detect edges
edges = sobel_edge_detection(image)

# Optional: Draw contours on original
contours_image = Image.new("RGB", image.size)
contours_image.paste(image.convert("RGB"))

draw = ImageDraw.Draw(contours_image)
edge_array = np.array(edges)
for y in range(edge_array.shape[0]):
    for x in range(edge_array.shape[1]):
        if edge_array[y,x] > 100:  # threshold for strong edges
            draw.point((x,y), fill=(255,0,0))  # mark edges in red

# Save output
edges.save("pavement_edges.png")
contours_image.save("pavement_contours.png")

print("Edge detection complete. Output saved as 'pavement_edges.png' and 'pavement_contours.png'")
