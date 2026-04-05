import numpy as np
import matplotlib.pyplot as plt
from astropy.io import fits
from astropy.stats import sigma_clipped_stats
from scipy.ndimage import label, gaussian_filter
from skimage.measure import regionprops
import matplotlib.patches as patches

# รายชื่อไฟล์ FITS
filenames = [f"FILE_CURRENT_FOCUS{f}.fits" for f in [2300, 2650, 3000, 3350, 3700, 4050, 4400, 4750, 5100]]

# ค่าตัวกรอง
MIN_PIXELS_PER_STAR = 2
THRESH_SIGMA = 1.0
MIN_DIST_BETWEEN_STARS = 7  # pixel
MAX_NEARBY_STARS = 2

# ฟังก์ชันนับจำนวนดาวที่อยู่ใกล้จุดใหม่ (x, y)
def count_close_stars(x, y, existing_coords, min_dist):
    count = 0
    for (y2, x2), _ in existing_coords:
        if np.hypot(x - x2, y - y2) < min_dist:
            count += 1
    return count

for file in filenames:
    with fits.open(file) as hdul:
        data = hdul[0].data

        # คำนวณค่ากลางและ threshold
        mean, median, std = sigma_clipped_stats(data, sigma=3.0)
        threshold = median + THRESH_SIGMA * std

        # Gaussian smoothing
        smoothed_data = gaussian_filter(data, sigma=1.0)
        bright = smoothed_data > threshold
        labeled_array, num_features = label(bright)
        regions = regionprops(labeled_array, intensity_image=smoothed_data)

        filtered_coords = []
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.imshow(data, cmap='gray', origin='lower', vmin=median, vmax=median + 5 * std)

        for region in regions:
            if region.area < MIN_PIXELS_PER_STAR:
                continue
            if region.eccentricity > 0.92:
                continue
            if region.mean_intensity < threshold + 0.5 * std:
                continue

            y, x = region.centroid
            diameter = 2 * np.sqrt(region.area / np.pi)

            nearby_count = count_close_stars(x, y, filtered_coords, MIN_DIST_BETWEEN_STARS)
            if nearby_count >= MAX_NEARBY_STARS:
                continue

            filtered_coords.append(((y, x), diameter))
            circle = patches.Circle((x, y), radius=5, edgecolor='red', facecolor='none', linewidth=1)
            ax.add_patch(circle)

        focus_value = file.split("FILE_CURRENT_FOCUS")[1].split(".fits")[0]
        ax.text(10, 10, f"Total stars: {len(filtered_coords)}", color='cyan', fontsize=12, weight='bold',
                bbox=dict(facecolor='black', alpha=0.5))
        plt.colorbar(ax.images[0], ax=ax)
        plt.title(f"FITS Image - Focus: {focus_value}")
        plt.show()

        print(f"FITS Image - Focus: {focus_value}")
        for i, ((y, x), d) in enumerate(filtered_coords, 1):
            print(f" Star {i}: Centroid = ({x:.2f}, {y:.2f}), Diameter ≈ {d:.14f}")
        print(f" Average Diameter = {np.mean([d for _, d in filtered_coords]):.14f} \n")