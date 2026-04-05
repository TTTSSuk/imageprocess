import numpy as np
import csv
import os
import glob
import matplotlib.pyplot as plt
from astropy.io import fits
from astropy.stats import sigma_clipped_stats
from scipy.ndimage import label, gaussian_filter
from skimage.measure import regionprops
import matplotlib.patches as patches

# ========== CONFIG ========== #
base_dir = "D:/internNR/LOGS_A"
output_folder = r"D:/internNR/data"
focus_values = [12058, 12408, 12758, 13108, 13458, 13808, 14158, 14508, 14858]

# ตัวกรองดาว
MIN_PIXELS_PER_STAR = 2
THRESH_SIGMA = 1.0
MIN_DIST_BETWEEN_STARS = 7
MAX_NEARBY_STARS = 2

# ========== ฟังก์ชันช่วย ========== #
def count_close_stars(x, y, existing_coords, min_dist):
    count = 0
    for (y2, x2), _ in existing_coords:
        if np.hypot(x - x2, y - y2) < min_dist:
            count += 1
    return count

# ========== เริ่มต้นประมวลผลแต่ละโฟลเดอร์ ========== #
folders = glob.glob(os.path.join(base_dir, "2025_05_*/"))

for folder in folders:
    folder_name = os.path.basename(os.path.normpath(folder))
    focus_avg_diameters = {}

    print(f"\n🔍 กำลังประมวลผลโฟลเดอร์: {folder_name}")

    for focus in focus_values:
        file_path = os.path.join(folder, f"FILE_CURRENT_FOCUS{focus}.fits")
        if not os.path.exists(file_path):
            continue

        with fits.open(file_path) as hdul:
            data = hdul[0].data
            mean, median, std = sigma_clipped_stats(data, sigma=3.0)
            threshold = median + THRESH_SIGMA * std   #แยกวัตถุออกจากพื้นหลัง
            smoothed_data = gaussian_filter(data, sigma=1.0)   #ทำให้ภาพเรียบขึ้นก่อนวิเคราะห์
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

            avg_d = np.mean([d for _, d in filtered_coords]) if filtered_coords else 0
            focus_avg_diameters[focus] = avg_d

            ax.text(10, 10, f"Total stars: {len(filtered_coords)}", color='cyan', fontsize=12, weight='bold',
                    bbox=dict(facecolor='black', alpha=0.5))
            plt.colorbar(ax.images[0], ax=ax)
            plt.title(f"{folder_name} - Focus {focus}")
            plt.show()

            print(f"Focus {focus}: Average Diameter = {avg_d:.14f}")
            # for i, ((y, x), d) in enumerate(filtered_coords, 1):
            #     print(f" Star {i}: Centroid = ({x:.2f}, {y:.2f}), Diameter ≈ {d:.6f}")

    # ========== บันทึกเป็น .csv ต่อโฟลเดอร์ ========== #
    # os.makedirs(output_folder, exist_ok=True)
    # csv_filename = os.path.join(output_folder, f"{folder_name}.csv")

    # with open(csv_filename, mode='w', newline='') as file:
    #     writer = csv.writer(file)
    #     writer.writerow(['X', 'Y'])
    #     for f in focus_values:
    #         writer.writerow([f, f"{focus_avg_diameters.get(f, 0):.14f}"])

    # print(f"✅ บันทึกผลลัพธ์ใน: {csv_filename}")
