import numpy as np
import os
import glob
from astropy.io import fits
from astropy.stats import sigma_clipped_stats
from scipy.ndimage import gaussian_filter, label
from skimage.measure import regionprops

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
    x_min_values = {}  # Dictionary to store X_min for each focus

    print(f"\n🔍 กำลังประมวลผลโฟลเดอร์: {folder_name}")

    for focus in focus_values:
        file_path = os.path.join(folder, f"FILE_CURRENT_FOCUS{focus}.fits")
        if not os.path.exists(file_path):
            continue

        with fits.open(file_path) as hdul:
            data = hdul[0].data
            mean, median, std = sigma_clipped_stats(data, sigma=3.0)
            threshold = median + THRESH_SIGMA * std
            smoothed_data = gaussian_filter(data, sigma=1.0)
            bright = smoothed_data > threshold
            labeled_array, num_features = label(bright)
            regions = regionprops(labeled_array, intensity_image=smoothed_data)

            filtered_coords = []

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

            avg_d = np.mean([d for _, d in filtered_coords]) if filtered_coords else 0
            focus_avg_diameters[focus] = avg_d

            # คำนวณค่า X_min สำหรับแต่ละ focus (ถ้าใช้พาราโบลา)
            if len(focus_avg_diameters) > 1:  # ต้องมีข้อมูลอย่างน้อย 2 จุด
                coeffs = np.polyfit(list(focus_avg_diameters.keys()), list(focus_avg_diameters.values()), 2)
                a, b, c = coeffs
                x_min = -b / (2 * a)
                x_min_values[focus] = x_min

    # คำนวณค่า R-squared และ Best Focus
    y_vals = list(focus_avg_diameters.values())
    x_vals = list(focus_avg_diameters.keys())

    if len(x_vals) > 1 and len(y_vals) > 1:  # ต้องมีข้อมูลอย่างน้อย 2 จุด
        coeffs = np.polyfit(x_vals, y_vals, 2)
        y_fit = np.polyval(coeffs, x_vals)
        ss_res = np.sum((np.array(y_vals) - y_fit) ** 2)
        ss_tot = np.sum((np.array(y_vals) - np.mean(y_vals)) ** 2)
        r_squared = 1 - (ss_res / ss_tot)

        # คำนวณค่า Best Focus จากค่าพาราโบลา
        a, b, c = coeffs
        best_focus = -b / (2 * a)
    else:
        # ถ้าไม่มีข้อมูลพอ ก็ไม่ทำการคำนวณ
        r_squared = None
        best_focus = None
        print("⚠️ ไม่มีข้อมูลพอในการคำนวณค่า R-squared และ Best focus")

    # ========== บันทึกข้อมูลเป็นไฟล์ .txt ========== #
    os.makedirs(output_folder, exist_ok=True)
    txt_filename = os.path.join(output_folder, f"{folder_name}_focus_data.txt")

    with open(txt_filename, mode='w') as file:
        file.write(f"Image count: {len(focus_values)}\n")
        if focus_avg_diameters:  # ตรวจสอบว่า focus_avg_diameters มีข้อมูลหรือไม่
            for focus in focus_values:
                avg_diameter = focus_avg_diameters.get(focus, 0)
                file.write(f"Focus: {focus}, Diameter: {avg_diameter:.14f}\n")

            if r_squared is not None and best_focus is not None:
                # เขียนค่า R-squared และ Best Focus
                file.write(f"RSquared: {r_squared:.14f}\n")
                file.write(f"Best focus: {best_focus:.14f}\n")
        else:
            # ถ้าไม่มีข้อมูลใน focus_avg_diameters
            file.write("Focus data is empty. No valid data to process.\n")
            file.write("RSquared: N/A\n")
            file.write("Best focus: N/A\n")

    print(f"✅ บันทึกผลลัพธ์ใน: {txt_filename}")
