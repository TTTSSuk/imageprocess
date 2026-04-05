import numpy as np
import pandas as pd
import glob
import os
import matplotlib.pyplot as plt

folder_path = r"D:/internNR/data"
csv_files = glob.glob(os.path.join(folder_path, "*.csv"))

# เก็บผลลัพธ์ทั้งหมด
results = []

for file in csv_files:
    df = pd.read_csv(file)
    X = df['X'].values
    Y = df['Y'].values

    # Fit พาราโบลา (Polynomial degree 2)
    coeffs = np.polyfit(X, Y, 2)
    a, b, c = coeffs

    # หาค่า X ที่ให้ Y ต่ำสุด
    x_min = -b / (2 * a)
    y_min = a * x_min**2 + b * x_min + c

    filename = os.path.basename(file)
    results.append([filename, x_min, y_min])  # เก็บชื่อไฟล์, x_min, y_min

    # แสดงผลและพล็อตกราฟ
    print(f"📄 File: {filename}")
    print(f"  ➤ Focus with Minimum Diameter: {x_min:.14f}")
    print(f"  ➤ Minimum Y (Diameter): {y_min:.14f}\n")

    x_fit = np.linspace(min(X), max(X), 500)
    y_fit = a * x_fit**2 + b * x_fit + c

    plt.figure(figsize=(8, 5))
    plt.scatter(X, Y, color='red', label='Original Data')
    plt.plot(x_fit, y_fit, label='Fitted U-curve (Quadratic)')
    plt.axvline(x_min, color='green', linestyle='--', label=f'Min at X = {x_min:.14f}')
    plt.xlabel('X (Focus Value)')
    plt.ylabel('Y (Average Diameter)')
    plt.title(f'Average Diameter - {filename}')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

# # 🔽 บันทึกผลรวม x_min เป็นไฟล์ .csv
# output_csv = os.path.join(folder_path, "summary_x_min_results.csv")
# # สร้าง DataFrame จาก results (มี 3 คอลัมน์)
# df_result = pd.DataFrame(results, columns=["Filename", "X_min", "Y_min"])

# # บันทึกเฉพาะ 2 คอลัมน์แรก
# df_result[["Filename", "X_min"]].to_csv(output_csv, index=False)

# print(f"✅ บันทึกเฉพาะค่า X_min แล้วที่: {output_csv}")

