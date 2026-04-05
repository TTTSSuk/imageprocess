import numpy as np
import pandas as pd
import os
import matplotlib.pyplot as plt

# ระบุ path ของไฟล์โดยตรง
file_path = r"D:/internNR/data/real23.14.03.csv"

# อ่านไฟล์
df = pd.read_csv(file_path)
X = df['X'].values
Y = df['Y'].values

# สร้าง list สำหรับเก็บผลลัพธ์
results = []

# Fit พาราโบลา (Polynomial degree 2)
coeffs = np.polyfit(X, Y, 2)
a, b, c = coeffs

# หาค่า X ที่ให้ Y ต่ำสุด
x_min = -b / (2 * a)
y_min = a * x_min**2 + b * x_min + c

filename = os.path.basename(file_path)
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

# # 🔽 บันทึกผล x_min เป็นไฟล์ .csv
# output_csv = os.path.join(os.path.dirname(file_path), "summary_x_min_results.csv")
# df_result = pd.DataFrame(results, columns=["Filename", "X_min", "Y_min"])
# df_result[["Filename", "X_min"]].to_csv(output_csv, index=False)

# print(f"✅ บันทึกเฉพาะค่า X_min แล้วที่: {output_csv}")
