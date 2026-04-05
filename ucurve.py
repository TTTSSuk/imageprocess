import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# โหลดข้อมูลจาก CSV
data = pd.read_csv("D:/internNR/data/2025_05_09T23.14.03_DONE.csv")  # แก้ชื่อไฟล์ให้ตรง

# แยกข้อมูล X และ Y
x = data["X"]
y = data["Y"]

# ฟิตพาราโบลา (Polynomial degree 2)
coeffs = np.polyfit(x, y, 2)  # ได้ค่า a, b, c
a, b, c = coeffs

# สร้างจุด x ใหม่เพื่อพล็อตเส้นโค้งลื่นๆ
x_fit = np.linspace(x.min(), x.max(), 300)
y_fit = a * x_fit**2 + b * x_fit + c

# หาค่าจุดต่ำสุด (vertex ของพาราโบลา)
h = -b / (2*a)
k = a*h**2 + b*h + c

# พล็อตกราฟ
plt.plot(x_fit, y_fit, color="green", label="Fitted U-Curve")
plt.scatter(x, y, color="blue", label="Original Data")
plt.scatter(h, k, color="red", label=f"Min Point ({h:.1f}, {k:.1f})")

plt.xlabel("X")
plt.ylabel("Y")
plt.title("U-Curve Fitted from CSV Data")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

print(f"Minimum point is at x = {h:.2f}, y = {k:.2f}")



# plot graph

# import pandas as pd
# import matplotlib.pyplot as plt

# data = pd.read_csv('testcurve_values.csv')

# # หาค่า y ที่ต่ำที่สุด และตำแหน่ง x ที่ตรงกับค่านั้น
# min_index = data['Y'].idxmin()
# min_x = data['X'][min_index]
# min_y = data['Y'][min_index]

# # พล็อตกราฟ
# plt.plot(data['X'], data['Y'], marker='o', label='U-Curve')
# plt.scatter(min_x, min_y, color='red', zorder=5, label=f'Min Point ({min_x}, {min_y})')

# plt.xlabel('X-axis')
# plt.ylabel('Y-axis')
# plt.title('U-Curve Graph with Minimum Point')
# plt.legend()
# plt.grid(True)
# plt.show()

# print(f"Minimum point: x = {min_x}, y = {min_y}")
