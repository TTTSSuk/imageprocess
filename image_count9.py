import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from numpy.polynomial.polynomial import Polynomial

# ข้อมูลที่ให้มา
data = pd.read_csv("2fitsDimeter.csv")

X = data['X'].values
Y = data['Y'].values

# Fit พาราโบลา (Polynomial degree 2)
coeffs = np.polyfit(X, Y, 2)
a, b, c = coeffs

# หาค่า X ที่ให้ Y ต่ำสุด (vertex ของพาราโบลา)
x_min = -b / (2 * a)
y_min = a * x_min**2 + b * x_min + c

print("Result must be:", x_min)
print("Minimum Y =", y_min)


# Optional: plot เพื่อตรวจสอบความเป็น U-curve
x_fit = np.linspace(min(X), max(X), 500)
y_fit = a * x_fit**2 + b * x_fit + c

plt.scatter(X, Y, color='red', label='Original Data')
plt.plot(x_fit, y_fit, label='Fitted U-curve (Quadratic)')
plt.axvline(x_min, color='green', linestyle='--', label=f'Min at X = {x_min:.2f}')
plt.xlabel('X')
plt.ylabel('Y')
plt.title('AverDimeter')
plt.legend()
plt.grid(True)
plt.show()
