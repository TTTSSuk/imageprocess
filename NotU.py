import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

base_path = r"D:\internNR\data\NotU"

files = [
    "datanotu.csv",
    "2datanotu.csv",
    "ucurve.csv",
    "2ucurve.csv",
    "2fitsDimeter15-44.csv"
]

full_paths = [os.path.join(base_path, file) for file in files]

for i, file in enumerate(full_paths):
    df = pd.read_csv(file)
    df.columns = df.columns.str.strip()
    X = df['X'].values
    Y = df['Y'].values

    if len(X) < 6:
        msg = f"กราฟที่ {i + 1}: ⚠️ จุดข้อมูลน้อยเกินไป (มี {len(X)} จุด) — ควรมีอย่างน้อย 6–9 จุด เพื่อให้เห็นรูปตัว U ชัดเจน"
    else:
        coeffs = np.polyfit(X, Y, 2)
        a, b, c = coeffs
        x_vertex = -b / (2 * a)

        if a <= 0:
            if x_vertex <= np.median(X):
                msg = (f"กราฟที่ {i + 1}: ⚠️ กราฟไม่โค้งเว้าขึ้น (a ≤ 0)\n"
                       f"   📌 แนะนำ: เพิ่มค่า Y ทางด้านขวา (X > {np.median(X):.2f}) หรือเพิ่มจุดที่มี Y สูงกว่าตรงกลาง")
            else:
                msg = (f"กราฟที่ {i + 1}: ⚠️ กราฟไม่โค้งเว้าขึ้น (a ≤ 0)\n"
                       f"   📌 แนะนำ: เพิ่มค่า Y ทางด้านซ้าย (X < {np.median(X):.2f}) หรือเพิ่มจุดที่มี Y สูงกว่าตรงกลาง")
        elif x_vertex <= min(X):
            msg = f"กราฟที่ {i + 1}: ↖️ จุดต่ำสุดอยู่ด้านซ้ายเกินไป\n   📌 แนะนำ: เพิ่มจุดข้อมูลด้านซ้ายที่มีค่า Y สูงขึ้น"
        elif x_vertex >= max(X):
            msg = f"กราฟที่ {i + 1}: ↗️ จุดต่ำสุดอยู่ด้านขวาเกินไป\n   📌 แนะนำ: เพิ่มจุดข้อมูลด้านขวาที่มีค่า Y สูงขึ้น"
        else:
            msg = f"กราฟที่ {i + 1}: ✅ กราฟนี้สามารถเป็นรูปตัว U ได้ตามสมมติฐาน"

    print(msg)

    plt.figure(figsize=(5, 4))
    plt.plot(X, Y, marker='o')
    plt.title(f'NotU {i + 1}')
    plt.xlabel('X')
    plt.ylabel('Y')
    plt.grid(True)
    plt.tight_layout()
    plt.show()
