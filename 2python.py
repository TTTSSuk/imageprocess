import pandas as pd
from tabulate import tabulate

df = pd.read_csv("phones_prices.csv")

df_sorted = df.sort_values(by='price', ascending=False)[['name', 'price']]

# แสดงราคาในรูปแบบที่มีคอมมาและทศนิยม 2 ตำแหน่ง
df_sorted['price'] = df_sorted['price'].map(lambda x: f"{x:,.2f}")

# รีเซ็ตดัชนี
df_sorted = df_sorted.reset_index(drop=True)
df_sorted.index = df_sorted.index + 1

print(tabulate(df_sorted, headers='keys', tablefmt='pretty', showindex=True))

