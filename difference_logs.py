import pandas as pd

df = pd.read_csv("D:/internNR/data/focus_difference.csv")
df['Difference'] = df['Best_Focus'] - df['X_min']
print(df[['Folder', 'Best_Focus', 'X_min', 'Difference']])
