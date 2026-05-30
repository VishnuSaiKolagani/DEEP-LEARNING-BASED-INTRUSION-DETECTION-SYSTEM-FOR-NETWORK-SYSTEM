import pandas as pd

data = pd.read_csv('dataset/KDDTrain+.txt', header=None)
mask = data.isin(['normal']).any(axis=1)
vals = pd.unique(data[mask].iloc[:, -1])
print('unique last-col for rows with "normal":', vals)
print('counts:')
print(data.iloc[:, -1].value_counts().sort_index())
print('\nSample rows with normal:')
print(data[mask].head())
