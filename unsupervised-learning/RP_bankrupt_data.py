import pandas as pd
from sklearn import random_projection
from sklearn.preprocessing import StandardScaler, OneHotEncoder
import matplotlib.pyplot as plt
import numpy as np

bankruptcyData = pd.read_csv('company_bankruptcy_data.csv')

X = bankruptcyData

#scale features
scale = StandardScaler()
X_scaled = scale.fit_transform(X)


rp = random_projection.GaussianRandomProjection(n_components=25)

X_scaled_rp = rp.fit_transform(X_scaled)

X_scaled_rp.shape

X_scaled_rp_df = pd.DataFrame(X_scaled_rp, columns=[f'RP{i+1}' for i in range(X_scaled_rp.shape[1])])
print(X_scaled_rp_df.head())