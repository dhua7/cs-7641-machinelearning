import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.decomposition import FastICA
import matplotlib.pyplot as plt

bankruptcyData = pd.read_csv('company_bankruptcy_data.csv')

X = bankruptcyData

#scale features
scale = StandardScaler()
X_scaled = scale.fit_transform(X)

X.columns = X.columns.astype(str)
# ICA: choose number of components (≤ number of features)
n_components = min(X_scaled.shape[1], 50)  
ica = FastICA(n_components=n_components, random_state=38, max_iter=1000)
X_scaled_ica = ica.fit_transform(X_scaled)

# Create DataFrame of independent components
X_scaled_ica_df = pd.DataFrame(X_scaled_ica, columns=[f'IC{i+1}' for i in range(X_scaled_ica.shape[1])])
print(X_scaled_ica_df.head())

# Plot variance (technically, ICA doesn’t rank components by variance like PCA)
plt.figure(figsize=(8, 5))
plt.plot(np.var(X_scaled_ica, axis=0), marker='o')
plt.xlabel('Independent Component')
plt.ylabel('Variance')
plt.title('Variance of Independent Components (ICA)')
plt.grid(True)
plt.tight_layout()
plt.show()

X_ica = ica.fit_transform(X_scaled)