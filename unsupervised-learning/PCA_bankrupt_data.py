import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt

bankruptcyData = pd.read_csv('company_bankruptcy_data.csv')

X = bankruptcyData

#scale features
scale = StandardScaler()
X_scaled = scale.fit_transform(X)


pca = PCA().fit(X_scaled)

# Get explained variance
explained_var_ratio = pca.explained_variance_ratio_
cumulative_var = explained_var_ratio.cumsum()

# Create table
pca_table = pd.DataFrame({
    'Component': range(1, len(explained_var_ratio) + 1),
    'Explained Variance Ratio': explained_var_ratio,
    'Cumulative Explained Variance': cumulative_var
})

print(pca_table.head(60))  

# Plot explained variance
plt.figure(figsize=(8, 5))
plt.plot(np.cumsum(pca.explained_variance_ratio_), marker='o')
plt.xlabel('Number of Components')
plt.ylabel('Cumulative Explained Variance')
plt.title('PCA: Explained Variance vs. Components')
plt.grid(True)
plt.tight_layout()
plt.show()

X_pca = pca.fit_transform(X_scaled)
print(X_pca.shape)
print(X_pca[:5])  # Show first 5 rows
X_pca_df = pd.DataFrame(X_pca, columns=[f'PC{i+1}' for i in range(X_pca.shape[1])])
print(X_pca_df)
