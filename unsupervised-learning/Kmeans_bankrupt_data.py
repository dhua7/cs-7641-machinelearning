import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import umap
#insert data from cancer data set
bankruptcyData = pd.read_csv('company_bankruptcy_data.csv')

X = bankruptcyData
print(X.head())

#scale features
scale = StandardScaler()
X_scaled = scale.fit_transform(X)

# Use UMAP to reduce to 2D for visualization
reducer = umap.UMAP(n_components=2, random_state=42)
X_2d = reducer.fit_transform(X_scaled)


bankrupt_results = []
clustersList = [2,10,25,50,100,250,500]
inertias = []

for clusters in clustersList:
    kmeans_bankrupt = KMeans(n_clusters=clusters, random_state=38, n_init='auto').fit(X_scaled)
    inertias.append(kmeans_bankrupt.inertia_)
    bankrupt_results.append({'n_clusters': clusters, 'inertia': kmeans_bankrupt.inertia_})
    
    # Plot the UMAP-transformed data colored by cluster assignment
    plt.figure(figsize=(6, 5))
    plt.scatter(X_2d[:, 0], X_2d[:, 1], c=kmeans_bankrupt.labels_, cmap='viridis', s=50)
    plt.title(f'UMAP + KMeans with {clusters} Clusters')
    plt.xlabel('UMAP Dimension 1')
    plt.ylabel('UMAP Dimension 2')
    plt.colorbar(label='Cluster')
    plt.tight_layout()
    plt.show()

bankrupt_results_df = pd.DataFrame(bankrupt_results)
#stage_results_df = pd.DataFrame(stage_results)
print(bankrupt_results_df)

#plot elbow curve
plt.figure(figsize=(6, 4))
plt.plot(clustersList, inertias, marker='o')
plt.title('Elbow Method: Inertia vs. Cluster Count')
plt.xlabel('Number of Clusters')
plt.ylabel('Total Within-Cluster SS (Inertia)')
plt.grid(True)
plt.tight_layout()
plt.show()