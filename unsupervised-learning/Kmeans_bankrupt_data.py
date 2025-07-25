import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import silhouette_score

#insert data from cancer data set
bankruptcyData = pd.read_csv('company_bankruptcy_data.csv')

X = bankruptcyData
print(X.head())

#scale features
scale = StandardScaler()
X_scaled = scale.fit_transform(X)



bankrupt_results = []
clustersList = [2,10,25,50,100,150,250,500]
inertias = []
silhouettes = []

for clusters in clustersList:
    kmeans_bankrupt = KMeans(n_clusters=clusters, random_state=38, n_init='auto').fit(X_scaled)
    inertias.append(kmeans_bankrupt.inertia_)
    labels = kmeans_bankrupt.labels_

    # Cluster sizes
    unique, counts = np.unique(labels, return_counts=True)
    mean_size = np.mean(counts)
    min_size = np.min(counts)
    max_size = np.max(counts)
    
    if 1 < clusters < len(X):
        score = silhouette_score(X, labels)
    else:
        score = np.nan  # Not applicable

    silhouettes.append(score)

    bankrupt_results.append({'n_clusters': clusters, 'inertia': kmeans_bankrupt.inertia_, 'silhouette_score':score,'mean_cluster_size': mean_size,'min_cluster_size': min_size,'max_cluster_size': max_size})

bankrupt_results_df = pd.DataFrame(bankrupt_results)
#stage_results_df = pd.DataFrame(stage_results)
print(bankrupt_results_df)

#plot elbow curve
plt.figure(figsize=(6, 4))
plt.plot(clustersList, inertias, marker='o')
plt.title('Elbow Plot: Inertia vs. Cluster Count')
plt.xlabel('Number of Clusters')
plt.ylabel('Total Within-Cluster SS (Inertia)')
plt.grid(True)
plt.tight_layout()
plt.show()


optInertias = []
for r in range(10):  # try multiple seeds
    # KMeans
    kmeans = KMeans(n_clusters=100, random_state=r, n_init='auto').fit(X_scaled)
    optInertias.append(kmeans.inertia_)

opt_df = pd.DataFrame(optInertias)
print(opt_df)

print('mean: ' + str(np.mean(optInertias)))
print('std: ' + str(np.std(optInertias)))
print('rsd: ' + str(np.std(optInertias)/np.mean(optInertias)))


plt.figure(figsize=(6, 4))
plt.plot(clustersList, silhouettes, marker='o', color='green')
plt.title('Silhouette Score vs. Cluster Count')
plt.xlabel('Number of Clusters')
plt.ylabel('Average Silhouette Score')
plt.grid(True)
plt.tight_layout()
plt.show()