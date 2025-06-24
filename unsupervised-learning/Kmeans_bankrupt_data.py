import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import numpy as np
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

for clusters in clustersList:
    kmeans_bankrupt = KMeans(n_clusters=clusters, random_state=38, n_init='auto').fit(X_scaled)
    inertias.append(kmeans_bankrupt.inertia_)
    bankrupt_results.append({'n_clusters': clusters, 'inertia': kmeans_bankrupt.inertia_})
    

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
