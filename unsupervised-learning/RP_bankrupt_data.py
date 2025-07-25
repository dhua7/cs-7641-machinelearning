import pandas as pd
from sklearn import random_projection
from sklearn.preprocessing import StandardScaler, OneHotEncoder
import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score

bankruptcyData = pd.read_csv('company_bankruptcy_data.csv')

X = bankruptcyData

#scale features
scale = StandardScaler()
X_scaled = scale.fit_transform(X)


rp = random_projection.GaussianRandomProjection(n_components=5)

X_scaled_rp = rp.fit_transform(X_scaled)

X_scaled_rp.shape

X_scaled_rp_df = pd.DataFrame(X_scaled_rp, columns=[f'RP{i+1}' for i in range(X_scaled_rp.shape[1])])
print(X_scaled_rp_df.head())

############################################################################################### Kmeans ##############################################################################################
bankrupt_results_kmeans = []
clustersList = [2,10,25,50,100,250,500]
inertias = []
silhouettes = []

for clusters in clustersList:
    kmeans_bankrupt = KMeans(n_clusters=clusters, random_state=38, n_init='auto').fit(X_scaled_rp)
    inertias.append(kmeans_bankrupt.inertia_)

    labels = kmeans_bankrupt.labels_

    # Cluster sizes
    unique, counts = np.unique(labels, return_counts=True)
    mean_size = np.mean(counts)
    min_size = np.min(counts)
    max_size = np.max(counts)

    if 1 < clusters < len(X_scaled_rp):
        score = silhouette_score(X_scaled_rp, labels)
    else:
        score = np.nan  # Not applicable

    silhouettes.append(score)
    bankrupt_results_kmeans.append({'n_clusters': clusters, 'inertia': kmeans_bankrupt.inertia_, 'silhouette_score':score, 'mean_cluster_size': mean_size,'min_cluster_size': min_size,'max_cluster_size': max_size})

bankrupt_results_kmeans_df = pd.DataFrame(bankrupt_results_kmeans)
#stage_results_df = pd.DataFrame(stage_results)
print(bankrupt_results_kmeans_df)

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
for r in range(20):  # try multiple seeds
    # KMeans
    kmeans = KMeans(n_clusters=80, random_state=r, n_init='auto').fit(X_scaled_rp)
    optInertias.append(kmeans.inertia_)

opt_df = pd.DataFrame(optInertias)
print(opt_df)

print('mean: ' + str(np.mean(optInertias)))
print('std: ' + str(np.std(optInertias)))
print('rsd: ' + str(np.std(optInertias)/np.mean(optInertias)))



############################################################################################### EM ##################################################################################################
bankrupt_results_EM = []
componentsList = [2,5,10,15,25,35]

aics = []
bics = []
for components in componentsList:
    EM_bankrupt = GaussianMixture(n_components=components, random_state=38).fit(X_scaled_rp)
    aics.append(EM_bankrupt.aic(X_scaled_rp))
    bics.append(EM_bankrupt.bic(X_scaled_rp))
    labels = EM_bankrupt.predict(X_scaled_rp)
    score = silhouette_score(X_scaled_rp, labels)
    bankrupt_results_EM.append({'n_components':components,
                         'aic':EM_bankrupt.aic(X_scaled_rp),
                         'bic':EM_bankrupt.bic(X_scaled_rp),
                         'silhouette_score':score})
    

bankrupt_results_EM_df = pd.DataFrame(bankrupt_results_EM)
#stage_results_df = pd.DataFrame(stage_results)
print(bankrupt_results_EM_df)

# Plot AIC and BIC
plt.figure(figsize=(8, 5))
plt.plot(componentsList, aics, label='AIC', marker='o')
plt.plot(componentsList, bics, label='BIC', marker='o')
plt.xlabel('Number of Components')
plt.ylabel('Score')
plt.title('GMM Model Selection: AIC vs BIC')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()


optaics = []
optbics = []

for r in range(20):  # try multiple seeds

    # GMM
    gmm = GaussianMixture(n_components=25, random_state=r).fit(X_scaled_rp)
    optaics.append(gmm.aic(X_scaled_rp))
    optbics.append(gmm.bic(X_scaled_rp))

opt_aic_df = pd.DataFrame(optaics)
opt_bic_df = pd.DataFrame(optbics)
print(opt_aic_df)
print(opt_bic_df)

print('mean aic: ' + str(np.mean(optaics)))
print('mean bic: ' + str(np.mean(optbics)))
print('std aic: ' + str(np.std(optaics)))
print('std bic: ' + str(np.std(optbics)))
print('rsd aic: ' + str(np.std(optaics)/np.mean(optaics)))
print('rsd bic: ' + str(np.std(optbics)/np.mean(optbics)))
    


