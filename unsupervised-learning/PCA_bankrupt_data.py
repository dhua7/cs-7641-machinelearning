import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score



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

print(pca_table.head(10))  

# Plot explained variance
plt.figure(figsize=(8, 5))
plt.plot(np.cumsum(pca.explained_variance_ratio_), marker='o')
plt.xlabel('Number of Components')
plt.ylabel('Cumulative Explained Variance')
plt.title('PCA: Explained Variance vs. Components')
plt.grid(True)
plt.tight_layout()
plt.show()

pca = PCA(n_components=35)
X_pca = pca.fit_transform(X_scaled)
print(X_pca.shape)
print(X_pca[:5])  # Show first 5 rows
X_pca_df = pd.DataFrame(X_pca, columns=[f'PC{i+1}' for i in range(X_pca.shape[1])])
print(X_pca_df)


############################################################################################### Kmeans ##############################################################################################
bankrupt_results_kmeans = []
clustersList = [2,10,25,50,100,250,500]
inertias = []
silhouettes = []

for clusters in clustersList:
    kmeans_bankrupt = KMeans(n_clusters=clusters, random_state=38, n_init='auto').fit(X_pca)
    inertias.append(kmeans_bankrupt.inertia_)
    labels = kmeans_bankrupt.labels_

    # Cluster sizes
    unique, counts = np.unique(labels, return_counts=True)
    mean_size = np.mean(counts)
    min_size = np.min(counts)
    max_size = np.max(counts)

    if 1 < clusters < len(X_pca):
        score = silhouette_score(X_pca, labels)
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
    kmeans = KMeans(n_clusters=100, random_state=r, n_init='auto').fit(X_pca)
    optInertias.append(kmeans.inertia_)

opt_df = pd.DataFrame(optInertias)
print(opt_df)

print('mean: ' + str(np.mean(optInertias)))
print('std: ' + str(np.std(optInertias)))
print('rsd: ' + str(np.std(optInertias)/np.mean(optInertias)))




############################################################################################### EM ##################################################################################################
bankrupt_results_EM = []
componentsList = [2,3,5,10,15,25,50]

aics = []
bics = []
for components in componentsList:
    EM_bankrupt = GaussianMixture(n_components=components, random_state=38).fit(X_pca)
    aics.append(EM_bankrupt.aic(X_pca))
    bics.append(EM_bankrupt.bic(X_pca))
    labels = EM_bankrupt.predict(X_pca)

    score = silhouette_score(X_pca, labels)
    bankrupt_results_EM.append({'n_components':components,
                         'aic':EM_bankrupt.aic(X_pca),
                         'bic':EM_bankrupt.bic(X_pca),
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
    gmm = GaussianMixture(n_components=25, random_state=r).fit(X_pca)
    optaics.append(gmm.aic(X_pca))
    optbics.append(gmm.bic(X_pca))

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


