import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.metrics import classification_report
import matplotlib.pyplot as plt
from sklearn.model_selection import cross_validate
import umap
from sklearn.decomposition import PCA
import numpy as np
from sklearn.metrics import silhouette_score

#insert data from cancer data set
cancerData = pd.read_csv('global_cancer_patients_2015_2024.csv')

'''
#encode categorical data
encoded = {}
for col in ['Gender','Country_Region','Cancer_Type','Cancer_Stage']:
    e = LabelEncoder()
    cancerData[col] = e.fit_transform(cancerData[col])
    encoded[col] = e
'''

categorical_cols = ['Gender','Cancer_Type','Cancer_Stage']
cancerData_num = cancerData.drop(columns=categorical_cols + ['Patient_ID', 'Country_Region', 'Year'])
cancerData_cat = cancerData[categorical_cols]

#one hot encode
encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
cancerData_cat_encoded = encoder.fit_transform(cancerData_cat)
cancerData_cat_encoded_df = pd.DataFrame(cancerData_cat_encoded)

#scale numerical data
scale = StandardScaler()
cancerData_num_scaled = scale.fit_transform(cancerData_num)

X = pd.concat([pd.DataFrame(cancerData_num_scaled, columns=cancerData_num.columns).reset_index(drop=True),cancerData_cat_encoded_df.reset_index(drop=True)], axis=1)
#X = cancerData.drop(columns = ['Patient_ID','Cancer_Type','Cancer_Stage'])
print(X.head())

X.columns = X.columns.astype(str)


clustersList = [2,5,10,25,50,100,150,200,500,750]

risk_results = []
inertias = []
silhouettes = []

for clusters in clustersList:
    kmeans_cancer = KMeans(n_clusters=clusters, random_state=23, n_init='auto').fit(X)
    labels = kmeans_cancer.labels_

    # Cluster sizes
    unique, counts = np.unique(labels, return_counts=True)
    mean_size = np.mean(counts)
    min_size = np.min(counts)
    max_size = np.max(counts)

    if 1 < clusters < len(X):
        score = silhouette_score(X, labels)
    else:
        score = np.nan  # Not applicable

    inertias.append(kmeans_cancer.inertia_)
    silhouettes.append(score)
    risk_results.append({'n_clusters': clusters, 'inertia': kmeans_cancer.inertia_, 'silhouette_score':score, 'mean_cluster_size': mean_size,'min_cluster_size': min_size,'max_cluster_size': max_size})
    
risk_results_df = pd.DataFrame(risk_results)
print(risk_results_df)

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
    kmeans = KMeans(n_clusters=150, random_state=r, n_init='auto').fit(X)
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