import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.metrics import classification_report
import matplotlib.pyplot as plt
from sklearn.model_selection import cross_validate
import umap
from sklearn.decomposition import PCA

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

'''
# Use UMAP to reduce to 2D for visualization
reducer = umap.UMAP(n_components=2, random_state=42)
X_2d = reducer.fit_transform(X_scaled)
'''

# Reduce to 2D for plotting before loop
pca = PCA(n_components=2)
X_2d = pca.fit_transform(X)

clustersList = [2,5,10,25,50,100,250]

risk_results = []
inertias = []

for clusters in clustersList:
    kmeans_cancer = KMeans(n_clusters=clusters, random_state=38, n_init='auto').fit(X)
    inertias.append(kmeans_cancer.inertia_)
    risk_results.append({clusters:kmeans_cancer.inertia_})
    
    # Plot the UMAP-transformed data colored by cluster assignment
    plt.figure(figsize=(6, 5))
    plt.scatter(X_2d[:, 0], X_2d[:, 1], c=kmeans_cancer.labels_, cmap='viridis', s=50)
    plt.title(f'KMeans with {clusters} Clusters')
    plt.xlabel('PCA Component 1')
    plt.ylabel('PCA Component 2')
    plt.colorbar(label='Cluster')
    plt.tight_layout()
    plt.show()

risk_results_df = pd.DataFrame(risk_results)
#stage_results_df = pd.DataFrame(stage_results)
print(risk_results_df)

#plot elbow curve
plt.figure(figsize=(6, 4))
plt.plot(clustersList, inertias, marker='o')
plt.title('Elbow Method: Inertia vs. Cluster Count')
plt.xlabel('Number of Clusters')
plt.ylabel('Total Within-Cluster SS (Inertia)')
plt.grid(True)
plt.tight_layout()
plt.show()