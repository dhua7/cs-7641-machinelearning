import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.decomposition import FastICA
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import train_test_split
from sklearn.model_selection import cross_validate
from sklearn.neural_network import MLPClassifier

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
encoder = OneHotEncoder(handle_unknown='ignore',sparse_output=False)
cancerData_cat_encoded = encoder.fit_transform(cancerData_cat)
cancerData_cat_encoded_df = pd.DataFrame(cancerData_cat_encoded)

#scale numerical data
scale = StandardScaler()
cancerData_num_scaled = scale.fit_transform(cancerData_num)

X = pd.concat([pd.DataFrame(cancerData_num_scaled, columns=cancerData_num.columns).reset_index(drop=True),cancerData_cat_encoded_df.reset_index(drop=True)], axis=1)
#X = cancerData.drop(columns = ['Patient_ID','Cancer_Type','Cancer_Stage'])
print(X.head())

X.columns = X.columns.astype(str)
# ICA: choose number of components (≤ number of features)
n_components = min(X.shape[1], 25)  
ica = FastICA(n_components=n_components, random_state=38, max_iter=1000)
X_ica = ica.fit_transform(X)

# Create DataFrame of independent components
X_ica_df = pd.DataFrame(X_ica, columns=[f'IC{i+1}' for i in range(X_ica.shape[1])])
print(X_ica_df.head())

# Plot variance (technically, ICA doesn’t rank components by variance like PCA)
plt.figure(figsize=(8, 5))
plt.plot(np.var(X_ica, axis=0), marker='o')
plt.xlabel('Independent Component')
plt.ylabel('Variance')
plt.title('Variance of Independent Components (ICA)')
plt.grid(True)
plt.tight_layout()
plt.show()