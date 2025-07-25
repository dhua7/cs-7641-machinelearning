import pandas as pd
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler, OneHotEncoder
import matplotlib.pyplot as plt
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

componentsList = [2,5,10,25,50,100]

risk_results = []
aics = []
bics = []
silhouettes = []
for components in componentsList:
    EM_cancer = GaussianMixture(n_components=components, random_state=38).fit(X)
    aics.append(EM_cancer.aic(X))
    bics.append(EM_cancer.bic(X))
    labels = EM_cancer.predict(X)

    score = silhouette_score(X, labels)
    silhouettes.append(score)
    risk_results.append({'n_components':components,
                         'aic':EM_cancer.aic(X),
                         'bic':EM_cancer.bic(X),
                         'silhouette_score':score})
    

risk_results_df = pd.DataFrame(risk_results)
#stage_results_df = pd.DataFrame(stage_results)
print(risk_results_df)

# Plot AIC and BIC
plt.figure(figsize=(8, 5))
plt.plot(componentsList, aics, label='AIC', marker='o')
plt.plot(componentsList, bics, label='BIC', marker='o')
plt.xlabel('Number of Components')
plt.ylabel('Score')
plt.title('EM Model: AIC vs BIC')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()


optaics = []
optbics = []

for r in range(10):  # try multiple seeds

    # GMM
    gmm = GaussianMixture(n_components=25, random_state=r).fit(X)
    optaics.append(gmm.aic(X))
    optbics.append(gmm.bic(X))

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
    
