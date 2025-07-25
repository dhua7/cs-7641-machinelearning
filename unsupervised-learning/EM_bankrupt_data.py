import pandas as pd
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler, OneHotEncoder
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
componentsList = [2,3,5,10,15]

aics = []
bics = []
silhouettes = []
for components in componentsList:
    EM_bankrupt = GaussianMixture(n_components=components, random_state=38).fit(X_scaled)
    aics.append(EM_bankrupt.aic(X_scaled))
    bics.append(EM_bankrupt.bic(X_scaled))
    labels = EM_bankrupt.predict(X)
    score = silhouette_score(X, labels)
    silhouettes.append(score)

    bankrupt_results.append({'n_components':components,
                         'aic':EM_bankrupt.aic(X_scaled),
                         'bic':EM_bankrupt.bic(X_scaled),
                         'silhouette_score':score})
    

bankrupt_results_df = pd.DataFrame(bankrupt_results)
#stage_results_df = pd.DataFrame(stage_results)
print(bankrupt_results_df)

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
    gmm = GaussianMixture(n_components=10, random_state=r).fit(X_scaled)
    optaics.append(gmm.aic(X_scaled))
    optbics.append(gmm.bic(X_scaled))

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
    
