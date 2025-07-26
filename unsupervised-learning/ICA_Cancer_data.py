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
import time
from sklearn.metrics import silhouette_score

#insert data from cancer data set
cancerData = pd.read_csv('global_cancer_patients_2015_2024.csv')

#add column of risk for binary classification 1:high severity 0:low severity
cancerData['risk'] = cancerData['Target_Severity_Score'].apply(lambda x: 1 if x > 4.5 else 0)

Y_CancerSurvival = cancerData['risk']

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
X = X.drop(columns = ['risk'])
print(X.head())

X.columns = X.columns.astype(str)
# ICA: choose number of components (≤ number of features)
n_components = min(X.shape[1], 5)  
ica = FastICA(n_components=n_components, random_state=38, max_iter=1000)
X_ica = ica.fit_transform(X)

# Create DataFrame of independent components
X_ica_df = pd.DataFrame(X_ica, columns=[f'IC{i+1}' for i in range(X_ica.shape[1])])
print(X_ica_df.head())

'''
# Plot variance (technically, ICA doesn’t rank components by variance like PCA)
plt.figure(figsize=(8, 5))
plt.plot(np.var(X_ica, axis=0), marker='o')
plt.xlabel('Independent Component')
plt.ylabel('Variance')
plt.title('Variance of Independent Components (ICA)')
plt.grid(True)
plt.tight_layout()
plt.show()
'''
'''
############################################################################################### Kmeans ##############################################################################################

risk_results_kmeans = []
clustersList = [2,10,25,50,100,250]
inertias = []
silhouettes = []

for clusters in clustersList:
    kmeans_cancer = KMeans(n_clusters=clusters, random_state=38, n_init='auto').fit(X_ica)
    inertias.append(kmeans_cancer.inertia_)

    labels = kmeans_cancer.labels_

    # Cluster sizes
    unique, counts = np.unique(labels, return_counts=True)
    mean_size = np.mean(counts)
    min_size = np.min(counts)
    max_size = np.max(counts)

    if 1 < clusters < len(X_ica):
        score = silhouette_score(X_ica, labels)
    else:
        score = np.nan  # Not applicable

    silhouettes.append(score)
    risk_results_kmeans.append({'n_clusters': clusters, 'inertia': kmeans_cancer.inertia_, 'silhouette_score':score, 'mean_cluster_size': mean_size,'min_cluster_size': min_size,'max_cluster_size': max_size})

risk_results_kmeans_df = pd.DataFrame(risk_results_kmeans)
#stage_results_df = pd.DataFrame(stage_results)
print(risk_results_kmeans_df)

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
    kmeans = KMeans(n_clusters=25, random_state=r, n_init='auto').fit(X_ica)
    optInertias.append(kmeans.inertia_)

opt_df = pd.DataFrame(optInertias)
print(opt_df)

print('mean: ' + str(np.mean(optInertias)))
print('std: ' + str(np.std(optInertias)))
print('rsd: ' + str(np.std(optInertias)/np.mean(optInertias)))


############################################################################################### EM ##################################################################################################

risk_results_EM = []
componentsList = [2,10,25,50,100]

aics = []
bics = []
for components in componentsList:
    EM_cancer = GaussianMixture(n_components=components, random_state=38).fit(X_ica)
    aics.append(EM_cancer.aic(X_ica))
    bics.append(EM_cancer.bic(X_ica))
    labels = EM_cancer.predict(X_ica)

    score = silhouette_score(X_ica, labels)
    risk_results_EM.append({'n_components':components,
                         'aic':EM_cancer.aic(X_ica),
                         'bic':EM_cancer.bic(X_ica),
                         'silhouette_score':score})
    

risk_results_EM_df = pd.DataFrame(risk_results_EM)
#stage_results_df = pd.DataFrame(stage_results)
print(risk_results_EM_df)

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

for r in range(10):  # try multiple seeds

    # GMM
    gmm = GaussianMixture(n_components=75, random_state=r).fit(X_ica)
    optaics.append(gmm.aic(X_ica))
    optbics.append(gmm.bic(X_ica))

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
    

'''
############################################################################################### NN ################################################################################################## 

X_NN = X.drop(columns = ['Target_Severity_Score'])

X_NN_ica = ica.fit_transform(X_NN)

#Split data
X_train, X_Test, y_risk_train, y_risk_test = train_test_split(X_NN_ica,Y_CancerSurvival,test_size=0.3,random_state=38)
#_, _, y_stage_train, y_stage_test = train_test_split(X,Y_CancerStage,test_size=0.2,random_state=38)

#test with multiple neighbors
#scale features
scale = StandardScaler()
X_train_scaled = scale.fit_transform(X_train)
X_Test_scaled = scale.fit_transform(X_Test)

start_nn = time.time()
risk_NN_results = []

#loop over NN parameters, activation and number of layers
activations = ['relu', 'logistic']
hidden_layers = [(2,), (5,),(7,), (10,),(15,),(25,), (50,)]

for activation in activations:
    for layers in hidden_layers:
        nn_risk = MLPClassifier(solver='adam',hidden_layer_sizes=layers,activation=activation,max_iter=500,random_state=38)
        #nn_risk.fit(X_train_scaled,y_risk_train)
        #y_risk_pred = nn_risk.predict(X_Test_scaled)
        #risk_report = classification_report(y_risk_test,y_risk_pred,output_dict=True)

        scores = cross_validate(nn_risk,
                                X_train_scaled,
                                y_risk_train,
                                cv=5,
                                scoring = ['precision_macro','recall_macro','f1_macro','accuracy'],
                                return_train_score=True
                                )

        risk_NN_results.append({'activation':activation,
                            'hiddenLayer':layers,
                            'precisionTest': scores['test_precision_macro'].mean(),
                            'recallTest': scores['test_recall_macro'].mean(),
                            'f1Test': scores['test_f1_macro'].mean(),
                            'accuracyTest': scores['test_accuracy'].mean(),
                            'precisionTrain': scores['train_precision_macro'].mean(),
                            'recallTrain': scores['train_recall_macro'].mean(),
                            'f1Train': scores['train_f1_macro'].mean(),
                            'accuracyTrain': scores['train_accuracy'].mean()})
        
end_nn = time.time()
print(f"ICA + NN training (cross-validation) time: {end_nn - start_nn:.4f} seconds")

risk_NN_results_df = pd.DataFrame(risk_NN_results)

print(risk_NN_results_df)

#create visualizations to see progress in accuracy
for activation in activations:
    subset = risk_NN_results_df[risk_NN_results_df['activation'] == activation]
    x_vals = [h[0] for h in subset['hiddenLayer']]
    
    plt.plot(x_vals, subset['accuracyTrain'], linestyle='--', marker='o', label=f'{activation} - train')
    plt.plot(x_vals, subset['accuracyTest'], linestyle='-', marker='s', label=f'{activation} - test')

plt.title("Cancer Data: NN Accuracy by Hidden Layer Size")
plt.xlabel("Hidden Layer Size")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)
plt.show()

######################## loss curve ######################################

nn_loss = MLPClassifier(
    solver='adam',
    hidden_layer_sizes=(100,),
    activation='relu',
    max_iter=1000,
    random_state=38
)

nn_loss.fit(X_train_scaled, y_risk_train)

plt.figure(figsize=(8, 5))
plt.plot(nn_loss.loss_curve_, marker='o')
plt.title("Loss Curve: Full Training Loss vs Iterations")
plt.xlabel("Iteration")
plt.ylabel("Loss")
plt.grid(True)
plt.show()