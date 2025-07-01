import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import classification_report
import matplotlib.pyplot as plt
from sklearn.model_selection import cross_validate
from sklearn.utils import shuffle

#insert data from cancer data set
cancerData = pd.read_csv('global_cancer_patients_2015_2024.csv')

#add column of risk for binary classification 1:high severity 0:low severity
cancerData['risk'] = cancerData['Target_Severity_Score'].apply(lambda x: 1 if x > 4.5 else 0)


#encode categorical data
encoded = {}
for col in ['Gender','Country_Region','Cancer_Type','Cancer_Stage']:
    e = LabelEncoder()
    cancerData[col] = e.fit_transform(cancerData[col])
    encoded[col] = e

#extracting features from data
#and dropping patient id as that will not help in predicting
X = cancerData.drop(columns = ['Patient_ID','Cancer_Type','Target_Severity_Score','risk'])
#X = cancerData.drop(columns = ['Patient_ID','Cancer_Type','Cancer_Stage'])
print(X.head())

#extracting Targets from data
#Y_CancerType = cancerData['Cancer_Type']
#Y_CancerStage = cancerData['Cancer_Stage']
Y_CancerSurvival = cancerData['risk']

#Split data
X_train, X_Test, y_risk_train, y_risk_test = train_test_split(X,Y_CancerSurvival,test_size=0.3,random_state=38)
#_, _, y_stage_train, y_stage_test = train_test_split(X,Y_CancerStage,test_size=0.2,random_state=38)

#test with multiple neighbors
#scale features
scale = StandardScaler()
X_train_scaled = scale.fit_transform(X_train)
X_Test_scaled = scale.fit_transform(X_Test)

risk_results = []
#stage_results = []
#klist = [1,2,5,10,20,50,100,150,200]
k = 50
# Learning Curve: Varying Training Sizes
train_sizes = [0.1, 0.3, 0.5, 0.7]

#for k in klist:
for size in train_sizes:
    knn_risk = KNeighborsClassifier(n_neighbors=k)
    #knn_risk.fit(X_train_scaled, y_risk_train)
    #y_risk_pred = knn_risk.predict(X_Test_scaled)
    #risk_report = classification_report(y_risk_test, y_risk_pred, output_dict=True)

    X_train_subset, y_train_subset = shuffle(X_train_scaled, y_risk_train, random_state=38)

    subset_len = int(size * len(X_train_scaled))

    X_sub = X_train_subset[:subset_len]
    y_sub = y_train_subset[:subset_len]

    scores = cross_validate(knn_risk,
                            X_sub,
                            y_sub,
                            cv=5,
                            scoring = ['precision_macro','recall_macro','f1_macro','accuracy'],
                            return_train_score=True
                            )
    risk_results.append({'k':k,
                         'trainSize': size,
                         'precisionTest': scores['test_precision_macro'].mean(),
                         'recallTest': scores['test_recall_macro'].mean(),
                         'f1Test': scores['test_f1_macro'].mean(),
                         'accuracyTest': scores['test_accuracy'].mean(),
                         'precisionTrain': scores['train_precision_macro'].mean(),
                         'recallTrain': scores['train_recall_macro'].mean(),
                         'f1Train': scores['train_f1_macro'].mean(),
                         'accuracyTrain': scores['train_accuracy'].mean()})
    
    '''
    scores = cross_validate(knn_risk,
                            X_train_scaled,
                            y_risk_train,
                            cv=5,
                            scoring = ['precision_macro','recall_macro','f1_macro','accuracy'],
                            return_train_score=True
                            )

    risk_results.append({'k':k,
                            'precisionTest': scores['test_precision_macro'].mean(),
                            'recallTest': scores['test_recall_macro'].mean(),
                            'f1Test': scores['test_f1_macro'].mean(),
                            'accuracyTest': scores['test_accuracy'].mean(),
                            'precisionTrain': scores['train_precision_macro'].mean(),
                            'recallTrain': scores['train_recall_macro'].mean(),
                            'f1Train': scores['train_f1_macro'].mean(),
                            'accuracyTrain': scores['train_accuracy'].mean()})
    '''
    '''
    knn_stage = KNeighborsClassifier(n_neighbors=k)
    knn_stage.fit(X_train_scaled, y_stage_train)
    y_stage_pred = knn_stage.predict(X_Test_scaled)

    stage_report = classification_report(y_stage_test, y_stage_pred, output_dict=True)

    stage_results.append({'k':k,
                         'precision':stage_report['macro avg']['precision'],
                         'recall':stage_report['macro avg']['recall'],
                         'f1':stage_report['macro avg']['f1-score'],
                         'precision_weighted':stage_report['weighted avg']['precision'],
                         'recall_weighted':stage_report['weighted avg']['recall'],
                         'f1_weighted':stage_report['weighted avg']['f1-score'],
                         'accuracy':stage_report['accuracy']})

    '''
risk_results_df = pd.DataFrame(risk_results)
#stage_results_df = pd.DataFrame(stage_results)
print(risk_results_df)
#print(stage_results_df)
#commenting out below, for testing only one neighbor value

plt.figure(figsize=(10, 6))
#plt.plot(risk_results_df["k"], risk_results_df["accuracyTest"], label="Test Accuracy", marker='o')
#plt.plot(risk_results_df["k"], risk_results_df["accuracyTrain"], label="Train Accuracy", marker='s', linestyle='--')
plt.plot(risk_results_df["trainSize"], risk_results_df["accuracyTest"], label="Test Accuracy", marker='o')
plt.plot(risk_results_df["trainSize"], risk_results_df["accuracyTrain"], label="Train Accuracy", marker='s', linestyle='--')
#plt.xlabel("Number of Neighbors (k)")
plt.xlabel("Training Set Size")
plt.ylabel("Score")
plt.title("Cancer Data: KNN Performance vs. Training Set Size")
plt.legend()
plt.grid(True)
plt.show()
'''
knn_type = Pipeline([('scaler', StandardScaler()),('knn', KNeighborsClassifier(n_neighbors=3))])
knn_type.fit(X_train, y_type_train)

knn_stage = Pipeline([('scaler', StandardScaler()),('knn', KNeighborsClassifier(n_neighbors=3))])
knn_stage.fit(X_train, y_stage_train)

#evaluate models
y_type_pred = knn_stage.predict(X_Test)
y_stage_pred = knn_stage.predict(X_Test)

print("Cancer Type Prediction Report:")
print(classification_report(y_type_test, y_type_pred))

print("Cancer Stage Prediction Report:")
print(classification_report(y_stage_test, y_stage_pred))
'''

