import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.svm import SVC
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

#loop through SVM parameters
#kernels = ['linear','poly','rbf']
kernels = ['linear','poly']
# Learning Curve: Varying Training Sizes
train_sizes = [0.1, 0.3, 0.5, 0.7]
#cVals = [0.1,1,10,100,1000,10000,100000]
C = 10000
for kernel in kernels:
    #for C in cVals:
    for size in train_sizes:
        X_train_subset, y_train_subset = shuffle(X_train_scaled, y_risk_train, random_state=38)
        subset_len = int(size * len(X_train_scaled))

        X_sub = X_train_subset[:subset_len]
        y_sub = y_train_subset[:subset_len]
        svm = SVC(kernel=kernel,C=C,gamma = 'scale')
        #svm.fit(X_train_scaled,y_risk_train)
        #y_risk_pred = svm.predict(X_Test_scaled)
        #risk_report = classification_report(y_risk_test, y_risk_pred,output_dict=True)
        scores = cross_validate(svm,
                            X_sub,
                            y_sub,
                            cv=5,
                            scoring = ['precision_macro','recall_macro','f1_macro','accuracy'],
                            return_train_score=True
                            )
        risk_results.append({'Kernel':kernel,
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
        #Cross Validation
        scores = cross_validate(svm,
                                X_train_scaled,
                                y_risk_train,
                                cv=5,
                                scoring = ['precision_macro','recall_macro','f1_macro','accuracy'],
                                return_train_score=True
                                )
        
        risk_results.append({'Kernel':kernel,
                            'C':C,
                            'precision':risk_report['macro avg']['precision'],
                            'recall':risk_report['macro avg']['recall'],
                            'f1':risk_report['macro avg']['f1-score'],
                            'precision_weighted':risk_report['weighted avg']['precision'],
                            'recall_weighted':risk_report['weighted avg']['recall'],
                            'f1_weighted':risk_report['weighted avg']['f1-score'],
                            'accuracy':risk_report['accuracy']})
        
        risk_results.append({'Kernel':kernel,
                            'C':C,
                            'precisionTest': scores['test_precision_macro'].mean(),
                            'recallTest': scores['test_recall_macro'].mean(),
                            'f1Test': scores['test_f1_macro'].mean(),
                            'accuracyTest': scores['test_accuracy'].mean(),
                            'precisionTrain': scores['train_precision_macro'].mean(),
                            'recallTrain': scores['train_recall_macro'].mean(),
                            'f1Train': scores['train_f1_macro'].mean(),
                            'accuracyTrain': scores['train_accuracy'].mean()})
        '''
risk_results_df = pd.DataFrame(risk_results)
#stage_results_df = pd.DataFrame(stage_results)
print(risk_results_df)
#print(stage_results_df)

plt.figure(figsize=(10, 5))
for kernel in kernels:
    subset = risk_results_df[risk_results_df['Kernel'] == kernel]
    x_vals = subset['trainSize']
    
    plt.plot(x_vals, subset['accuracyTrain'], linestyle='--', marker='o', label=f'{kernel} - train')
    plt.plot(x_vals, subset['accuracyTest'], linestyle='-', marker='s', label=f'{kernel} - test')

plt.xlabel("Training Set Size")
plt.ylabel("Accuracy")
plt.title("Cancer Data: SVM Accuracy by Kernel & Training Set Size")
plt.legend()
plt.grid(True)
plt.show()