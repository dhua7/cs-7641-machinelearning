import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.svm import SVC
from sklearn.metrics import classification_report

#insert data from cancer data set
cancerData = pd.read_csv('global_cancer_patients_2015_2024.csv')


#encode categorical data
encoded = {}
for col in ['Gender','Country_Region','Cancer_Type','Cancer_Stage']:
    e = LabelEncoder()
    cancerData[col] = e.fit_transform(cancerData[col])
    encoded[col] = e

#extracting features from data
#and dropping patient id as that will not help in predicting
X = cancerData.drop(columns = ['Patient_ID','Cancer_Type'])
#X = cancerData.drop(columns = ['Patient_ID','Cancer_Type','Cancer_Stage'])
print(X.head())

#extracting Targets from data
Y_CancerType = cancerData['Cancer_Type']
#Y_CancerStage = cancerData['Cancer_Stage']

#Split data
X_train, X_Test, y_type_train, y_type_test = train_test_split(X,Y_CancerType,test_size=0.2,random_state=38)
#_, _, y_stage_train, y_stage_test = train_test_split(X,Y_CancerStage,test_size=0.2,random_state=38)

#test with multiple neighbors
#scale features
scale = StandardScaler()
X_train_scaled = scale.fit_transform(X_train)
X_Test_scaled = scale.fit_transform(X_Test)

type_results = []

#loop through SVM parameters
kernels = ['linear','poly','rbf']
cVals = [0.1,1,10]
for kernel in kernels:
    for C in cVals:
        svm = SVC(kernel=kernel,C=C,gamma = 'scale')
        svm.fit(X_train_scaled,y_type_train)
        y_type_pred = svm.predict(X_Test_scaled)
        type_report = classification_report(y_type_test, y_type_pred,output_dict=True)

        type_results.append({'C':C,
                            'precision':type_report['macro avg']['precision'],
                            'recall':type_report['macro avg']['recall'],
                            'f1':type_report['macro avg']['f1-score'],
                            'precision_weighted':type_report['weighted avg']['precision'],
                            'recall_weighted':type_report['weighted avg']['recall'],
                            'f1_weighted':type_report['weighted avg']['f1-score'],
                            'accuracy':type_report['accuracy']})
    
type_results_df = pd.DataFrame(type_results)
#stage_results_df = pd.DataFrame(stage_results)
print(type_results_df)
#print(stage_results_df)