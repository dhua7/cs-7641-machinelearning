import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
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
#stage_results = []
klist = [1,2,5,10,20,50,100]

for k in klist:
    knn_type = KNeighborsClassifier(n_neighbors=k)
    knn_type.fit(X_train_scaled, y_type_train)
    y_type_pred = knn_type.predict(X_Test_scaled)

    type_report = classification_report(y_type_test, y_type_pred, output_dict=True)

    type_results.append({'k':k,
                         'precision':type_report['macro avg']['precision'],
                         'recall':type_report['macro avg']['recall'],
                         'f1':type_report['macro avg']['f1-score'],
                         'precision_weighted':type_report['weighted avg']['precision'],
                         'recall_weighted':type_report['weighted avg']['recall'],
                         'f1_weighted':type_report['weighted avg']['f1-score'],
                         'accuracy':type_report['accuracy']})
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
type_results_df = pd.DataFrame(type_results)
#stage_results_df = pd.DataFrame(stage_results)
print(type_results_df)
#print(stage_results_df)
#commenting out below, for testing only one neighbor value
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