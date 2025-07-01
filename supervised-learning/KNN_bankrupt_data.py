import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import classification_report
import matplotlib.pyplot as plt
from sklearn.model_selection import cross_validate
from sklearn.utils import shuffle

#insert data from cancer data set
bankruptcyData = pd.read_csv('company_bankruptcy_data.csv')

#extracting features from data
X = bankruptcyData.drop(columns = ['Bankrupt?'])
print(X.head())

#extracting Targets from data
Y_bankrupt = bankruptcyData['Bankrupt?']

#Split data
X_train, X_Test, y_bankrupt_train, y_bankrupt_test = train_test_split(X,Y_bankrupt,test_size=0.3,random_state=38)
#_, _, y_stage_train, y_stage_test = train_test_split(X,Y_CancerStage,test_size=0.2,random_state=38)

#test with multiple neighbors
#scale features
scale = StandardScaler()
X_train_scaled = scale.fit_transform(X_train)
X_Test_scaled = scale.fit_transform(X_Test)

bankrupt_results = []
#stage_results = []
#klist = [1,2,5,10,20,50,100]
k = 2
# Learning Curve: Varying Training Sizes
train_sizes = [0.1, 0.3, 0.5, 0.7]
#for k in klist:
for size in train_sizes:
    knn_bankrupt = KNeighborsClassifier(n_neighbors=k)
    #knn_bankrupt.fit(X_train_scaled, y_bankrupt_train)
    #y_bankrupt_pred = knn_bankrupt.predict(X_Test_scaled)
    #bankrupt_report = classification_report(y_bankrupt_test, y_bankrupt_pred, output_dict=True)

    X_train_subset, y_train_subset = shuffle(X_train_scaled, y_bankrupt_train, random_state=38)

    subset_len = int(size * len(X_train_scaled))

    X_sub = X_train_subset[:subset_len]
    y_sub = y_train_subset[:subset_len]

    scores = cross_validate(knn_bankrupt,
                            X_sub,
                            y_sub,
                            cv=5,
                            scoring = ['precision_macro','recall_macro','f1_macro','accuracy'],
                            return_train_score=True
                            )
    bankrupt_results.append({'k':k,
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
    scores = cross_validate(knn_bankrupt,
                            X_train_scaled,
                            y_bankrupt_train,
                            cv=5,
                            scoring = ['precision_macro','recall_macro','f1_macro','accuracy'],
                            return_train_score=True
                            )

    bankrupt_results.append({'k':k,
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
bankrupt_results_df = pd.DataFrame(bankrupt_results)
#stage_results_df = pd.DataFrame(stage_results)
print(bankrupt_results_df)
#print(stage_results_df)
#commenting out below, for testing only one neighbor value

plt.figure(figsize=(10, 6))
#plt.plot(bankrupt_results_df["k"], bankrupt_results_df["accuracyTest"], label="Test Accuracy", marker='o')
#plt.plot(bankrupt_results_df["k"], bankrupt_results_df["accuracyTrain"], label="Train Accuracy", marker='s', linestyle='--')
plt.plot(bankrupt_results_df["trainSize"], bankrupt_results_df["accuracyTest"], label="Test Accuracy", marker='o')
plt.plot(bankrupt_results_df["trainSize"], bankrupt_results_df["accuracyTrain"], label="Train Accuracy", marker='s', linestyle='--')
#plt.xlabel("Number of Neighbors (k)")
plt.xlabel("Training Set Size")
plt.ylabel("Score")
plt.title("Bankruptcy Data: KNN Performance vs. Training Set Size")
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

