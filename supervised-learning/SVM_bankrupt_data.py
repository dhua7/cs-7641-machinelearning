import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.svm import SVC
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

#loop through SVM parameters
kernels = ['linear','poly','rbf']
# Learning Curve: Varying Training Sizes
#train_sizes = [0.1, 0.3, 0.5, 0.7]
cVals = [0.1,0.2,0.5,0.75,1,5,10]
#C = 0.5
for kernel in kernels:
    for C in cVals:
    #for size in train_sizes:

        '''
        X_train_subset, y_train_subset = shuffle(X_train_scaled, y_bankrupt_train, random_state=38)

        subset_len = int(size * len(X_train_scaled))

        X_sub = X_train_subset[:subset_len]
        y_sub = y_train_subset[:subset_len]
        '''
        svm = SVC(kernel=kernel,C=C,gamma = 'scale')
        #svm.fit(X_train_scaled,y_bankrupt_train)
        #y_bankrupt_pred = svm.predict(X_Test_scaled)
        #bankrupt_report = classification_report(y_bankrupt_test, y_bankrupt_pred,output_dict=True)
        '''
        scores = cross_validate(svm,
                            X_sub,
                            y_sub,
                            cv=5,
                            scoring = ['precision_macro','recall_macro','f1_macro','accuracy'],
                            return_train_score=True
                            )
        bankrupt_results.append({'Kernel':kernel,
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
                                y_bankrupt_train,
                                cv=5,
                                scoring = ['precision_macro','recall_macro','f1_macro','accuracy'],
                                return_train_score=True
                                )
        '''
        bankrupt_results.append({'Kernel':kernel,
                            'C':C,
                            'precision':bankrupt_report['macro avg']['precision'],
                            'recall':bankrupt_report['macro avg']['recall'],
                            'f1':bankrupt_report['macro avg']['f1-score'],
                            'precision_weighted':bankrupt_report['weighted avg']['precision'],
                            'recall_weighted':bankrupt_report['weighted avg']['recall'],
                            'f1_weighted':bankrupt_report['weighted avg']['f1-score'],
                            'accuracy':bankrupt_report['accuracy']})
        '''
        bankrupt_results.append({'Kernel':kernel,
                            'C':C,
                            'precisionTest': scores['test_precision_macro'].mean(),
                            'recallTest': scores['test_recall_macro'].mean(),
                            'f1Test': scores['test_f1_macro'].mean(),
                            'accuracyTest': scores['test_accuracy'].mean(),
                            'precisionTrain': scores['train_precision_macro'].mean(),
                            'recallTrain': scores['train_recall_macro'].mean(),
                            'f1Train': scores['train_f1_macro'].mean(),
                            'accuracyTrain': scores['train_accuracy'].mean()})
        

bankrupt_results_df = pd.DataFrame(bankrupt_results)
#stage_results_df = pd.DataFrame(stage_results)
print(bankrupt_results_df)
#print(stage_results_df)

plt.figure(figsize=(10, 5))
for kernel in kernels:
    subset = bankrupt_results_df[bankrupt_results_df['Kernel'] == kernel]
    x_vals = subset['C']
    
    plt.plot(x_vals, subset['f1Train'], linestyle='--', marker='o', label=f'{kernel} - train')
    plt.plot(x_vals, subset['f1Test'], linestyle='-', marker='s', label=f'{kernel} - test')


plt.xlabel("Training Set Size")
plt.ylabel("f1_macro")
plt.title("Bankruptcy Data: SVM f1_macro by Kernel & C value")
plt.legend()
plt.grid(True)
plt.show()