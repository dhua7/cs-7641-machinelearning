import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
from sklearn.neural_network import MLPClassifier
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
'''

#insert data from cancer data set
cancerData = pd.read_csv('global_cancer_patients_2015_2024.csv')


#add column of risk for binary classification 1:high severity 0:low severity
cancerData['risk'] = cancerData['Target_Severity_Score'].apply(lambda x: 1 if x > 4.5 else 0)

categorical_cols = ['Gender','Cancer_Type','Cancer_Stage']
cancerData_num = cancerData.drop(columns=categorical_cols + ['Patient_ID', 'Country_Region', 'Year'])
cancerData_cat = cancerData[categorical_cols]

#one hot encode
encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
cancerData_cat_encoded = encoder.fit_transform(cancerData_cat)
cancerData_cat_encoded_df = pd.DataFrame(cancerData_cat_encoded)

#scale numerical data
scale = StandardScaler()
cancerData_num_scaled = scale.fit_transform(cancerData_num)

X = pd.concat([pd.DataFrame(cancerData_num_scaled, columns=cancerData_num.columns).reset_index(drop=True),cancerData_cat_encoded_df.reset_index(drop=True)], axis=1)
'''
X = cancerData.drop(columns = ['Patient_ID','Cancer_Type','Cancer_Stage'])

X.columns = X.columns.astype(str)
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

# Learning Curve: Varying Training Sizes
train_sizes = [0.1, 0.3, 0.5, 0.7]

#test with multiple neighbors
#scale features
scale = StandardScaler()
X_train_scaled = scale.fit_transform(X_train)
X_Test_scaled = scale.fit_transform(X_Test)

risk_results = []

#loop over NN parameters, activation and number of layers
activations = ['relu', 'logistic']
#hidden_layers = [(2,), (5,),(7,), (10,),(15,),(25,), (50,)]
layers = (7,)

for activation in activations:
    #for layers in hidden_layers:
    for size in train_sizes:
        X_train_subset, y_train_subset = shuffle(X_train_scaled, y_risk_train, random_state=38)

        subset_len = int(size * len(X_train_scaled))
    
        X_sub = X_train_subset[:subset_len]
        y_sub = y_train_subset[:subset_len]


        nn_risk = MLPClassifier(solver='adam',hidden_layer_sizes=layers,activation=activation,max_iter=500,random_state=38)
        #nn_risk.fit(X_train_scaled,y_risk_train)
        #y_risk_pred = nn_risk.predict(X_Test_scaled)
        #risk_report = classification_report(y_risk_test,y_risk_pred,output_dict=True)
        scores = cross_validate(nn_risk,
                                X_sub,
                                y_sub,
                                cv=5,
                                scoring = ['precision_macro','recall_macro','f1_macro','accuracy'],
                                return_train_score=True
                                )

        risk_results.append({'activation':activation,
                            'hiddenLayer':layers,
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
        scores = cross_validate(nn_risk,
                                X_train_scaled,
                                y_risk_train,
                                cv=5,
                                scoring = ['precision_macro','recall_macro','f1_macro','accuracy'],
                                return_train_score=True
                                )

        risk_results.append({'activation':activation,
                            'hiddenLayer':layers,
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

print(risk_results_df)

#create visualizations to see progress in accuracy
for activation in activations:
    subset = risk_results_df[risk_results_df['activation'] == activation]
    #x_vals = [h[0] for h in subset['hiddenLayer']]
    x_vals = subset['trainSize']
    
    plt.plot(x_vals, subset['accuracyTrain'], linestyle='--', marker='o', label=f'{activation} - train')
    plt.plot(x_vals, subset['accuracyTest'], linestyle='-', marker='s', label=f'{activation} - test')

#plt.title("Cancer Data: NN Accuracy by Hidden Layer Size")
#plt.xlabel("Hidden Layer Size")
plt.title("Cancer Data: NN Accuracy by Training Set Size")
plt.xlabel("Training Set Size")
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