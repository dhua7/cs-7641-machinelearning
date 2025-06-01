import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import classification_report
import matplotlib.pyplot as plt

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

#loop over NN parameters, activation and number of layers
activations = ['relu', 'logistic']
hidden_layers = [(2,), (5,),(7,), (10,),(15,),(25,), (50,)]

for activation in activations:
    for layers in hidden_layers:
        nn_risk = MLPClassifier(hidden_layer_sizes=layers,activation=activation,max_iter=250,random_state=38)
        nn_risk.fit(X_train_scaled,y_risk_train)
        y_risk_pred = nn_risk.predict(X_Test_scaled)
        risk_report = classification_report(y_risk_test,y_risk_pred,output_dict=True)

        risk_results.append({'activation':activation,
                            'hiddenLayer':layers,
                            'precision':risk_report['macro avg']['precision'],
                            'recall':risk_report['macro avg']['recall'],
                            'f1':risk_report['macro avg']['f1-score'],
                            'precision_weighted':risk_report['weighted avg']['precision'],
                            'recall_weighted':risk_report['weighted avg']['recall'],
                            'f1_weighted':risk_report['weighted avg']['f1-score'],
                            'accuracy':risk_report['accuracy']})
        
risk_results_df = pd.DataFrame(risk_results)

print(risk_results_df)

#create visualizations to see progress in accuracy
for activation in activations:
    subset = risk_results_df[risk_results_df['activation'] == activation]
    plt.plot([h[0] for h in subset['hiddenLayer']], subset['accuracy'], label=f'{activation} activation')

plt.title("NN Accuracy by Hidden Layer Size (Cancer Type)")
plt.xlabel("Hidden Layer Size")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)
plt.show()