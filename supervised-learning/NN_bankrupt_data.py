import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import classification_report
import matplotlib.pyplot as plt
from sklearn.model_selection import cross_validate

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

#loop over NN parameters, activation and number of layers
activations = ['relu', 'logistic']
hidden_layers = [(25,), (50,), (100,),(200,),(500,),(1000,),(2000,),(5000,)]
#hidden_layers = [(5000,)]
for activation in activations:
    for layers in hidden_layers:
        nn_bankrupt = MLPClassifier(solver='adam',hidden_layer_sizes=layers,activation=activation,max_iter=1000,random_state=38)
        #nn_bankrupt.fit(X_train_scaled,y_bankrupt_train)
        #y_bankrupt_pred = nn_bankrupt.predict(X_Test_scaled)
        #bankrupt_report = classification_report(y_bankrupt_test,y_bankrupt_pred,output_dict=True)

        scores = cross_validate(nn_bankrupt,
                                X_train_scaled,
                                y_bankrupt_train,
                                cv=5,
                                scoring = ['precision_macro','recall_macro','f1_macro','accuracy'],
                                return_train_score=True
                                )

        bankrupt_results.append({'activation':activation,
                            'hiddenLayer':layers,
                            'precisionTest': scores['test_precision_macro'].mean(),
                            'recallTest': scores['test_recall_macro'].mean(),
                            'f1Test': scores['test_f1_macro'].mean(),
                            'accuracyTest': scores['test_accuracy'].mean(),
                            'precisionTrain': scores['train_precision_macro'].mean(),
                            'recallTrain': scores['train_recall_macro'].mean(),
                            'f1Train': scores['train_f1_macro'].mean(),
                            'accuracyTrain': scores['train_accuracy'].mean()})
        
bankrupt_results_df = pd.DataFrame(bankrupt_results)

print(bankrupt_results_df)

#create visualizations to see progress in accuracy
for activation in activations:
    subset = bankrupt_results_df[bankrupt_results_df['activation'] == activation]
    x_vals = [h[0] for h in subset['hiddenLayer']]
    
    plt.plot(x_vals, subset['accuracyTrain'], linestyle='--', marker='o', label=f'{activation} - train')
    plt.plot(x_vals, subset['accuracyTest'], linestyle='-', marker='s', label=f'{activation} - test')

plt.title("Bankruptcy Data: NN Accuracy by Hidden Layer Size")
plt.xlabel("Hidden Layer Size")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)
plt.show()