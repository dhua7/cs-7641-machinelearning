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
hidden_layers = [(25,), (50,), (100,),(150,),(200,),(250,)]

for activation in activations:
    for layers in hidden_layers:
        nn_bankrupt = MLPClassifier(solver='adam',hidden_layer_sizes=layers,activation=activation,max_iter=500,random_state=38)
        #nn_bankrupt.fit(X_train_scaled,y_bankrupt_train)
        #y_bankrupt_pred = nn_bankrupt.predict(X_Test_scaled)
        #bankrupt_report = classification_report(y_bankrupt_test,y_bankrupt_pred,output_dict=True)

        scores = cross_validate(nn_bankrupt,
                                X_train_scaled,
                                y_bankrupt_train,
                                cv=5,
                                scoring = ['precision_macro','recall_macro','f1_macro','accuracy'],
                                return_train_score=False
                                )

        bankrupt_results.append({'activation':activation,
                                'hiddenLayer':layers,
                                'precision': scores['test_precision_macro'].mean(),
                                'recall': scores['test_recall_macro'].mean(),
                                'f1': scores['test_f1_macro'].mean(),
                                'accuracy': scores['test_accuracy'].mean()})
        
bankrupt_results_df = pd.DataFrame(bankrupt_results)

print(bankrupt_results_df)

#create visualizations to see progress in accuracy
for activation in activations:
    subset = bankrupt_results_df[bankrupt_results_df['activation'] == activation]
    plt.plot([h[0] for h in subset['hiddenLayer']], subset['accuracy'], label=f'{activation} activation')

plt.title("Bankruptcy Data: NN Accuracy by Hidden Layer Size")
plt.xlabel("Hidden Layer Size")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)
plt.show()