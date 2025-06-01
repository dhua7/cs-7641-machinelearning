import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import classification_report
import matplotlib.pyplot as plt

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
        nn_bankrupt = MLPClassifier(hidden_layer_sizes=layers,activation=activation,max_iter=500,random_state=38)
        nn_bankrupt.fit(X_train_scaled,y_bankrupt_train)
        y_bankrupt_pred = nn_bankrupt.predict(X_Test_scaled)
        bankrupt_report = classification_report(y_bankrupt_test,y_bankrupt_pred,output_dict=True)

        bankrupt_results.append({'activation':activation,
                            'hiddenLayer':layers,
                            'precision':bankrupt_report['macro avg']['precision'],
                            'recall':bankrupt_report['macro avg']['recall'],
                            'f1':bankrupt_report['macro avg']['f1-score'],
                            'precision_weighted':bankrupt_report['weighted avg']['precision'],
                            'recall_weighted':bankrupt_report['weighted avg']['recall'],
                            'f1_weighted':bankrupt_report['weighted avg']['f1-score'],
                            'accuracy':bankrupt_report['accuracy']})
        
bankrupt_results_df = pd.DataFrame(bankrupt_results)

print(bankrupt_results_df)

#create visualizations to see progress in accuracy
for activation in activations:
    subset = bankrupt_results_df[bankrupt_results_df['activation'] == activation]
    plt.plot([h[0] for h in subset['hiddenLayer']], subset['accuracy'], label=f'{activation} activation')

plt.title("NN Accuracy by Hidden Layer Size (Cancer Type)")
plt.xlabel("Hidden Layer Size")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)
plt.show()