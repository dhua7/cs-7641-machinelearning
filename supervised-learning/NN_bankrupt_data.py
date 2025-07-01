import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.neural_network import MLPClassifier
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

# Learning Curve: Varying Training Sizes
train_sizes = [0.1, 0.3, 0.5, 0.7]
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
#hidden_layers = [(25,), (50,), (100,),(200,),(500,),(1000,),(2000,),(5000,)]
layers = (75,)


for activation in activations:
    #for layers in hidden_layers:
    for size in train_sizes:
        X_train_subset, y_train_subset = shuffle(X_train_scaled, y_bankrupt_train, random_state=38)
        subset_len = int(size * len(X_train_scaled))
    
        X_sub = X_train_subset[:subset_len]
        y_sub = y_train_subset[:subset_len]


        nn_bankrupt = MLPClassifier(solver='adam',hidden_layer_sizes=layers,activation=activation,max_iter=1000,random_state=38)
        #nn_bankrupt.fit(X_train_scaled,y_bankrupt_train)
        #y_bankrupt_pred = nn_bankrupt.predict(X_Test_scaled)
        #bankrupt_report = classification_report(y_bankrupt_test,y_bankrupt_pred,output_dict=True)
        scores = cross_validate(nn_bankrupt,
                                X_sub,
                                y_sub,
                                cv=5,
                                scoring = ['precision_macro','recall_macro','f1_macro','accuracy'],
                                return_train_score=True
                                )

        bankrupt_results.append({'activation':activation,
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

        '''
        
bankrupt_results_df = pd.DataFrame(bankrupt_results)

print(bankrupt_results_df)

#create visualizations to see progress in accuracy
for activation in activations:
    subset = bankrupt_results_df[bankrupt_results_df['activation'] == activation]
    #x_vals = [h[0] for h in subset['hiddenLayer']]
    x_vals = subset['trainSize']
    
    plt.plot(x_vals, subset['accuracyTrain'], linestyle='--', marker='o', label=f'{activation} - train')
    plt.plot(x_vals, subset['accuracyTest'], linestyle='-', marker='s', label=f'{activation} - test')

plt.title("Bankruptcy Data: NN Accuracy by Training Set Size")
plt.xlabel("Training Set Size")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)
plt.show()

################### loss curve ##############################;

nn_loss = MLPClassifier(
    solver='adam',
    hidden_layer_sizes=(100,),
    activation='relu',
    max_iter=1000,
    random_state=38
)

nn_loss.fit(X_train_scaled, y_bankrupt_train)

plt.figure(figsize=(8, 5))
plt.plot(nn_loss.loss_curve_, marker='o')
plt.title("Loss Curve: Full Training Loss vs Iterations")
plt.xlabel("Iteration")
plt.ylabel("Loss")
plt.grid(True)
plt.show()