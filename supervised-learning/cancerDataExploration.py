import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder
import matplotlib.pyplot as plt
import seaborn as sns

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
X = cancerData.drop(columns = ['Patient_ID','Cancer_Type','Target_Severity_Score'])
#X = cancerData.drop(columns = ['Patient_ID','Cancer_Type','Cancer_Stage'])
print(X.head())

#extracting Targets from data
Y = cancerData['risk']

# Make sure Y is a Series, not a DataFrame
if isinstance(Y, pd.DataFrame):
    Y = Y.iloc[:, 0]

# Add the target column to X for plotting
X_copy = X.copy()
X_copy['Target'] = Y

# Plot boxplots for each feature
for col in X.columns:
    plt.figure(figsize=(6, 4))
    sns.boxplot(x='Target', y=col, data=X_copy)
    plt.title(f'{col} vs Target')
    plt.show()