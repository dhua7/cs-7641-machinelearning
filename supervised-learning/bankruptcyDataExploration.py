import pandas as pd


#insert data from cancer data set
bankruptcyData = pd.read_csv('company_bankruptcy_data.csv')

correlations = bankruptcyData.corr()['Bankrupt?'].drop('Bankrupt?')

sorted_correlations = correlations.sort_values(ascending=True)
sorted_correlations.to_csv('feature_target_correlations.csv')
print(sorted_correlations)

# Count 1's and 0's
count_values = bankruptcyData['Bankrupt?'].value_counts()

print(count_values)