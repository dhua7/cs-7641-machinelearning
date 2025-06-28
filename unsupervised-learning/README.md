# UL assignment
Instructions for Running Code: 
1. Code should be able to be run as long as excel files 'company_bankruptcy_data.csv' and 'company_bankruptcy_data.csv' are in the same directory 
2. EM_Cancer_Data.py is for running EM model for cancer data
3. Kmeans_Cancer_Data.py is for running kmeans model for cancer data 
4. PCA_Cancer_Data.py is for running PCA on Cancer data then applying to Kmeans, EM, and NN
- change number of PCs,n, in pca=PCA(n_components=n) for number of PCs to use 
- Run code, adjust n_clusters and n_components in for loops to adjust code for optimal clusters and components for PCA results
5. PCA_Bankrupt_Data.py is for running PCA on Bankrupt data then applying to Kmeans, EM, and NN 
- change number of PCs,n, in pca=PCA(n_components=n) for number of PCs to use 
- Run code, adjust n_clusters and n_components in for loops to adjust code for optimal clusters and  components for PCA results
6. ICA_CancerData.py is for running ICA on Cancer data then applying to Kmeans, EM, and NN 
- change number of independent components, m, used, in n_components = min(X.shape[1], m) 
- Run code, adjust n_clusters and n_components in for loops to adjust code for optimal clusters and components for ICA results
7. ICA_Bankrupt_Data.py is for running ICA on bankrupt data then applying to Kmeans, EM, and NN
- change number of independent components, m, used, in n_components = min(X.shape[1], m) 
- Run code, adjust n_clusters and n_components in for loops to adjust code for optimal clusters and components for ICA results
8. RP_CancerData.py is for running RP on Cancer data then applying to Kmeans, EM, and NN 
- change number of dimensions, k, used, in rp = random_projection.GaussianRandomProjection(n_components=5)
- Run code, adjust n_clusters and n_components in for loops to adjust code for optimal clusters and components for RP results
9. RP_Bankrupt_Data.py is for running RP on bankrupt data then applying to Kmeans, EM, and NN
- change number of dimensions, k, used, in rp = random_projection.GaussianRandomProjection(n_components=5)
- Run code, adjust n_clusters and n_components in for loops to adjust code for optimal clusters and components for RP results
10. NN_Cancer_Data.py is for running NN on Cancer data 
