```python
import sys
!{sys.executable} -m pip install pyreadstat --quiet

import os
import numpy as np
import pandas as pd
import pyreadstat
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score
from sklearn.model_selection import train_test_split

print("All libraries loaded successfully")
```

    All libraries loaded successfully
    


```python
folder_a   = r"C:\Users\NONIHUB\Desktop\AI and Entrepreneurship\GLSS7_Project"
folder_agg = r"C:\Users\NONIHUB\Desktop\AI and Entrepreneurship\GLSS7_Project"
```


```python
sec1,  _ = pyreadstat.read_sav(os.path.join(folder_a,   "g7sec1.sav"))
sec3a, _ = pyreadstat.read_sav(os.path.join(folder_a,   "g7sec3a.sav"))
sec2,  _ = pyreadstat.read_sav(os.path.join(folder_a,   "g7sec2.sav"))
sec6a, _ = pyreadstat.read_sav(os.path.join(folder_a,   "g7sec6a.sav"))
sec6b, _ = pyreadstat.read_sav(os.path.join(folder_a,   "g7sec6b.sav"))
exp,   _ = pyreadstat.read_sav(os.path.join(folder_agg, "15_GHA_2017_E_final.sav"))

print("All files loaded successfully")
```

    All files loaded successfully
    


```python
women = sec1[
    (sec1['s1q2'] == 2) &
    (sec1['s1q5y'] >= 18)
].copy()

women = women[['hid', 'pid', 's1q5y', 's1q6', 'region', 'loc2']].rename(columns={
    's1q5y': 'age',
    's1q6':  'relationship_to_head'
})

print(f"Adult women identified: {len(women)}")
```

    Adult women identified: 17296
    


```python
informal = sec3a[
    sec3a['s3aq6'].isin([3.0, 4.0])
].copy()

informal = informal[['hid', 'pid', 's3aq6', 's3aq4']].rename(columns={
    's3aq6': 'work_status',
    's3aq4': 'work_type'
})

women_traders = women.merge(informal, on=['hid', 'pid'], how='inner')

print(f"Informal female traders identified: {len(women_traders)}")
```

    Informal female traders identified: 537
    


```python
# Education
edu = sec2[['hid', 'pid', 's2aq3']].rename(columns={
    's2aq3': 'can_read_write'
})

# Credit
credit = sec6a[['hid', 's6q1_a', 's6q1_b', 's6q1_c', 's6q5']].rename(columns={
    's6q1_a': 'borrow_formal_bank',
    's6q1_b': 'borrow_mfi',
    's6q1_c': 'borrow_informal',
    's6q5':   'amount_borrowed'
})
credit['has_credit'] = (
    (credit['borrow_formal_bank'] == 1) |
    (credit['borrow_mfi'] == 1) |
    (credit['borrow_informal'] == 1)
).astype(int)
credit = credit[['hid', 'has_credit', 'amount_borrowed']]

# Savings
savings = sec6b[['hid', 's6q2id', 's6q3id', 's6q4id']].rename(columns={
    's6q2id': 'saves_bank',
    's6q3id': 'saves_mfi',
    's6q4id': 'saves_informal'
})
savings['has_savings'] = (
    (savings['saves_bank'] == 1) |
    (savings['saves_mfi'] == 1) |
    (savings['saves_informal'] == 1)
).astype(int)
savings = savings[['hid', 'has_savings']].drop_duplicates('hid')

# Expenditure
expenditure = exp[['hid', 'pc_hh', 'hhsize', 'QUINTILE', 'welfare']].rename(columns={
    'pc_hh':    'pc_expenditure',
    'hhsize':   'household_size',
    'QUINTILE': 'welfare_quintile',
    'welfare':  'welfare_score'
})

print("All variables prepared successfully")
```

    All variables prepared successfully
    


```python
df = women_traders.copy()
df = df.merge(edu,         on=['hid', 'pid'], how='left')
df = df.merge(credit,      on='hid',          how='left')
df = df.merge(savings,     on='hid',          how='left')
df = df.merge(expenditure, on='hid',          how='left')

print(f"Final dataset: {df.shape[0]} women, {df.shape[1]} variables")
```

    Final dataset: 537 women, 16 variables
    


```python
df['can_read_write'] = df['can_read_write'].fillna(0)
df['can_read_write'] = (df['can_read_write'] > 0).astype(int)
df['work_type']      = df['work_type'].fillna(df['work_type'].mode()[0])
df['has_savings']    = df['has_savings'].fillna(0)

cluster_vars = [
    'age',
    'can_read_write',
    'has_credit',
    'amount_borrowed',
    'has_savings',
    'pc_expenditure',
    'household_size',
    'welfare_quintile',
]

X = df[cluster_vars].copy()

print("Preprocessing complete")
print(f"Clustering variables: {cluster_vars}")
```

    Preprocessing complete
    Clustering variables: ['age', 'can_read_write', 'has_credit', 'amount_borrowed', 'has_savings', 'pc_expenditure', 'household_size', 'welfare_quintile']
    


```python
X_train, X_test = train_test_split(X, test_size=0.2, random_state=42)

scaler     = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

print(f"Training set: {X_train.shape[0]} women")
print(f"Test set:     {X_test.shape[0]} women")
```

    Training set: 429 women
    Test set:     108 women
    


```python
pca_full  = PCA(random_state=42)
pca_full.fit(X_train_sc)

cumulative   = np.cumsum(pca_full.explained_variance_ratio_)
n_components = int(np.argmax(cumulative >= 0.85)) + 1

pca_final   = PCA(n_components=n_components, random_state=42)
X_train_pca = pca_final.fit_transform(X_train_sc)
X_test_pca  = pca_final.transform(X_test_sc)

print("PCA Variance Explained:")
for i, (ind, cum) in enumerate(zip(
    pca_full.explained_variance_ratio_[:n_components] * 100,
    cumulative[:n_components] * 100
)):
    print(f"  PC{i+1}: {ind:.1f}%  (Cumulative: {cum:.1f}%)")

print(f"\n{n_components} components retained explaining {cumulative[n_components-1]*100:.1f}% of variance")
```

    PCA Variance Explained:
      PC1: 37.3%  (Cumulative: 37.3%)
      PC2: 17.9%  (Cumulative: 55.1%)
      PC3: 13.9%  (Cumulative: 69.0%)
      PC4: 10.8%  (Cumulative: 79.8%)
      PC5: 9.1%  (Cumulative: 88.9%)
    
    5 components retained explaining 88.9% of variance
    


```python
K_range         = range(2, 9)
inertias        = []
silhouette_list = []

for k in K_range:
    km     = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(X_train_pca)
    inertias.append(km.inertia_)
    silhouette_list.append(silhouette_score(X_train_pca, labels))

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].plot(list(K_range), inertias, 'bo-', linewidth=2, markersize=8)
axes[0].set_xlabel('Number of Clusters (K)', fontsize=12)
axes[0].set_ylabel('Inertia', fontsize=12)
axes[0].set_title('Figure 1a: Elbow Method', fontsize=13, fontweight='bold')
axes[0].set_xticks(list(K_range))
axes[0].grid(True, alpha=0.3)

axes[1].plot(list(K_range), silhouette_list, 'ro-', linewidth=2, markersize=8)
axes[1].axvline(x=3, color='green', linestyle='--', linewidth=1.5, label='Selected K=3')
axes[1].set_xlabel('Number of Clusters (K)', fontsize=12)
axes[1].set_ylabel('Silhouette Score', fontsize=12)
axes[1].set_title('Figure 1b: Silhouette Score by K', fontsize=13, fontweight='bold')
axes[1].set_xticks(list(K_range))
axes[1].legend(fontsize=10)
axes[1].grid(True, alpha=0.3)

plt.suptitle(
    'Figure 1: K Selection — Elbow Method and Silhouette Score\n'
    'Informal Female Traders, Ghana GLSS7 2016/17',
    fontsize=11, y=1.02
)
plt.tight_layout()
plt.savefig('figure1_k_selection.png', dpi=150, bbox_inches='tight')
plt.show()
```


    
![png](output_10_0.png)
    



```python
K = 3

# Primary: K-Means
km_final        = KMeans(n_clusters=K, random_state=42, n_init=10)
km_labels_train = km_final.fit_predict(X_train_pca)
km_labels_test  = km_final.predict(X_test_pca)
km_score_train  = silhouette_score(X_train_pca, km_labels_train)
km_score_test   = silhouette_score(X_test_pca,  km_labels_test)

# Baseline 1: Hierarchical Agglomerative Clustering
hac             = AgglomerativeClustering(n_clusters=K)
hac_labels      = hac.fit_predict(X_train_pca)
hac_score       = silhouette_score(X_train_pca, hac_labels)

# Baseline 2: Gaussian Mixture Model
gmm             = GaussianMixture(n_components=K, random_state=42)
gmm.fit(X_train_pca)
gmm_labels_train = gmm.predict(X_train_pca)
gmm_labels_test  = gmm.predict(X_test_pca)
gmm_score_train  = silhouette_score(X_train_pca, gmm_labels_train)
gmm_score_test   = silhouette_score(X_test_pca,  gmm_labels_test)
gmm_bic          = gmm.bic(X_train_pca)

print("Model Comparison (K=3)")
print(f"{'Model':<25} {'Train Silhouette':<20} {'Test Silhouette'}")
print("-" * 60)
print(f"{'K-Means (primary)':<25} {km_score_train:<20.4f} {km_score_test:.4f}")
print(f"{'Hierarchical (HAC)':<25} {hac_score:<20.4f} {'N/A'}")
print(f"{'Gaussian Mixture':<25} {gmm_score_train:<20.4f} {gmm_score_test:.4f}  BIC: {gmm_bic:.2f}")
```

    Model Comparison (K=3)
    Model                     Train Silhouette     Test Silhouette
    ------------------------------------------------------------
    K-Means (primary)         0.2806               0.2779
    Hierarchical (HAC)        0.2828               N/A
    Gaussian Mixture          0.2876               0.2741  BIC: 5422.62
    


```python
train_idx = X_train.index
test_idx  = X_test.index

df.loc[train_idx, 'cluster'] = km_labels_train
df.loc[test_idx,  'cluster'] = km_labels_test
df['cluster'] = df['cluster'].astype(int)

region_names = {
    1.0: 'Western',     2.0: 'Central',      3.0: 'Greater Accra',
    4.0: 'Volta',       5.0: 'Eastern',      6.0: 'Ashanti',
    7.0: 'Brong-Ahafo', 8.0: 'Northern',     9.0: 'Upper East',
    10.0: 'Upper West'
}
df['region_name'] = df['region'].map(region_names)
df['locality']    = df['loc2'].map({1.0: 'Urban', 2.0: 'Rural'})

cluster_labels = {
    0: 'Cluster 0: Deeply Vulnerable Subsistence Traders',
    1: 'Cluster 1: Moderately Resourced Literate Traders',
    2: 'Cluster 2: Asset-Constrained Urban Traders'
}
colors = ['#d62728', '#1f77b4', '#2ca02c']

profile_vars = [
    'age', 'can_read_write', 'has_credit', 'amount_borrowed',
    'has_savings', 'pc_expenditure', 'household_size', 'welfare_quintile'
]

print("Cluster Profiles:")
print(df.groupby('cluster')[profile_vars].mean().round(2).to_string())

print("\nCluster Sizes:")
for k, n in df['cluster'].value_counts().sort_index().items():
    print(f"  Cluster {k}: {n} women ({n/len(df)*100:.1f}%)")
```

    Cluster Profiles:
               age  can_read_write  has_credit  amount_borrowed  has_savings  pc_expenditure  household_size  welfare_quintile
    cluster                                                                                                                   
    0        46.25            0.00        1.00             1.23         0.96         1212.68            7.19              1.74
    1        37.45            0.68        1.00             1.42         0.96         2896.93            5.24              3.27
    2        42.14            0.36        0.03             1.53         0.00         3683.76            3.90              3.44
    
    Cluster Sizes:
      Cluster 0: 291 women (54.2%)
      Cluster 1: 139 women (25.9%)
      Cluster 2: 107 women (19.9%)
    


```python
profile      = df.groupby('cluster')[profile_vars].mean()
profile_norm = (profile - profile.min()) / (profile.max() - profile.min())

categories = ['Age', 'Literacy', 'Credit\nAccess', 'Amount\nBorrowed',
              'Savings', 'Expenditure', 'HH Size', 'Welfare\nQuintile']
N      = len(categories)
angles = [n / float(N) * 2 * np.pi for n in range(N)]
angles += angles[:1]

fig, ax = plt.subplots(figsize=(9, 9), subplot_kw=dict(polar=True))
for i, (idx, row) in enumerate(profile_norm.iterrows()):
    values  = row.tolist()
    values += values[:1]
    ax.plot(angles, values, 'o-', linewidth=2,
            label=cluster_labels[i], color=colors[i])
    ax.fill(angles, values, alpha=0.1, color=colors[i])

ax.set_xticks(angles[:-1])
ax.set_xticklabels(categories, size=11)
ax.set_ylim(0, 1)
ax.set_title('Figure 2: Normalised Cluster Profiles\nInformal Female Traders, Ghana GLSS7',
             size=13, fontweight='bold', pad=25)
ax.legend(loc='upper right', bbox_to_anchor=(1.5, 1.15), fontsize=9)
plt.tight_layout()
plt.savefig('figure2_radar_chart.png', dpi=150, bbox_inches='tight')
plt.show()
```


    
![png](output_13_0.png)
    



```python
X_all_sc   = scaler.transform(X)
X_all_pca  = pca_final.transform(X_all_sc)
all_labels = df['cluster'].values

pct1 = pca_final.explained_variance_ratio_[0] * 100
pct2 = pca_final.explained_variance_ratio_[1] * 100

fig, ax = plt.subplots(figsize=(10, 6))
for i, color in enumerate(colors):
    mask = all_labels == i
    ax.scatter(X_all_pca[mask, 0], X_all_pca[mask, 1],
               c=color, label=cluster_labels[i],
               alpha=0.6, s=55, edgecolors='white', linewidth=0.5)

ax.set_xlabel(f'Principal Component 1 ({pct1:.1f}% variance)', fontsize=12)
ax.set_ylabel(f'Principal Component 2 ({pct2:.1f}% variance)', fontsize=12)
ax.set_title('Figure 3: PCA Two-Component Projection of Cluster Assignments\n'
             'Informal Female Traders, Ghana GLSS7 (n=537)',
             fontsize=13, fontweight='bold')
ax.legend(fontsize=9, loc='upper right')
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('figure3_pca_scatter.png', dpi=150, bbox_inches='tight')
plt.show()
```


    
![png](output_14_0.png)
    



```python
region_cluster = pd.crosstab(df['region_name'], df['cluster'])
region_cluster.columns = ['Cluster 0\nSubsistence', 'Cluster 1\nModerate', 'Cluster 2\nUrban']

fig, ax = plt.subplots(figsize=(12, 6))
region_cluster.plot(kind='bar', ax=ax, color=colors, edgecolor='white', linewidth=0.5)
ax.set_xlabel('Region', fontsize=12)
ax.set_ylabel('Number of Women', fontsize=12)
ax.set_title("Figure 4: Cluster Distribution Across Ghana's Ten Regions\n"
             "Informal Female Traders, GLSS7 2016/17",
             fontsize=13, fontweight='bold')
ax.legend(fontsize=10)
ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right')
ax.grid(True, alpha=0.3, axis='y')
plt.tight_layout()
plt.savefig('figure4_regional_distribution.png', dpi=150, bbox_inches='tight')
plt.show()
```


    
![png](output_15_0.png)
    



```python
region_cluster = pd.crosstab(df['region_name'], df['cluster'])
region_cluster.columns = ['Cluster 0\nSubsistence', 'Cluster 1\nModerate', 'Cluster 2\nUrban']

fig, ax = plt.subplots(figsize=(12, 6))
region_cluster.plot(kind='bar', ax=ax, color=colors, edgecolor='white', linewidth=0.5)
ax.set_xlabel('Region', fontsize=12)
ax.set_ylabel('Number of Women', fontsize=12)
ax.set_title("Figure 4: Cluster Distribution Across Ghana's Ten Regions\n"
             "Informal Female Traders, GLSS7 2016/17",
             fontsize=13, fontweight='bold')
ax.legend(fontsize=10)
ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right')
ax.grid(True, alpha=0.3, axis='y')
plt.tight_layout()
plt.savefig('figure4_regional_distribution.png', dpi=150, bbox_inches='tight')
plt.show()
```


    
![png](output_16_0.png)
    



```python
fig, ax = plt.subplots(figsize=(9, 6))
data_to_plot = [df[df['cluster'] == i]['pc_expenditure'].values for i in range(K)]

bp = ax.boxplot(data_to_plot, patch_artist=True, notch=False,
                medianprops=dict(color='black', linewidth=2))
for patch, color in zip(bp['boxes'], colors):
    patch.set_facecolor(color)
    patch.set_alpha(0.7)

ax.set_xticklabels(['Cluster 0\nSubsistence Traders',
                    'Cluster 1\nModerate Traders',
                    'Cluster 2\nUrban Traders'], fontsize=11)
ax.set_ylabel('Per Capita Expenditure (GHS)', fontsize=12)
ax.set_title('Figure 5: Per Capita Expenditure Distribution by Cluster\n'
             'Informal Female Traders, Ghana GLSS7',
             fontsize=13, fontweight='bold')
ax.grid(True, alpha=0.3, axis='y')
plt.tight_layout()
plt.savefig('figure5_expenditure_boxplot.png', dpi=150, bbox_inches='tight')
plt.show()
```


    
![png](output_17_0.png)
    



```python
# Without PCA
km_no_pca     = KMeans(n_clusters=K, random_state=42, n_init=10)
score_no_pca  = silhouette_score(X_train_sc, km_no_pca.fit_predict(X_train_sc))

# Without expenditure
X_tr_no_exp     = X_train.drop(columns=['pc_expenditure'])
X_tr_no_exp_sc  = StandardScaler().fit_transform(X_tr_no_exp)
X_tr_no_exp_pca = PCA(n_components=4, random_state=42).fit_transform(X_tr_no_exp_sc)
score_no_exp    = silhouette_score(X_tr_no_exp_pca,
                  KMeans(n_clusters=K, random_state=42, n_init=10).fit_predict(X_tr_no_exp_pca))

# Without financial variables
X_tr_no_fin     = X_train.drop(columns=['has_credit', 'has_savings', 'amount_borrowed'])
X_tr_no_fin_sc  = StandardScaler().fit_transform(X_tr_no_fin)
X_tr_no_fin_pca = PCA(n_components=4, random_state=42).fit_transform(X_tr_no_fin_sc)
score_no_fin    = silhouette_score(X_tr_no_fin_pca,
                  KMeans(n_clusters=K, random_state=42, n_init=10).fit_predict(X_tr_no_fin_pca))

print("Ablation Study Results")
print(f"{'Configuration':<40} {'Silhouette Score'}")
print("-" * 58)
print(f"{'Full model with PCA':<40} {km_score_train:.4f}")
print(f"{'Without PCA':<40} {score_no_pca:.4f}")
print(f"{'Without expenditure variable':<40} {score_no_exp:.4f}")
print(f"{'Without financial variables':<40} {score_no_fin:.4f}")
```

    Ablation Study Results
    Configuration                            Silhouette Score
    ----------------------------------------------------------
    Full model with PCA                      0.2806
    Without PCA                              0.2508
    Without expenditure variable             0.3140
    Without financial variables              0.3517
    


```python
df.to_csv('glss7_women_traders_clustered.csv', index=False)

print("Pipeline complete.")
print("Saved: glss7_women_traders_clustered.csv")
print("Saved: figure1_k_selection.png")
print("Saved: figure2_radar_chart.png")
print("Saved: figure3_pca_scatter.png")
print("Saved: figure4_regional_distribution.png")
print("Saved: figure5_expenditure_boxplot.png")
```

    Pipeline complete.
    Saved: glss7_women_traders_clustered.csv
    Saved: figure1_k_selection.png
    Saved: figure2_radar_chart.png
    Saved: figure3_pca_scatter.png
    Saved: figure4_regional_distribution.png
    Saved: figure5_expenditure_boxplot.png
    


```python

```
