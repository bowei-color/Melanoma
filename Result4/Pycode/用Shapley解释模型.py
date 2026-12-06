# -*- coding: utf-8 -*-
"""
Created on Wed May 28 19:46:54 2025

@author: Administrator
"""


import joblib
import pandas as pd
import shap
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
import numpy as np

seed = 9535
method = "LR"

model = joblib.load(f"../../Result3/model/{method}.pkl")
scaler = joblib.load("../../Result3/model/StandardScaler.pkl")


data = pd.read_csv("../../Result3/Pydata/GSE190113_final_data.csv")
X = data.iloc[:, 1:]
y = data.iloc[:, 0]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=seed)
X_train_scaled = scaler.transform(X_train)
X_test_scaled = scaler.transform(X_test)


X_corrected_scaled_all = pd.DataFrame(
    np.vstack([X_train_scaled, X_test_scaled]),
    index=X_train.index.append(X_test.index),
    columns=X.columns
)


explainer = shap.Explainer(model.predict_proba, X_train)
shap_values = explainer(X_corrected_scaled_all)

# CM
shap_cm = shap_values.values[:, :, 0]
shap_df_cm = pd.DataFrame(shap_cm, columns=X.columns)
shap_df_cm.to_csv("../Pydata/shapley解释得到的CM重要特征.csv", index=False)

# AM
shap_am = shap_values.values[:, :, 1]
shap_df_am = pd.DataFrame(shap_am, columns=X.columns)
shap_df_am.to_csv("../Pydata/shapley解释得到的AM重要特征.csv", index=False)

mean_shap_am = pd.Series(shap_am.mean(axis=0), index=X.columns)
mean_shap_cm = pd.Series(shap_cm.mean(axis=0), index=X.columns)

top_am_genes = mean_shap_am.abs().sort_values(ascending=False).index
top_cm_genes = mean_shap_cm.abs().sort_values(ascending=False).index


am_positive = mean_shap_am.loc[top_am_genes][mean_shap_am.loc[top_am_genes] > 0].sort_values(ascending=False).head(12)
cm_positive = mean_shap_cm.loc[top_cm_genes][mean_shap_cm.loc[top_cm_genes] > 0].sort_values(ascending=False).head(20)


am_positive_df = pd.DataFrame(am_positive).reset_index()
am_positive_df.columns = ["genesymbol", "contribution"]
# am_positive_df.to_csv("../Pydata/shapley解释得到的AM重要的前10个基因.csv", index=False)


cm_positive_df = pd.DataFrame(cm_positive).reset_index()
cm_positive_df.columns = ["genesymbol", "contribution"]
# cm_positive_df.to_csv("../Pydata/shapley解释得到的CM重要的前10个基因.csv",index=False)

shap_all = pd.Series(abs(shap_am).mean(axis=0), index=X.columns).sort_values(ascending=False)
top_20_gene = shap_all.head(20)
top_20_gene_df = top_20_gene.reset_index()
top_20_gene_df.columns = ["genesymbol", "contribution"]





