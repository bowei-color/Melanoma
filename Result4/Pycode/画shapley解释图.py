# -*- coding: utf-8 -*-
"""
Created on Mon Jun 16 11:03:22 2025

@author: Administrator
"""

import matplotlib.pyplot as plt
import pandas as pd
import shap

shap_am_df = pd.read_csv("../Pydata/shapley解释得到的AM重要特征.csv")
shap_am = shap_am_df.astype(float).values
data = pd.read_csv("../../Result3/Pydata/GSE190113_final_data.csv")



# =============================================================================
# 将AM作为pos重要的特征
# =============================================================================

plt.figure(figsize=(20, 20))
shap.summary_plot(shap_am, shap_am_df, max_display=20, plot_type="violin", show=False, plot_size=(20, 25))
plt.title("")
plt.xlabel("")
plt.ylabel("")
plt.xticks(fontsize=70)
plt.yticks(fontsize=70)
plt.tick_params(length=20, width=6, pad=20)
plt.gca().spines['bottom'].set_linewidth(6)
cbar_ax = plt.gcf().axes[-1]
cbar_ax.tick_params(labelsize=50)
cbar_ax.set_ylabel("", fontsize=0)
plt.gca().axvline(x=0, color='black', linestyle='-', linewidth=4) 
# plt.savefig('../Figure/模型识别为AM的特征shapley可解释图.pdf', format='pdf', dpi=300, bbox_inches='tight')
plt.show()

# =============================================================================
# 将CM作为pos重要的特征
# =============================================================================

# plt.figure(figsize=(20, 25))
# shap.summary_plot(shap_cm, X, max_display=20, plot_type="violin", show=False, plot_size=(20, 25))
# plt.title("")
# plt.xlabel("")
# plt.ylabel("")
# plt.xticks(fontsize=70)
# plt.yticks(fontsize=70)
# plt.tick_params(length=20, width=6, pad=20)
# plt.gca().spines['bottom'].set_linewidth(6)
# cbar_ax = plt.gcf().axes[-1]
# cbar_ax.tick_params(labelsize=70)
# cbar_ax.set_ylabel("", fontsize=0)
# plt.gca().axvline(x=0, color='black', linestyle='-', linewidth=4) 
# plt.savefig('../Figure/模型识别为CM的特征shapley可解释图.pdf', format='pdf', dpi=300, bbox_inches='tight')
# plt.show()



# =============================================================================
# 总的前20个重要特征柱状图
# =============================================================================

shap_all = pd.Series(abs(shap_am).mean(axis=0), index=shap_am_df.columns).sort_values(ascending=False)
top_20_gene = shap_all.head(20)
top_20_gene_df = top_20_gene.reset_index()
top_20_gene_df.columns = ["genesymbol", "contribution"]

colors = ["#4C72B0", "#fcd151", "#fcd151", "#fcd151", "#fcd151", "#fcd151", "#4C72B0", "#fcd151", "#fcd151", "#fcd151",
          "#4C72B0", "#4C72B0", "#4C72B0", "#4C72B0", "#4C72B0", "#fcd151", "#4C72B0", "#4C72B0", "#fcd151", "#4C72B0"] 

plt.figure(figsize=(20, 30))
ax = plt.gca()
plt.barh(top_20_gene_df["genesymbol"], top_20_gene_df["contribution"], color=colors)
# plt.barh(top_20_gene_df["genesymbol"], top_20_gene_df["contribution"], color='#fad2a5')
ax.invert_yaxis()
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.spines['left'].set_linewidth(8)
ax.spines['bottom'].set_linewidth(8)
ax.set_xlim(left=-0.01)
plt.xticks(fontsize=70)
plt.yticks(fontsize=70)
plt.tick_params(length=30, width=8, pad=20)
# plt.savefig('../Figure/Shapley解释的平均贡献度的前20个重要特征柱状图.pdf', format='pdf', dpi=600, bbox_inches='tight')
plt.show()





# # =============================================================================
# #  CM前10个重要特征柱状图
# # =============================================================================

# plt.figure(figsize=(20, 25))
# plt.title("CM", fontsize=80, pad=20)
# ax = plt.gca()
# plt.barh(cm_positive_df["genesymbol"], cm_positive_df["contribution"], color='#e39a9a')
# ax.invert_yaxis()
# ax.spines['top'].set_visible(False)
# ax.spines['right'].set_visible(False)
# ax.spines['left'].set_linewidth(8)
# ax.spines['bottom'].set_linewidth(8)
# ax.set_xlim(left=-0.05)
# plt.xticks(fontsize=80)
# plt.yticks(fontsize=70)
# plt.tick_params(length=30, width=8, pad=20)
# # plt.savefig('../Figure/Shapley解释CM样本前10重要特征柱状图.pdf', format='pdf', dpi=600, bbox_inches='tight')
# plt.show()

# # =============================================================================
# # AM前10个重要特征柱状图
# # =============================================================================

# plt.figure(figsize=(20, 25))
# plt.title("AM", fontsize=80, pad=20)
# ax = plt.gca()
# plt.barh(am_positive_df["genesymbol"], am_positive_df["contribution"], color='#a5c8e1')
# ax.invert_yaxis()
# ax.spines['top'].set_visible(False)
# ax.spines['right'].set_visible(False)
# ax.spines['left'].set_linewidth(8)
# ax.spines['bottom'].set_linewidth(8)
# ax.set_xlim(left=-0.05)
# plt.xticks(fontsize=80)
# plt.yticks(fontsize=70)
# plt.tick_params(length=30, width=8, pad=20)
# # plt.savefig('../Figure/Shapley解释AM样本前10重要特征柱状图.pdf', format='pdf', dpi=600, bbox_inches='tight')
# plt.show()






# shap_result = abs(shap_cm)
# # shap_df.to_csv(f"../../data/result4/result/{method}方法的shapley解释结果.csv", index=False)
# # shap_result.to_csv(f"../../data/result4/result/{method}方法的shapley解释结果(绝对值).csv", index=False)

# feature_mean = pd.Series(shap_result.mean(axis=0), index=X.columns).sort_values(ascending=False)
# feature_df = pd.DataFrame(feature_mean).reset_index()
# feature_df.columns = ['feature', 'score']
# # feature_df.to_csv(f"../../data/result4/result/{method}方法的Shapley解释结果(绝对值平均排序).csv", index=False)









# shap_am = shap_result.loc[y == 1]
# shap_cm = shap_result.loc[y == 0]
# mean_am = shap_am.mean().sort_values(ascending=False)
# mean_cm = shap_cm.mean().sort_values(ascending=False)
# df_am = pd.DataFrame({'feature': mean_am.index, 'score': mean_am.values})
# df_cm = pd.DataFrame({'feature': mean_cm.index, 'score': mean_cm.values})


# # df_am.to_csv(f"../../data/result3/result/{methods}方法的Shapley解释结果_AM样本.csv", index=False)
# # df_cm.to_csv(f"../../data/result3/result/{methods}方法的Shapley解释结果_CM样本.csv", index=False)


# plt.figure(figsize=(20, 30))
# plt.title("AM", fontsize=80, pad=20)
# ax = plt.gca()
# plt.barh(df_am['feature'].head(20), df_am['score'].head(20), color='#e39a9a')
# ax.invert_yaxis()
# ax.spines['top'].set_visible(False)
# ax.spines['right'].set_visible(False)
# ax.spines['left'].set_linewidth(8)
# ax.spines['bottom'].set_linewidth(8)
# ax.set_xlim(left=-0.05)
# plt.xticks(fontsize=80)
# plt.yticks(fontsize=70)
# plt.tick_params(length=30, width=8, pad=20)
# # plt.savefig('../Figure/Shapley解释_AM样本前20重要特征柱状图.pdf', format='pdf', dpi=600, bbox_inches='tight')
# plt.show()


# plt.figure(figsize=(20, 30))
# plt.title("CM", fontsize=80, pad=20)
# ax = plt.gca()
# plt.barh(df_cm['feature'].head(20), df_cm['score'].head(20), color='#a5c8e1')
# ax.invert_yaxis()
# ax.spines['top'].set_visible(False)
# ax.spines['right'].set_visible(False)
# ax.spines['left'].set_linewidth(8)
# ax.spines['bottom'].set_linewidth(8)
# ax.set_xlim(left=-0.05)
# plt.xticks(fontsize=80)
# plt.yticks(fontsize=70)
# plt.tick_params(length=30, width=8, pad=20)
# # plt.savefig('../Figure/Shapley解释_CM样本前20重要特征柱状图.pdf', format='pdf', dpi=600, bbox_inches='tight')
# plt.show()

