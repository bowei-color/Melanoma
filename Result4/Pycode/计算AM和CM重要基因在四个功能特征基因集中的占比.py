# -*- coding: utf-8 -*-
"""
Created on Mon Jun 16 11:44:13 2025

@author: Administrator
"""

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.lines as mlines


all_gene = pd.read_csv("../../Result3/Rdata/选定通路相关所有基因.csv")
s1_gene = all_gene[all_gene["Signature"]=="Signature1"]["Gene"].tolist()
s2_gene = all_gene[all_gene["Signature"]=="Signature2"]["Gene"].tolist()
s3_gene = all_gene[all_gene["Signature"]=="Signature3"]["Gene"].tolist()
s4_gene = all_gene[all_gene["Signature"]=="Signature4"]["Gene"].tolist()


am_importance_gene = pd.read_csv("../Pydata/shapley解释得到的AM重要的前10个基因.csv")
am_top10_gene = am_importance_gene.iloc[:10]
cm_importance_gene = pd.read_csv("../Pydata/shapley解释得到的CM重要的前10个基因.csv")
cm_top10_gene = cm_importance_gene.iloc[:10]

am_s1_count = len(am_top10_gene[am_top10_gene["genesymbol"].isin(s1_gene)])
am_s2_count = len(am_top10_gene[am_top10_gene["genesymbol"].isin(s2_gene)])
am_s3_count = len(am_top10_gene[am_top10_gene["genesymbol"].isin(s3_gene)])
am_s4_count = len(am_top10_gene[am_top10_gene["genesymbol"].isin(s4_gene)])

cm_s1_count = len(cm_top10_gene[cm_top10_gene["genesymbol"].isin(s1_gene)])
cm_s2_count = len(cm_top10_gene[cm_top10_gene["genesymbol"].isin(s2_gene)])
cm_s3_count = len(cm_top10_gene[cm_top10_gene["genesymbol"].isin(s3_gene)])
cm_s4_count = len(cm_top10_gene[cm_top10_gene["genesymbol"].isin(s4_gene)])

am_s1_ratio = am_s1_count/10.0
am_s2_ratio = am_s2_count/10.0
am_s3_ratio = am_s3_count/10.0
am_s4_ratio = am_s4_count/10.0


cm_s1_ratio = cm_s1_count/10.0
cm_s2_ratio = cm_s2_count/10.0
cm_s3_ratio = cm_s3_count/10.0
cm_s4_ratio = cm_s4_count/10.0

labels = ["Signature1", "Signature2", "Signature3", "Signature4"]
colors = ["#cd161d", "#ff840e", "#1e6bae", "#2ca031"]



# =============================================================================
# 画CM前10个重要基因在四个功能基因集中的占比
# =============================================================================


sizes = [cm_s1_ratio, cm_s2_ratio, cm_s3_ratio, cm_s4_ratio]


fig, ax = plt.subplots(figsize=(20, 20))
wedges, texts, autotexts = ax.pie( sizes, labels=[f"{size:.1f}" for size in sizes], autopct="", colors=colors, startangle=90,
                                  pctdistance=0.85, wedgeprops={'edgecolor': 'white'}, textprops={'fontsize': 80})
hatch_patterns = ['\\\\\\', '\\\\\\', '\\\\\\', '\\\\\\']  
for wedge, hatch in zip(wedges, hatch_patterns):
    wedge.set_hatch(hatch)
    wedge.set_edgecolor("white")
    wedge.set_linewidth(10)
center_circle = plt.Circle((0, 0), 0.50, fc='white')
fig.gca().add_artist(center_circle)
legend_handles = [mlines.Line2D([], [], marker='o', linestyle='None', markersize=50, markerfacecolor=color, 
                  markeredgewidth=1.5, markeredgecolor=color, label=label)  for label, color in zip(labels, colors)]
fig.legend(handles=legend_handles, loc="upper center", ncol=2, frameon=False, handletextpad=0.5, columnspacing=0.5, bbox_to_anchor=(0.05, 1.1), fontsize=80)
plt.title("CM", fontsize=80, y=-0.1)
# plt.savefig('../Figure/CM重要特征在四个功能特征基因集中的占比环形图.pdf', format='pdf', dpi=600, bbox_inches='tight')
plt.show()


# =============================================================================
# 画AM前10个重要基因在四个功能基因集中的占比
# =============================================================================



sizes = [am_s1_ratio, am_s2_ratio, am_s3_ratio, am_s4_ratio]

fig, ax = plt.subplots(figsize=(20, 20))
wedges, texts, autotexts = ax.pie(sizes, labels=[f"{size:.1f}" for size in sizes], autopct="", colors=colors, startangle=90, 
                                  pctdistance=0.85, wedgeprops={'edgecolor': 'white'}, textprops={'fontsize': 80})
hatch_patterns = ['\\\\\\', '\\\\\\', '\\\\\\', '\\\\\\']  
colors = ["white", "white", "white", "white"]  
for wedge, hatch in zip(wedges, hatch_patterns):
    wedge.set_hatch(hatch)
    wedge.set_edgecolor("white")
    wedge.set_linewidth(10)
center_circle = plt.Circle((0, 0), 0.50, fc='white')
fig.gca().add_artist(center_circle)
legend_handles = [mlines.Line2D([], [], marker='o', linestyle='None', markersize=30, markerfacecolor=color, 
                  markeredgewidth=1.5, markeredgecolor=color, label=label)  for label, color in zip(labels, colors)]
plt.title("AM", fontsize=80, y=-0.1)
# plt.savefig('../Figure/AM重要特征在四个功能特征基因集中的占比环形图.pdf', format='pdf', dpi=600, bbox_inches='tight')
plt.show()