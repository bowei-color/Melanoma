# -*- coding: utf-8 -*-
"""
Created on Mon Jun 16 15:21:31 2025

@author: Administrator
"""

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

data = pd.read_csv("../../Result3/Pydata/GSE190113_final_data.csv")
# data.insert(1, "group", ["AM" if x == 1 else "CM" for x in data["label"]] )
data.insert(1, "group", data["label"].map({0: "CM", 1: "AM"}))



# =============================================================================
# 画AM重要基因的表达柱状点图
# =============================================================================

am_genes = pd.read_csv("../Pydata/shapley解释得到的AM重要的前10个基因.csv").iloc[:10]["genesymbol"].tolist()
am_data_long = data.melt(id_vars=["group"], value_vars=am_genes, var_name="Gene", value_name="Expression")
am_data_long["Group_Gene"] = am_data_long["group"].astype(str) + "_" + am_data_long["Gene"]

plt.figure(figsize=(20, 16))
sns.stripplot(data=am_data_long, x="Gene", y="Expression", hue="group", dodge=True, size=8, jitter=True, palette="Set2", edgecolor="black", linewidth=0.5)
plt.xlabel("")
plt.ylabel("Expression", fontsize=60, labelpad=20)
# plt.ylim(-0.1, 4.4)
plt.xticks(rotation=45, ha="center", fontsize=60)
plt.yticks(fontsize=60)
plt.tick_params(length=15, width=6, pad=20)
plt.gca().spines["top"].set_visible(False)
plt.gca().spines["right"].set_visible(False)
plt.gca().spines["left"].set_linewidth(6)
plt.gca().spines["bottom"].set_linewidth(6)
plt.legend(loc="upper left", fontsize=50, frameon=False, borderaxespad=0, handlelength=1, handleheight=1, labelspacing=0.3,  handletextpad=0.5, markerscale=2, bbox_to_anchor=(1, 1))
# plt.savefig("../Figure/AM重要基因在不同功能亚群中的表达柱状点图.pdf", format="pdf", dpi=300, bbox_inches="tight")
plt.show()


# =============================================================================
# 画CM重要基因的表达柱状点图
# =============================================================================


cm_genes = pd.read_csv("../Pydata/shapley解释得到的CM重要的前10个基因.csv").iloc[:10]["genesymbol"].tolist()
cm_data_long = data.melt(id_vars=["group"], value_vars=cm_genes, var_name="Gene", value_name="Expression")
cm_data_long["Group_Gene"] = cm_data_long["group"].astype(str) + "_" + cm_data_long["Gene"]

plt.figure(figsize=(20, 20))
sns.stripplot(data=cm_data_long, x="Gene", y="Expression", hue="group", dodge=True, size=8, jitter=True, palette="Set2", edgecolor="black", linewidth=0.5)
plt.xlabel("")
plt.ylabel("Expression", fontsize=60, labelpad=20)
# plt.ylim(-0.1, 4.4)
plt.xticks(fontsize=60, rotation=45, ha="center")
plt.yticks(fontsize=60)
plt.tick_params(length=15, width=6, pad=20)
plt.gca().spines["top"].set_visible(False)
plt.gca().spines["right"].set_visible(False)
plt.gca().spines["left"].set_visible(6)
plt.gca().spines["bottom"].set_visible(6)
plt.legend(loc="upper left", fontsize=50, frameon=False, borderaxespad=0, handlelength=1, handleheight=1, labelspacing=0.3,  handletextpad=0.5, markerscale=2, bbox_to_anchor=(1, 1))
# plt.savefig("../Figure/CM重要基因在不同功能亚群中的表达柱状点图.pdf", format="pdf", dpi=300, bbox_inches="tight")
plt.show()
