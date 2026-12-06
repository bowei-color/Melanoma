import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# =============================================================================
# 画AM前10个重要基因的分布箱线图
# =============================================================================

data = pd.read_csv("../../Result3/Pydata/GSE190113_final_data.csv")
data.insert(1, "group", data["label"].map({0: "AM", 1: "CM"}))
group_palette =  {"AM": "#4C72B0", "CM": "#fcd151"}
am_genes = pd.read_csv("../Pydata/shapley解释得到的AM重要的前10个基因.csv").iloc[:10, :]["genesymbol"].tolist()
am_data_scaled = data.copy()
am_data_scaled[am_genes] = am_data_scaled[am_genes]
am_data_long = am_data_scaled.melt(id_vars="group", value_vars=am_genes, var_name="Gene", value_name="Expression")

plt.figure(figsize=(20, 20))
boxprops = dict(linewidth=6)
whiskerprops = dict(linewidth=6)
capprops = dict(linewidth=6)
medianprops = dict(linewidth=4, color="black")
sns.boxplot(x="Gene", y="Expression", data=am_data_long, hue="group", patch_artist=True, palette=group_palette, showfliers=False,
            boxprops=boxprops, whiskerprops=whiskerprops, capprops=capprops, medianprops=medianprops)
plt.xlabel("")
plt.ylabel("")
plt.title("Top 10 important genes for AM", fontsize=80, pad=80)
plt.xticks(fontsize=70, rotation=45, ha="center")
plt.yticks(fontsize=70)
plt.tick_params(length=15, width=6, pad=20)
plt.gca().spines["top"].set_visible(False)
plt.gca().spines["right"].set_visible(False)
plt.gca().spines["left"].set_linewidth(6)
plt.gca().spines["bottom"].set_linewidth(6)
plt.legend(loc="upper right", fontsize=60, bbox_to_anchor=(1.4, 1))
# plt.savefig("../Figure/AM前10个重要基因的表达分布箱线图.pdf", format="pdf", dpi=600, bbox_inches="tight")
plt.show()


# =============================================================================
# 画CM前10个重要基因的分布箱线图
# =============================================================================

data_cm = pd.read_csv("../../Result3/Pydata/GSE190113_final_data.csv")
data_cm.insert(1, "group", data_cm["label"].map({0: "CM", 1: "AM"}))
cm_genes = pd.read_csv("../Pydata/shapley解释得到的CM重要的前10个基因.csv").iloc[:10, :]["genesymbol"].tolist()
cm_data_scaled = data_cm.copy()
cm_data_scaled[cm_genes] = cm_data_scaled[cm_genes]
cm_data_long = cm_data_scaled.melt(id_vars="group", value_vars=cm_genes, var_name="Gene", value_name="Expression")

plt.figure(figsize=(20, 20))
boxprops = dict(linewidth=6)
whiskerprops = dict(linewidth=6)
capprops = dict(linewidth=6)
medianprops = dict(linewidth=4, color="black")
sns.boxplot(x="Gene", y="Expression", data=cm_data_long, hue="group", patch_artist=True, palette=group_palette, showfliers=False,
            boxprops=boxprops, whiskerprops=whiskerprops, capprops=capprops, medianprops=medianprops,
            hue_order=["AM", "CM"])
plt.xlabel("")
plt.ylabel("")
plt.title("Top 10 important genes for CM", fontsize=80, pad=80)
plt.xticks(fontsize=70, rotation=45, ha="center")
plt.yticks(fontsize=70)
plt.tick_params(length=15, width=6, pad=20)
plt.gca().spines["top"].set_visible(False)
plt.gca().spines["right"].set_visible(False)
plt.gca().spines["left"].set_linewidth(6)
plt.gca().spines["bottom"].set_linewidth(6)
plt.legend(loc="upper right", fontsize=60, bbox_to_anchor=(1.4, 1))
# plt.savefig("../Figure/CM前10个重要基因的表达分布箱线图.pdf", format="pdf", dpi=600, bbox_inches="tight")
plt.show()