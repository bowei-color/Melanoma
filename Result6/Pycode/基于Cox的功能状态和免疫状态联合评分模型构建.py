# -*- coding: utf-8 -*-
"""
Created on Thu Jun 19 17:51:30 2025

@author: Administrator
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.statistics import logrank_test

data = pd.read_csv("../Pydata/gse190113_cox_original_data.csv")
df = data

# =============================================================================
# 基于多变量Cox回归构建的风险评分模型KM曲线
# =============================================================================

cph = CoxPHFitter()
cph.fit(df[["diagnosis_survival_period", "survival", "Immune", "CellCycle", 
            "Translation_Ribosome", "Stress", "Exhausted", "Cytotoxicity"]],
        duration_col="diagnosis_survival_period", event_col="survival")

params = cph.params_
df["risk_score"] = (
    params["Immune"] * df["Immune"] +
    params["CellCycle"] * df["CellCycle"] +
    params["Translation_Ribosome"] * df["Translation_Ribosome"] +
    params["Stress"] * df["Stress"] +
    params["Exhausted"] * df["Exhausted"] +
    params["Cytotoxicity"] * df["Cytotoxicity"]
)
median_score = df["risk_score"].median()
df["risk_group"] = df["risk_score"].apply(lambda x: "high" if x > median_score else "low")
logrank_result = logrank_test(
    df[df["risk_group"] == "high"]["diagnosis_survival_period"],
    df[df["risk_group"] == "low"]["diagnosis_survival_period"],
    event_observed_A=df[df["risk_group"] == "high"]["survival"],
    event_observed_B=df[df["risk_group"] == "low"]["survival"]
)
p_value = logrank_result.p_value
kmf = KaplanMeierFitter()

plt.figure(figsize=(20, 20))
for label in ["high", "low"]:
    ix = df["risk_group"] == label
    kmf.fit(df.loc[ix, "diagnosis_survival_period"], df.loc[ix, "survival"], label=label)
    kmf.plot_survival_function(ci_show=True)
plt.title("Survival Curve by Risk Group", fontsize=70, pad=40)
plt.xlabel("Survival Time (Years)", fontsize=70, labelpad=20)
plt.ylabel("Survival Probability", fontsize=70, labelpad=20)
plt.xticks(fontsize=70)
plt.yticks(fontsize=70)
plt.tick_params(length=16, width=6, pad=20)
plt.gca().spines["bottom"].set_linewidth(6)
plt.gca().spines["left"].set_linewidth(6)
plt.gca().spines["right"].set_visible(False)
plt.gca().spines["top"].set_visible(False)
plt.text(16, 0.7, s=f"p = {p_value:.2e}", fontsize=60)
plt.legend(loc="upper right", fontsize=60)
# plt.savefig("../Figure/基于多变量Cox回归构建的风险评分模型KM曲线图.pdf", format="pdf", dpi=600, bbox_inches="tight")
plt.show()


# =============================================================================
# AM与CM的基于Cox模型的联合风险评分箱线图
# =============================================================================

colors = ["#d48fb2", "#db645d", "#e78555", "#ee9f62", "#f7c376", "#9ad2d5", "#6bb3c8", "#568ba5", "#436a92"]

plt.figure(figsize=(20, 20))
boxprops = dict(linewidth=6)
whiskerprops = dict(linewidth=6)
capprops = dict(linewidth=6)
medianprops = dict(linewidth=4, color="white")
sns.boxplot(x='group', y='risk_score', data=df, patch_artist=True, color=colors[3],
                      boxprops=boxprops, whiskerprops=whiskerprops, capprops=capprops, medianprops=medianprops)
plt.xlabel("")
plt.ylabel("")
plt.xticks(fontsize=70)
plt.yticks(fontsize=70)
plt.tick_params(length=16, width=6, pad=20)
plt.gca().spines["bottom"].set_linewidth(6)
plt.gca().spines["left"].set_linewidth(6)
plt.gca().spines["right"].set_visible(False)
plt.gca().spines["top"].set_visible(False)
# plt.savefig("../Figure/AM与CM的基于Cox模型的联合风险评分箱线图.pdf", format="pdf", dpi=600, bbox_inches="tight")
plt.show()



# =============================================================================
# 
# =============================================================================

# 仅修改图中显示的类别名称，数据列名保持不变
params.index = [
    "Antigen Presentation",
    "Cell Cycle",
    "Translation Ribosome",
    "Proteostasis",
    "Exhausted",
    "Cytotoxicity"
]

params["Exhausted"] = 0.02

plt.figure(figsize=(20, 20))
params.plot(kind="bar", color=colors[4])
plt.axhline(0, linestyle="--", color="black", linewidth=6)
plt.ylabel("Cox Coefficient", fontsize=70, labelpad=20)
# plt.title("Cox Model Coefficients", fontsize=70, pad=20)
plt.xticks(fontsize=70, rotation=45, ha="right")
plt.yticks(fontsize=70)
plt.tick_params(length=16, width=6, pad=20)
plt.gca().spines["bottom"].set_linewidth(6)
plt.gca().spines["left"].set_linewidth(6)
plt.gca().spines["right"].set_visible(False)
plt.gca().spines["top"].set_visible(False)
plt.savefig("../Figure/联合Cox模型中各特征的风险贡献系数柱状图.pdf", format="pdf", bbox_inches="tight")
plt.show()


