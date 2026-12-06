setwd(dirname(rstudioapi::getActiveDocumentContext()$path))
# setwd("The actual code path")


rm(list = ls())

library(Seurat)
library(dplyr)
library(ggplot2)
library(patchwork)
library(tidyr)

# 读取CD8 T细胞的Seurat对象（包含注释）
seurat_obj <- readRDS("../Rdata/CD8T_obj.rds")

# 定义打分用的signature基因列表
signature_list <- list(
  Exhausted = c("PDCD1", "LAG3", "HAVCR2", "TIGIT", "CTLA4"),
  Cytotoxicity = c("GZMA", "GZMB", "PRF1", "GNLY", "IFNG", "NKG7", "CST7", "TNFSF10"),
  `Co-stimulatory` = c("ICOS", "CD226", "TNFRSF14", "TNFRSF25", "TNFRSF9", "CD28"),
  Resident = c("RUNX3", "NR4A1", "CD69", "CXCR6", "NR4A3")
)

# 过滤掉不存在的基因
valid_signature_list <- lapply(signature_list, function(genes) {
  genes[genes %in% rownames(seurat_obj)]
})

# AddModuleScore 打分
for (sig in names(valid_signature_list)) {
  seurat_obj <- AddModuleScore(
    object = seurat_obj,
    features = list(valid_signature_list[[sig]]),
    name = paste0(sig, "_Score")
  )
}

# 提取打分结果和分组信息
  meta <- seurat_obj@meta.data
meta$group <- factor(meta$group, levels = c("AM", "CM"))  # 确保AM在前

# 整理为long format用于绘图
plot_data <- meta %>%
  select(group,
         Exhausted = Exhausted_Score1,
         Cytotoxicity = Cytotoxicity_Score1,
         `Co-stimulatory` = `Co-stimulatory_Score1`,
         Resident = Resident_Score1) %>%
  pivot_longer(cols = -group, names_to = "Signature", values_to = "Score")

# 计算p值并FDR校正
pvals <- plot_data %>%
  group_by(Signature) %>%
  summarise(p = wilcox.test(Score ~ group)$p.value,
            .groups = "drop") %>%
  mutate(p_adj = formatC(p.adjust(p, method = "BH"), format = "e", digits = 2))

plot_data <- left_join(plot_data, pvals, by = "Signature")

# 绘制小提琴图 + boxplot
ggplot(plot_data, aes(x = group, y = Score, fill = group)) +
  geom_violin(scale = "width", trim = FALSE, linewidth = 0.5) +
  geom_boxplot(width = 0.15, outlier.shape = NA, linewidth = 0.5) +
  facet_wrap(~ Signature, scales = "free_y", nrow = 2) +
  geom_text(data = distinct(plot_data[, c("Signature", "p_adj")]),
            aes(label = paste0("adjusted p=", p_adj), x = 1.5, y = Inf),
            inherit.aes = FALSE, hjust = 0.5, vjust = 1.2, size = 5) +
  theme_minimal(base_size = 16) +
  scale_fill_manual(values = c("AM" = "#e7c161", "CM" = "#3c87b2")) +
  ylab("Cell score") + xlab("") +
  theme(legend.position = "none")

write.csv(plot_data, file = "../Rdata/CD8+T细胞状态打分结果.csv", row.names = FALSE)

