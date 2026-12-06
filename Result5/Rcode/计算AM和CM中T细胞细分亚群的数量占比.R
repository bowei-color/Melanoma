setwd(dirname(rstudioapi::getActiveDocumentContext()$path))
)
# setwd("The actual code path")


rm(list = ls())

library(Seurat)
library(dplyr)

tcell_obj <- readRDS("../Rdata/Tcell_annotated_obj.rds")
meta_all <- tcell_obj@meta.data

# 原始各subtype的数量
cell_count_all <- meta_all %>%
  group_by(group, subtype) %>%
  summarise(n = n(), .groups = "drop")

# 创建CD8+ T合并亚群
cd8_subset <- cell_count_all %>%
  filter(subtype %in% c("Naive CD8+ T", "Cytotoxic CD8+ T", "Exhausted CD8+ T")) %>%
  group_by(group) %>%
  summarise(subtype = "CD8+ T", n = sum(n), .groups = "drop")

# 非CD8+ T亚群
non_cd8 <- cell_count_all %>%
  filter(!subtype %in% c("Naive CD8+ T", "Cytotoxic CD8+ T", "Exhausted CD8+ T"))

# 合并CD8+ T与其他亚群
cell_count_merged <- bind_rows(non_cd8, cd8_subset)

# 重新计算比例
cell_ratio_merged <- cell_count_merged %>%
  group_by(group) %>%
  mutate(ratio = n / sum(n)) %>%
  arrange(group, subtype)

write.csv(cell_ratio_merged, "../Rdata/T细胞细分亚群中AM_CM占比统计.csv", row.names = FALSE)

