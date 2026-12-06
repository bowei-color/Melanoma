setwd(dirname(rstudioapi::getActiveDocumentContext()$path))

# setwd("The actual code path")


rm(list = ls())

library(Seurat)
library(dplyr)

seurat_obj <- readRDS("../../Result2/Rdata/melanocyte_subgroup_clusters.rds")

# 设置身份为 subgroup
Idents(seurat_obj) <- seurat_obj$subgroup

# 获取所有 subgroup 名称
subgroups <- unique(seurat_obj$subgroup)



# 创建列表保存每个 subgroup 的 top 100 marker
top100_markers_list <- list()

# 对每个 subgroup 依次与其他所有细胞进行差异分析
for (sg in subgroups) {
  markers <- FindMarkers(seurat_obj, ident.1 = sg, ident.2 = NULL, only.pos = TRUE)
  top100 <- markers %>%
    arrange(desc(avg_log2FC)) %>%
    head(100)
  top100$gene <- rownames(top100)
  top100$subgroup <- sg
  top100_markers_list[[sg]] <- top100
}

# 合并所有 top10 结果为一个 data frame
top100_all <- bind_rows(top100_markers_list)

# 保存结果
write.csv(top100_all, "../Rdata/各subgroup的top100差异基因.csv", row.names = FALSE)


# 每个 subgroup 中选择 avg_log2FC 排名前10的基因
top10_each <- top100_all %>%
  group_by(subgroup) %>%
  arrange(desc(avg_log2FC), .by_group = TRUE) %>%
  slice_head(n = 10) %>%
  ungroup()

# 保存结果
write.csv(top10_each, "../Rdata/各subgroup的top10差异基因.csv", row.names = FALSE)



