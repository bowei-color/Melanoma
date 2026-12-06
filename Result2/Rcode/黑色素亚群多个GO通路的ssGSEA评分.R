setwd(dirname(rstudioapi::getActiveDocumentContext()$path))

# setwd("The actual code path")



rm(list = ls())

library(Seurat)
library(GSVA)
library(pheatmap)
library(dplyr)


seurat_obj <- readRDS("../Rdata/melanocyte_subclusters.rds")
gene_set_df <- read.csv("../Rdata/代表性功能通路_用于ssGSEA.csv", stringsAsFactors = FALSE)

# 构建 gene_modules：每个GO term 对应一个基因集
gene_modules <- list()
for (term in unique(gene_set_df$Description)) {
  genes <- gene_set_df %>% filter(Description == term) %>% pull(geneID)
  gene_modules[[term]] <- unique(unlist(strsplit(genes, "/")))
}

# 提取表达矩阵
expr_matrix <- GetAssayData(seurat_obj, slot = "data")

# 为每个簇计算 ssGSEA 打分
cluster_ssgsea_scores <- list()
for (cl in unique(seurat_obj$seurat_clusters)) {
  cluster_cells <- WhichCells(seurat_obj, idents = cl)
  cluster_expr_matrix <- expr_matrix[, cluster_cells]
  
  gsvaPar <- ssgseaParam(
    exprData = cluster_expr_matrix,
    geneSets = gene_modules,
    normalize = TRUE
  )
  
  ssgsea_scores <- gsva(gsvaPar, verbose = FALSE)
  cluster_ssgsea_scores[[as.character(cl)]] <- ssgsea_scores
}

# 构建通路×cluster打分矩阵
all_go_terms <- names(gene_modules)
heatmap_matrix <- matrix(NA, nrow = length(all_go_terms), ncol = length(cluster_ssgsea_scores))

for (i in seq_along(cluster_ssgsea_scores)) {
  cluster_name <- names(cluster_ssgsea_scores)[i]
  cluster_score <- cluster_ssgsea_scores[[cluster_name]]
  current_go_terms <- rownames(cluster_score)
  common_go_terms <- intersect(all_go_terms, current_go_terms)
  
  if (length(common_go_terms) > 0) {
    avg_scores <- rowMeans(cluster_score[common_go_terms, , drop = FALSE], na.rm = TRUE)
    heatmap_matrix[match(common_go_terms, all_go_terms), i] <- avg_scores
  }
}

heatmap_matrix[is.na(heatmap_matrix)] <- 0
colnames(heatmap_matrix) <- names(cluster_ssgsea_scores)
rownames(heatmap_matrix) <- all_go_terms

# 绘制热图
pheatmap(heatmap_matrix,
         cluster_rows = FALSE,
         cluster_cols = TRUE,
         scale = "row",
         show_rownames = TRUE,
         show_colnames = TRUE,
         color = colorRampPalette(c("blue", "white", "red"))(100),
         main = "ssGSEA Score Heatmap for Clusters")



 # 将 heatmap_matrix 转换为 data.frame
# heatmap_matrix_df <- as.data.frame(heatmap_matrix)



# 保存为 CSV 文件
# write.csv(heatmap_matrix_df, "../Rdata/ssgsea_cluster_heatmap_matrix.csv", row.names = TRUE)
