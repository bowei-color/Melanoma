setwd(dirname(rstudioapi::getActiveDocumentContext()$path))

# setwd("The actual code path")

rm(list = ls())


library(Seurat)
library(ggplot2)


seurat_obj <- readRDS("../Rdata/melanocyte_subgroup_clusters.rds")

tsne_coord <- Embeddings(seurat_obj, reduction = "tsne")



meta_info <- seurat_obj@meta.data[, c("seurat_clusters", "sample", "group", "subgroup")]

tsne_df <- cbind(tsne_coord, meta_info[rownames(tsne_coord), ])

write.csv(tsne_df, file = "../Rdata/黑色素细胞亚群细分tsne数据.csv", row.names = TRUE)


