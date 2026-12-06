
setwd(dirname(rstudioapi::getActiveDocumentContext()$path))

# setwd("The actual code path")

rm(list = ls())

library(Seurat)


seurat_obj <- readRDS("../Rdata/seurat_annotated_obj.rds")

head(seurat_obj)


meta_data <- seurat_obj@meta.data
celltype_counts <- meta_data %>%
  group_by(sample = sample, celltype = celltype) %>%  
  summarise(count = n(), .groups = "drop") %>%
  tidyr::pivot_wider(names_from = celltype, values_from = count, values_fill = 0)
write.csv(celltype_counts, file = "../Rdata/每个样本中各细胞类型的细胞数量.csv", row.names = FALSE)
