setwd(dirname(rstudioapi::getActiveDocumentContext()$path))
# setwd("The actual code path")

rm(list = ls())

library(Seurat)

seurat_obj <- readRDS("../Rdata/seurat_annotated_obj.rds")

head(seurat_obj)

meta_data <- seurat_obj@meta.data
celltype_counts <- meta_data %>%
  group_by(sample = celltype, celltype = group) %>%
  summarise(count = n(), .groups = "drop") %>%
  tidyr::pivot_wider(names_from = celltype, values_from = count, values_fill = 0)

write.csv(celltype_counts, file = "../Rdata/每种细胞类型中每个分组的细胞数量.csv", row.names = FALSE)






