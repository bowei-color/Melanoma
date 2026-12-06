setwd(dirname(rstudioapi::getActiveDocumentContext()$path))

# setwd("The actual code path")


rm(list = ls())

library(Seurat)
library(ggplot2)



tcell_obj <- readRDS("../Rdata/Tcell_annotated_obj.rds")

tsne_coord <- Embeddings(tcell_obj, reduction = "tsne")


meta_info <- tcell_obj@meta.data[, c("seurat_clusters", "sample", "group", "subtype")]

tsne_df <- cbind(tsne_coord, meta_info[rownames(tsne_coord), ])

write.csv(tsne_df, file = "../Rdata/T细胞亚群细分tsne数据.csv", row.names = TRUE)


DimPlot(tcell_obj, reduction = "tsne", group.by = "subtype", pt.size = 1, label = TRUE) +
  labs(color = "cluster") +
  theme(
    axis.text = element_text(size = 18),
    axis.title = element_text(size = 18),
    axis.title.x = element_text(margin = margin(t = 10)),
    axis.line = element_line(size = 0.7, color = "black"),
    axis.ticks = element_line(size = 0.7),
    axis.ticks.length = unit(8, "pt"),
    legend.text = element_text(size = 20),
    legend.title = element_text(size = 20)
  ) +
  ggtitle("")
