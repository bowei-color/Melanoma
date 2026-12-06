
rm(list = ls())

library(Seurat)
library(ggplot2)
library(dplyr)
library(readr)
library(tidyr)
library(stringr)



# 自定义颜色
celltype_colors <- c(
  "TCells"        = "#e44a34",
  "BCells"        = "#48b9d3",
  "MPs"           = "#1f9f85",
  "Keratinocytes" = "#375287",
  "Melanocytes"   = "#ef9a7e",
  "Fibroblasts"   = "#8490b3",
  "LECs"          = "#92cebf",
  "VascularECs"   = "#db0a17",
  "MastCells"     = "#7c5f45",
  "SGCs"          = "#cccccc",
  "SMCs"          = "#ba8a83",
  "SchwannCells"  = "#24abac",
  "Adipocytes"    = "#2e7987"
)


seurat_merged <- readRDS("../Rdata/seurat_integrated.rds")



mapping_df <- read_csv("../Rdata/细胞类型与簇对应关系.csv")
mapping_long <- mapping_df %>%
  mutate(cluster = str_remove_all(cluster, '\\\\"')) %>%        # 移除转义引号 \" 
  mutate(cluster = str_remove_all(cluster, '"')) %>%            # 再移除普通引号 "
  separate_rows(cluster, sep = ",") %>%                         # 拆分为多行
  mutate(cluster = str_trim(cluster)) %>%                       # 去除多余空格
  mutate(cluster = as.character(as.integer(cluster)))           # 变为字符编号


DimPlot(seurat_merged, reduction = "umap", group.by = "seurat_clusters", label = TRUE)
DimPlot(seurat_merged, reduction = "umap", group.by = "group")
DimPlot(seurat_merged, reduction = "umap", group.by = "sample", label = TRUE)

Idents(seurat_merged) <- "seurat_clusters"
seurat_merged$celltype <- mapping_long$cell_type[match(as.character(Idents(seurat_merged)), mapping_long$cluster)]

# 保存注释结果
saveRDS(seurat_merged, file = "../Rdata/seurat_annotated_obj.rds")


# UMAP 可视化
DimPlot(seurat_merged, group.by = "celltype", label = FALSE)


umap_df <- as.data.frame(Embeddings(seurat_merged, "umap"))
colnames(umap_df) <- c("UMAP_1", "UMAP_2")
umap_df$celltype <- seurat_merged$celltype

p <- ggplot(umap_df, aes(x = UMAP_1, y = UMAP_2, color = celltype)) +
  geom_point(size = 0.5, alpha = 0.8) +
  scale_color_manual(values = celltype_colors) +
  labs(title = "", x = "UMAP_1", y = "UMAP_2") +
  guides(color = guide_legend(override.aes = list(size = 4))) +
  theme_minimal(base_size = 14) +
  theme(
    axis.line = element_line(color = "black", size = 0.8),
    axis.ticks = element_line(color = "black"),
    axis.text = element_text(size = 14, color = "black"),
    axis.title = element_text(size = 14),
    panel.grid = element_blank(),
    legend.title = element_text(size = 14),
    legend.text = element_text(size = 14),
    legend.key = element_blank()
  )

# 保存画UMAP图所需数据

umap_reslut <- as.data.frame(Embeddings(seurat_merged, "umap"))
colnames(umap_reslut) <- c("UMAP_1", "UMAP_2")


umap_reslut$celltype <- seurat_merged$celltype
umap_reslut$cluster <- Idents(seurat_merged)
umap_reslut$group <- seurat_merged$group
umap_reslut$sample <- seurat_merged$sample

# 保存为 CSV 文件
write.csv(umap_reslut, "../Pydata/画肢端和皮肤黑色素瘤UMAP的数据.csv", row.names = FALSE)


