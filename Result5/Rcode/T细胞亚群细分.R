setwd(dirname(rstudioapi::getActiveDocumentContext()$path))

# setwd("The actual code path")


rm(list = ls())

library(Seurat)
library(dplyr)

seurat_obj <- readRDS("../../Result1/Rdata/seurat_annotated_obj.rds")
tcell_obj1 <- subset(seurat_obj, subset = celltype == "TCells")
tcell_obj <- tcell_obj1
raw_counts <- GetAssayData(tcell_obj, assay = "RNA",  layer = "counts")
tcell_obj[["RNA"]] <- CreateAssayObject(counts = raw_counts)
DefaultAssay(tcell_obj) <- "RNA"
tcell_obj <- NormalizeData(tcell_obj)
tcell_obj <- FindVariableFeatures(tcell_obj, selection.method = "vst", nfeatures = 2000)
tcell_obj <- ScaleData(tcell_obj)
tcell_obj <- RunPCA(tcell_obj)

tcell_obj <- FindNeighbors(tcell_obj, dims = 1:20)
tcell_obj <- FindClusters(tcell_obj, resolution = 0.8)
tcell_obj <- RunUMAP(tcell_obj, dims = 1:20)
tcell_obj <- RunTSNE(tcell_obj, dims = 1:20)


mapping_df <- read_csv("../Rdata/T细胞细分类型与簇的对应关系.csv")
mapping_long <- mapping_df %>%
  mutate(cluster = str_remove_all(cluster, '\\\\"')) %>%        
  mutate(cluster = str_remove_all(cluster, '"')) %>%          
  separate_rows(cluster, sep = ",") %>%                         
  mutate(cluster = str_trim(cluster)) %>%                       
  mutate(cluster = as.character(as.integer(cluster)))          

tcell_obj$subtype <- mapping_long$cell_type[match(as.character(Idents(tcell_obj)), mapping_long$cluster)]


saveRDS(tcell_obj, file = "../Rdata/Tcell_annotated_obj.rds")

tcell_obj <- readRDS("../Rdata/Tcell_annotated_obj.rds")

DimPlot(tcell_obj, reduction="umap", group.by = "subtype", pt.size = 1, label = "TRUE")
DimPlot(tcell_obj, reduction="umap", group.by = "seurat_clusters", pt.size = 1, label = "TRUE")
DimPlot(tcell_obj, reduction="tsne", group.by = "subtype", pt.size = 1)
DimPlot(tcell_obj, reduction="tsne", group.by = "sample", pt.size = 1)

markers <- FindAllMarkers(tcell_obj, only.pos = TRUE, min.pct = 0.25, logfc.threshold = 0.25)
write.csv(markers, file = "../Rdata/Tcell_cluster_markers.csv", row.names = FALSE)











