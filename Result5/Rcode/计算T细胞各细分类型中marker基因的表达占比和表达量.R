setwd(dirname(rstudioapi::getActiveDocumentContext()$path))
)
# setwd("The actual code path")


rm(list = ls())

library(Seurat)


tcell_obj1 <- readRDS("../Rdata/Tcell_annotated_obj.rds")
expr_mat <- GetAssayData(tcell_obj1, assay = "RNA", layer = "data")  # log-normalized counts
meta_data <- tcell_obj1@meta.data


marker_file <- "../Rdata/T细胞细分亚群各标记基因占比.csv"
marker_data <- read.csv(marker_file, check.names = FALSE)


ordered_celltypes <- marker_data[[1]]
genes <- colnames(marker_data)[-1]


compute_expr_summary <- function(expr_matrix, meta_data, marker_data, ordered_celltypes, genes) {
  expr_ratio <- marker_data
  expr_avg <- marker_data
  
  for (i in seq_along(ordered_celltypes)) {
    celltype <- ordered_celltypes[i]
    cell_names <- rownames(meta_data)[meta_data$subtype == celltype]
    
    if (length(cell_names) == 0) {
      expr_ratio[i, -1] <- NA
      expr_avg[i, -1] <- NA
      next
    }
    
    expr_subset <- expr_matrix[genes, cell_names, drop = FALSE]
    expr_ratio[i, -1] <- Matrix::rowMeans(expr_subset > 0)
    expr_avg[i, -1] <- Matrix::rowMeans(expr_subset)
  }
  
  return(list(ratio = expr_ratio, avg = expr_avg))
}


result_all <- compute_expr_summary(expr_mat, meta_data, marker_data, ordered_celltypes, genes)

write.csv(result_all$ratio, "../Rdata/T细胞各细分类型中标记基因的表达占比.csv", row.names = FALSE)
write.csv(result_all$avg,   "../Rdata/T细胞各细分类型中标记基因的平均表达值.csv", row.names = FALSE)

