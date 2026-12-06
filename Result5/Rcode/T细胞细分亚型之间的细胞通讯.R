setwd(dirname(rstudioapi::getActiveDocumentContext()$path))
)
# setwd("The actual code path")


rm(list = ls())

# if (!requireNamespace("devtools", quietly = TRUE)) install.packages("devtools")
# devtools::install("E:/工作/软件/安装包/CellChat-master")



library(Seurat)
library(dplyr)
library(CellChat)
library(patchwork)
library(ggplot2)
library(grid)

tcell_obj <- readRDS("../Rdata/Tcell_annotated_obj.rds")
CellChatDB <- CellChatDB.human

am_obj <- subset(tcell_obj, subset = group == "AM")
cm_obj <- subset(tcell_obj, subset = group == "CM")

build_cellchat <- function(obj) {
  Idents(obj) <- "subtype"
  cellchat <- createCellChat(object = obj, group.by = "subtype")
  cellchat@DB <- CellChatDB.human
  cellchat <- subsetData(cellchat)
  cellchat <- identifyOverExpressedGenes(cellchat)
  cellchat <- identifyOverExpressedInteractions(cellchat)
  cellchat <- computeCommunProb(cellchat)
  cellchat <- filterCommunication(cellchat, min.cells = 10)
  cellchat <- computeCommunProbPathway(cellchat)
  cellchat <- aggregateNet(cellchat)
  return(cellchat)
}


cellchat_am <- build_cellchat(am_obj)
cellchat_cm <- build_cellchat(cm_obj)


# 可视化CM组通讯
cd8_subtypes <- c("Naive CD8+ T", "Cytotoxic CD8+ T", "Exhausted CD8+ T")

# Exhausted CD8+ T 作为接收者
netVisual_bubble(cellchat_cm, sources.use = NULL, targets.use = "Exhausted CD8+ T", remove.isolate = TRUE)

# Cytotoxic CD8+ T 作为发送者
netVisual_bubble(cellchat_cm, sources.use = "Cytotoxic CD8+ T", targets.use = NULL, remove.isolate = TRUE)

# 整体交互网络圈图
pdf("../Figure/CM中细胞间通讯交互网络图.pdf", width = 12, height = 12)
netVisual_circle(
  cellchat_cm@net$count,
  vertex.weight = rowSums(cellchat_cm@net$count),
  weight.scale = TRUE,
  label.edge = FALSE,
  title.name = "",
  vertex.label.cex = 3.5    # 控制字体大小
)
grid.text("CM", x = 0.5, y = 0.95, gp = gpar(fontsize = 45))
dev.off()

# 可视化AM组通讯

netVisual_bubble(cellchat_am, sources.use = NULL, targets.use = "Exhausted CD8+ T", remove.isolate = TRUE)
netVisual_bubble(cellchat_am, sources.use = "Cytotoxic CD8+ T", targets.use = NULL, remove.isolate = TRUE)
pdf("../Figure/AM中细胞间通讯交互网络图.pdf", width = 12, height = 12)
netVisual_circle(
  cellchat_am@net$count, 
  vertex.weight = rowSums(cellchat_am@net$count),
  weight.scale = TRUE, 
  label.edge = FALSE, 
  title.name = "",
  vertex.label.cex = 3.5)
grid::grid.text("AM", x = 0.5, y = 0.95, gp = gpar(fontsize = 45))
dev.off()


# AM vs CM 通讯模式差异对比分析
object.list <- list(AM = cellchat_am, CM = cellchat_cm)
cellchat_merged <- mergeCellChat(object.list, add.names = names(object.list))

# 比较整体交互数量
compareInteractions(cellchat_merged, show.legend = FALSE, group = c(1, 2))

# 比较每个细胞类型对的通讯强度差异
compareInteractions(cellchat_merged, show.legend = FALSE, group = c(1, 2), measure = "weight")
# 差异可视化
netVisual_diffInteraction(cellchat_merged, weight.scale = TRUE)

# 指定某通路对比（如PD-L1, IFNG, TGFB）
# netVisual_diffSignaling(cellchat_merged, signaling = "IFN-II", sources.use = cd8_subtypes)

# 输出通路与配体-受体分析表格
# df_am <- subsetCommunication(cellchat_am)
# df_cm <- subsetCommunication(cellchat_cm)
# write.csv(df_am, "../result/am_cellchat_communication.csv", row.names = FALSE)
# write.csv(df_cm, "../result/cm_cellchat_communication.csv", row.names = FALSE)


interaction_count_am <- sum(cellchat_am@net$count)
interaction_count_cm <- sum(cellchat_cm@net$count)

interaction_count_df <- data.frame(
  group = c("AM", "CM"),
  interaction_count = c(interaction_count_am, interaction_count_cm)
)

write.csv(interaction_count_df, "../Rdata/AM和CM中通讯事件数量统计.csv", row.names = FALSE)


interaction_strength_am <- sum(cellchat_am@net$weight, na.rm = TRUE)
interaction_strength_cm <- sum(cellchat_cm@net$weight, na.rm = TRUE)

interaction_strength_df <- data.frame(
  group = c("AM", "CM"),
  interaction_strength = c(interaction_strength_am, interaction_strength_cm)
)

write.csv(interaction_strength_df, "../Rdata/AM和CM中通讯强度统计.csv", row.names = FALSE)


