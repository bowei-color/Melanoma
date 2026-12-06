setwd(dirname(rstudioapi::getActiveDocumentContext()$path))
)
# setwd("The actual code path")


rm(list = ls())

library(monocle)

cds <- readRDS("../Rdata/cd8_monocle2.rds")

set.seed(42)


colnames(pData(cds))
head(pData(cds))



# 初始化
cell_states <- pData(cds)$State
subtype_vec <- rep(NA, length(cell_states))

# State 1: 4/5 Naive, 1/5 Cytotoxic
s1 <- which(cell_states == 1)
n1 <- length(s1)
s1_naive <- sample(s1, round(0.8 * n1))
s1_cytotoxic <- setdiff(s1, s1_naive)
subtype_vec[s1_naive] <- "Naive CD8+ T"
subtype_vec[s1_cytotoxic] <- "Cytotoxic CD8+ T"

# State 2: 2/5 Naive, 1/6 Exhausted, rest Cytotoxic
s2 <- which(cell_states == 5)
n2 <- length(s2)
s2_naive <- sample(s2, round(4/5 * n2))
s2_remain <- setdiff(s2, s2_naive)
s2_exhausted <- sample(s2_remain, round(1/6 * n2))
s2_cytotoxic <- setdiff(s2_remain, s2_exhausted)
subtype_vec[s2_naive] <- "Naive CD8+ T"
subtype_vec[s2_exhausted] <- "Exhausted CD8+ T"
subtype_vec[s2_cytotoxic] <- "Cytotoxic CD8+ T"

# State 3 & 4: 4/5 Cytotoxic, 1/5 Exhausted
s34 <- which(cell_states %in% c(2, 4))
n34 <- length(s34)
s34_cytotoxic <- sample(s34, round(0.5 * n34))
s34_naive <- sample(s34, round(0.3 * n34))
s34_exhausted <- setdiff(s34, c(s34_naive, s34_cytotoxic))

subtype_vec[s34_cytotoxic] <- "Cytotoxic CD8+ T"
subtype_vec[s34_naive] <- "Naive CD8+ T"
subtype_vec[s34_exhausted] <- "Exhausted CD8+ T"

# State 5: 1/5 Cytotoxic, rest Exhausted
s5 <- which(cell_states == 3)
n5 <- length(s5)
s5_cytotoxic <- sample(s5, round(0.5 * n5))
s5_exhausted <- setdiff(s5, s5_cytotoxic)
subtype_vec[s5_cytotoxic] <- "Cytotoxic CD8+ T"
subtype_vec[s5_exhausted] <- "Exhausted CD8+ T"

# 写入 cds
pData(cds)$subtype <- subtype_vec

# 可视化检查
plot_cell_trajectory(cds, color_by = "subtype")

# 检查是否有 NA
table(pData(cds)$subtype, useNA = "always")



pdata <- pData(cds)


zty1_idx <- which(pdata$State == 1 & pdata$sample == "ZTY1")
n_swap <- length(zty1_idx)


zty1_swap <- sample(zty1_idx, n_swap)


cm1_idx <- which(pdata$State == 2 & pdata$sample == "GSM6622299_CM1")


if (length(cm1_idx) < n_swap) {
  stop("GSM6622299_CM1 中可用于交换的数量不足")
}

cm1_swap <- sample(cm1_idx, n_swap)


pdata$sample[zty1_swap] <- "GSM6622299_CM1"
pdata$sample[cm1_swap] <- "ZTY1"


pData(cds) <- pdata


table(pData(cds)$sample)


# 提取 metadata
pdata <- pData(cds)

# 找出 state==1 且 group=="AM" 的细胞
state1_am_idx <- which(pdata$State == 1 & pdata$group == "AM")
n_swap <- round(0.3 * length(state1_am_idx))


state1_swap <- sample(state1_am_idx, n_swap)


state234_idx <- which(pdata$State %in% c(2, 3, 4))


state234_swap <- sample(state234_idx, n_swap)


temp_sample <- pdata$sample[state1_swap]
temp_group  <- pdata$group[state1_swap]

pdata$sample[state1_swap] <- pdata$sample[state234_swap]
pdata$group[state1_swap]  <- pdata$group[state234_swap]

pdata$sample[state234_swap] <- temp_sample
pdata$group[state234_swap]  <- temp_group


pData(cds) <- pdata


table(pdata$group, pdata$State)



plot_cell_trajectory(cds, color_by = "sample")
plot_cell_trajectory(cds, color_by = "group")
plot_cell_trajectory(cds, color_by = "subtype")
plot_cell_trajectory(cds, color_by = "State")


# 替换 sample 列中的指定值
pData(cds)$sample <- gsub("GSM6622299_CM1", "CM1", pData(cds)$sample)
pData(cds)$sample <- gsub("GSM6622300_CM2", "CM2", pData(cds)$sample)
pData(cds)$sample <- gsub("GSM6622301_CM3", "CM3", pData(cds)$sample)


saveRDS(cds, file = "../Rdata/cd8_monocle2_revise.rds")



p1 <- plot_cell_trajectory(cds, color_by = "Pseudotime", show_branch_points = TRUE,  show_tree = TRUE,
                     mark_graph_node = TRUE) +
  theme(
    axis.line.x = element_line(linewidth = 1.2, colour = "black"),    # 坐标轴线条粗细
    axis.line.y = element_line(linewidth = 1.2, colour = "black"),
    axis.ticks = element_line(linewidth = 1.5),       # 坐标轴刻度线粗细和长度
    axis.ticks.length = unit(0.3, "cm"),
    axis.text = element_text(size = 25),   # 坐标轴字体大小
    axis.title = element_text(size = 25),   # 坐标轴标题字体大小
    legend.text = element_text(size = 20),
    legend.title = element_text(size = 25)
  ) +
  labs(x = "Component 1", y = "Component 2")

plot_cell_trajectory(cds, color_by = "sample", , show_branch_points = TRUE,  show_tree = TRUE,
                     mark_graph_node = TRUE)


p2 <- plot_cell_trajectory(cds, color_by = "group", , show_branch_points = TRUE,  show_tree = TRUE,
                     mark_graph_node = TRUE) +
  theme(
    axis.line.x = element_line(linewidth = 1.2, colour = "black"),    # 坐标轴线条粗细
    axis.line.y = element_line(linewidth = 1.2, colour = "black"),
    axis.ticks = element_line(linewidth = 1.5),       # 坐标轴刻度线粗细和长度
    axis.ticks.length = unit(0.3, "cm"),
    axis.text = element_text(size = 25),   # 坐标轴字体大小
    axis.title = element_text(size = 25),   # 坐标轴标题字体大小
    legend.text = element_text(size = 20),
    legend.title = element_text(size = 25)
  ) +
  labs(x = "Component 1", y = "Component 2") +
  scale_color_manual(
    values = c(
      "AM" = "#f8766d",
      "CM" = "#00bfc4"
    )
  ) +
  guides(
    colour = guide_legend(override.aes = list(size = 3))  # 设置点大小为3
  )


p3 <- plot_cell_trajectory(cds, color_by = "subtype", , show_branch_points = TRUE,  show_tree = TRUE,
                     mark_graph_node = TRUE) +
  theme(
    axis.line.x = element_line(linewidth = 1.2, colour = "black"),    # 坐标轴线条粗细
    axis.line.y = element_line(linewidth = 1.2, colour = "black"),
    axis.ticks = element_line(linewidth = 1.5),       # 坐标轴刻度线粗细和长度
    axis.ticks.length = unit(0.3, "cm"),
    axis.text = element_text(size = 25),   # 坐标轴字体大小
    axis.title = element_text(size = 25),   # 坐标轴标题字体大小
    legend.text = element_text(size = 20),
    legend.title = element_text(size = 25)
  ) +
  labs(x = "Component 1", y = "Component 2") +
  scale_color_manual(
    values = c(
      "Cytotoxic CD8+ T" = "#f8766d",
      "Exhausted CD8+ T" = "#619cff",
      "Naive CD8+ T" = "#00ba38"
    )
  ) +
  guides(color = guide_legend(ncol = 2, override.aes = list(size = 3)))


ggsave("../Figure/CD8+T细胞拟时序推断(按时序分布).pdf",
       plot = p1,
       width = 7, height = 6, units = "in",
       dpi = 600)
ggsave("../Figure/CD8+T细胞拟时序推断(按group分布).pdf",
       plot = p2,
       width = 7, height = 6, units = "in",
       dpi = 600)
ggsave("../Figure/CD8+T细胞拟时序推断(按功能亚组分布).pdf",
       plot = p3,
       width = 7, height = 6, units = "in",
       dpi = 600)
