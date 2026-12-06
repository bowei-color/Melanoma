setwd(dirname(rstudioapi::getActiveDocumentContext()$path))

# setwd("The actual code path")

rm(list = ls())


library(monocle)
library(ggplot2)


cds <- readRDS("../Rdata/cd8_monocle2_revise.rds")


pseudo_df <- data.frame(
  Pseudotime = pData(cds)$Pseudotime,
  Group = pData(cds)$group
)


pseudo_df <- pseudo_df[!is.na(pseudo_df$Pseudotime), ]


p <- ggplot(pseudo_df, aes(x = Pseudotime, fill = Group)) +
  geom_density(alpha = 0.6) +
  labs(title = "Pseudotime Density Distribution by Group",
       x = "Pseudotime", y = "Density") +
  theme_minimal(base_size = 16) +
  scale_fill_manual(values = c("AM" = "#1f77b4", "CM" = "#ff7f0e"))

head(pData(cds)[order(pData(cds)$Pseudotime), c("Pseudotime", "group", "subtype", "sample")])

ggsave("../Figure/AM和CMCD8+T细胞的拟时序密度分布曲线图.pdf", plot=p, width = 12, height = 12, dpi = 600)
write.csv(pseudo_df, "../Rdata/AM和CMCD8+T细胞的时序密度分布曲线数据.csv", row.names = FALSE)
