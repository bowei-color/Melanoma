setwd(dirname(rstudioapi::getActiveDocumentContext()$path))

# setwd("The actual code path")


rm(list = ls())

library(Seurat)
library(dplyr)


tcell_obj <- readRDS("../Rdata/Tcell_annotated_obj.rds")


tcell_subset <- subset(tcell_obj, subset = subtype %in% c("Naive CD8+ T", "Cytotoxic CD8+ T", "Exhausted CD8+ T"))

meta <- tcell_subset@meta.data

cell_count <- meta %>%
  group_by(group, subtype) %>%
  summarise(n = n(), .groups = "drop")


cell_ratio <- cell_count %>%
  group_by(group) %>%
  mutate(ratio = n / sum(n)) %>%
  arrange(group, subtype)

write.csv(cell_ratio, "../Rdata/CD8_T细胞亚群中_AM_CM占比统计.csv", row.names = FALSE)
saveRDS(tcell_subset, file = "../Rdata/CD8T_obj.rds")





