# ============================================================
# AJPH-READY PRAMS CAUSAL PIPELINE (C-section vs Vaginal)
#   - 5 outcomes: Infant death, PROM, Transfer, Birth defect, Previous live births
#   - Serial ID (no identifiers)
#   - TRAIN/TEST PS evaluation (logloss, brier, confusion)
#   - Overlap + weight diagnostics
#   - Balance (absolute SMD) via SPARSE matrix (memory-safe)
#   - Love plot: before vs IPTW + trimming sensitivity
#   - PS importance (readable labels from HAVEN/codebook)
#   - Optional: X-learner CATE for all 5 outcomes + exports
# ============================================================

setwd("C:/Users/ea07407/OneDrive - Georgia Southern University/DrPH/ML PRAMS")

# -----------------------------
# 0) Packages
# -----------------------------
library(haven)
library(tidyverse)
library(Matrix)
library(forcats)
library(xgboost)
library(ggplot2)

# -----------------------------
# 1) Housekeeping: folders
# -----------------------------
dir.create("tables",  showWarnings = FALSE)
dir.create("figures", showWarnings = FALSE)
dir.create("exports", showWarnings = FALSE)

# -----------------------------
# 2) Load data + build label map from SAV (codebook labels)
# -----------------------------
# (If you want to confirm file name:)
# list.files(pattern = "\\.sav$", ignore.case = TRUE)

prams <- read_sav("PRAMS 2016-2020.sav")

# Variable labels directly from the SAV file (usually matches codebook)
var_label_map <- sapply(prams, function(x) attr(x, "label"))
var_label_map <- as.character(var_label_map)
names(var_label_map) <- names(prams)
var_label_map[is.na(var_label_map) | var_label_map == ""] <- names(var_label_map)[is.na(var_label_map) | var_label_map == ""]

safe_label <- function(varname, label_map = var_label_map) {
  if (!is.null(names(label_map)) && varname %in% names(label_map)) return(unname(label_map[varname]))
  varname
}

# "Pretty" feature labels for one-hot columns coming from model.matrix
# Strategy:
#   - find the longest variable name that is a prefix of the column name
#   - label that base variable using codebook label
#   - keep the suffix (often the factor level) and make it readable
pretty_feature <- function(feat, base_vars, label_map = var_label_map) {
  base_vars <- base_vars[order(nchar(base_vars), decreasing = TRUE)]
  base <- base_vars[startsWith(feat, base_vars)][1]
  if (is.na(base) || is.null(base)) return(feat)
  
  base_lab <- safe_label(base, label_map)
  
  suffix <- substring(feat, nchar(base) + 1)
  suffix <- gsub("^\\:|^\\_|^\\.", "", suffix)
  suffix <- gsub("\\.", " ", suffix)         # model.matrix uses dots a lot
  suffix <- gsub("\\s+", " ", suffix)
  suffix <- trimws(suffix)
  
  if (nchar(suffix) == 0) return(base_lab)
  paste0(base_lab, " [", suffix, "]")
}

pretty_features <- function(feats, base_vars, label_map = var_label_map) {
  vapply(feats, pretty_feature, FUN.VALUE = character(1), base_vars = base_vars, label_map = label_map)
}

# -----------------------------
# 3) Drop identifiers early + create serial ID
# -----------------------------
prams <- prams %>%
  mutate(ID_serial = row_number()) %>%
  select(-any_of("ID"))   # drop original ID if present

# -----------------------------
# 4) Define treatment + 5 outcomes (0/1)
# -----------------------------
prams_clean <- prams %>%
  mutate(
    # Treatment: C-section = 1, Vaginal = 0
    T_cs = case_when(
      DEL_1CS == 2 | DEL_RCS == 2 ~ 1L,
      DEL_VAG == 2                ~ 0L,
      TRUE                        ~ NA_integer_
    ),
    
    # Outcomes (keep as 0/1)
    Y_babydead = case_when(
      BABYDEAD == 2 ~ 1L,
      BABYDEAD == 1 ~ 0L,
      TRUE          ~ NA_integer_
    ),
    Y_abnor = case_when(          # PROM
      MM_PROM == 1 ~ 1L,
      MM_PROM == 2 ~ 0L,
      TRUE         ~ NA_integer_
    ),
    Y_transfer = case_when(
      MAT_TRAN == 1 ~ 1L,
      MAT_TRAN == 2 ~ 0L,
      TRUE          ~ NA_integer_
    ),
    Y_defect = case_when(         # Birth defect
      DEFECT == 1 ~ 1L,
      DEFECT == 2 ~ 0L,
      TRUE        ~ NA_integer_
    ),
    Y_prekids = case_when(        # Previous live births (binary from PRE_KIDS_RAW)
      PRE_KIDS_RAW == 1 ~ 1L,
      PRE_KIDS_RAW == 2 ~ 0L,
      TRUE              ~ NA_integer_
    )
  )

treat_var  <- "T_cs"
outcomes   <- c("Y_babydead", "Y_abnor", "Y_transfer", "Y_defect", "Y_prekids")
weight_var <- "WTANAL"

outcome_title <- function(y) {
  # Give AJPH-friendly titles (prefer codebook labels when present)
  # These Y_* variables are derived, so we hard-label them cleanly:
  c(
    Y_babydead = "Infant death",
    Y_abnor    = "PROM (ruptured membranes)",
    Y_transfer = "Mother transferred",
    Y_defect   = safe_label("DEFECT", var_label_map),
    Y_prekids  = safe_label("PRE_KIDS_RAW", var_label_map)
  )[y] %>% as.character()
}

# -----------------------------
# 5) Baseline covariates only (exclude post-treatment + treatment components)
# -----------------------------
exclude_vars <- c(
  "ID_serial",
  treat_var, outcomes, weight_var,
  
  # raw sources of derived outcomes (post-treatment / outcome fields)
  "BABYDEAD", "MM_PROM", "MAT_TRAN", "DEFECT", "PRE_KIDS_RAW",
  
  # treatment definition components
  "DEL_1CS", "DEL_RCS", "DEL_VAG",
  
  # other clearly post-delivery variables (if present)
  "GRAM_NAPHSIS", "GEST_WK_NAPHSIS", "LGA", "SGA_10", "SGA_2SD",
  "MACROSOMIA", "BRSTFED", "TRANS"
)

candidate_vars <- prams_clean %>%
  select(-any_of(exclude_vars)) %>%
  names()

df_model <- prams_clean %>%
  select(any_of(c("ID_serial", treat_var, outcomes, candidate_vars, weight_var)))

# Convert HAVEN labelled to factors with value labels (more human-readable)
df_model <- df_model %>%
  mutate(
    across(where(haven::is.labelled), haven::as_factor),
    across(where(is.character), as.factor),
    !!treat_var := as.integer(.data[[treat_var]])
  )

candidate_vars <- df_model %>%
  select(-any_of(c("ID_serial", treat_var, outcomes, weight_var))) %>%
  names()

# -----------------------------
# 6) Simple imputation
# -----------------------------
df_model <- df_model %>%
  mutate(
    across(
      all_of(candidate_vars),
      ~ if (is.numeric(.x)) {
        if (all(is.na(.x))) .x else replace(.x, is.na(.x), median(.x, na.rm = TRUE))
      } else if (is.factor(.x)) {
        fct_na_value_to_level(.x, level = "Missing")
      } else {
        .x
      }
    )
  )

# -----------------------------
# 7) Sparse one-hot encoding + rarity filtering
# -----------------------------
X_raw <- df_model %>% select(all_of(candidate_vars))

na_all <- sapply(X_raw, function(z) all(is.na(z)))
X_raw  <- X_raw[, !na_all, drop = FALSE]

X_sparse <- sparse.model.matrix(~ . - 1, data = X_raw)

min_nonzero <- 50
col_counts  <- colSums(X_sparse != 0)
keep_cols   <- which(col_counts >= min_nonzero)
X_sparse    <- X_sparse[, keep_cols, drop = FALSE]

# -----------------------------
# 8) Analytic sample (non-missing treatment, positive weights)
# -----------------------------
T_vec <- df_model[[treat_var]]
W_vec <- if (weight_var %in% names(df_model)) df_model[[weight_var]] else rep(1, nrow(df_model))

analytic_idx <- which(!is.na(T_vec) & !is.na(W_vec) & W_vec > 0)

df_analytic <- df_model[analytic_idx, ] %>%
  mutate(
    T_cs   = T_vec[analytic_idx],
    WTANAL = W_vec[analytic_idx]
  )

X_a <- X_sparse[analytic_idx, , drop = FALSE]
T_a <- T_vec[analytic_idx]
W_a <- W_vec[analytic_idx]

cat("Analytic N:", nrow(df_analytic), "\n")

# ============================================================
# 9) TRAIN/TEST split (PS performance supplement)
# ============================================================
set.seed(123)
nA <- nrow(df_analytic)
train_idx <- sample(seq_len(nA), size = floor(0.70 * nA))
test_idx  <- setdiff(seq_len(nA), train_idx)

X_tr <- X_a[train_idx, , drop = FALSE]
X_te <- X_a[test_idx,  , drop = FALSE]
T_tr <- T_a[train_idx]
T_te <- T_a[test_idx]
W_tr <- W_a[train_idx]
W_te <- W_a[test_idx]

# ============================================================
# 10) Metrics helpers (weighted)
# ============================================================
logloss_w <- function(y, p, w) {
  eps <- 1e-15
  p <- pmin(pmax(p, eps), 1 - eps)
  weighted.mean(-(y * log(p) + (1 - y) * log(1 - p)), w, na.rm = TRUE)
}

brier_w <- function(y, p, w) {
  weighted.mean((p - y)^2, w, na.rm = TRUE)
}

confusion_metrics <- function(y, p, w = NULL, thr = 0.5) {
  if (is.null(w)) w <- rep(1, length(y))
  keep <- which(!is.na(y) & !is.na(p) & !is.na(w))
  y <- y[keep]; p <- p[keep]; w <- w[keep]
  pred <- ifelse(p >= thr, 1L, 0L)
  
  TP <- sum(pred == 1 & y == 1)
  TN <- sum(pred == 0 & y == 0)
  FP <- sum(pred == 1 & y == 0)
  FN <- sum(pred == 0 & y == 1)
  
  wTP <- sum(w[pred == 1 & y == 1])
  wTN <- sum(w[pred == 0 & y == 0])
  wFP <- sum(w[pred == 1 & y == 0])
  wFN <- sum(w[pred == 0 & y == 1])
  
  tibble(
    thr = thr,
    TP = TP, TN = TN, FP = FP, FN = FN,
    w_accuracy    = (wTP + wTN) / (wTP + wTN + wFP + wFN),
    w_sensitivity = ifelse((wTP + wFN) > 0, wTP / (wTP + wFN), NA_real_),
    w_specificity = ifelse((wTN + wFP) > 0, wTN / (wTN + wFP), NA_real_),
    w_precision   = ifelse((wTP + wFP) > 0, wTP / (wTP + wFP), NA_real_),
    w_npv         = ifelse((wTN + wFN) > 0, wTN / (wTN + wFN), NA_real_)
  )
}

# ============================================================
# 11) Propensity score model (XGBoost) TRAIN; evaluate TEST
# ============================================================
dtrain_ps <- xgb.DMatrix(data = X_tr, label = T_tr, weight = W_tr)
dtest_ps  <- xgb.DMatrix(data = X_te, label = T_te, weight = W_te)

params_ps <- list(
  objective        = "binary:logistic",
  eval_metric      = "logloss",
  max_depth        = 3,
  eta              = 0.05,
  subsample        = 0.8,
  colsample_bytree = 0.8
)

set.seed(123)
ps_model <- xgb.train(
  params  = params_ps,
  data    = dtrain_ps,
  nrounds = 300,
  verbose = 0
)

ps_tr <- predict(ps_model, dtrain_ps)
ps_te <- predict(ps_model, dtest_ps)

# PS performance (publication-friendly table)
ps_perf_tbl <- tibble(
  Metric = c("Log-loss", "Brier score"),
  Train  = c(logloss_w(T_tr, ps_tr, W_tr), brier_w(T_tr, ps_tr, W_tr)),
  Test   = c(logloss_w(T_te, ps_te, W_te), brier_w(T_te, ps_te, W_te))
) %>%
  mutate(across(c(Train, Test), ~round(.x, 4)))

ps_conf_tbl <- confusion_metrics(T_te, ps_te, W_te, thr = 0.5) %>%
  transmute(
    Threshold = thr, TP, TN, FP, FN,
    Accuracy    = round(w_accuracy, 3),
    Sensitivity = round(w_sensitivity, 3),
    Specificity = round(w_specificity, 3),
    Precision   = round(w_precision, 3),
    NPV         = round(w_npv, 3)
  )

write.csv(ps_perf_tbl, "tables/PS_performance_train_test.csv", row.names = FALSE)
write.csv(ps_conf_tbl, "tables/PS_confusion_metrics_test.csv", row.names = FALSE)

# ============================================================
# 12) PS overlap diagnostics + plot (TEST)
# ============================================================
ps_overlap_tbl <- tibble(
  `PS < 0.05 (%)`   = round(mean(ps_te < 0.05) * 100, 2),
  `PS > 0.95 (%)`   = round(mean(ps_te > 0.95) * 100, 3),
  `Minimum PS`      = round(min(ps_te), 4),
  `1st Percentile`  = round(quantile(ps_te, 0.01, na.rm = TRUE), 4),
  `99th Percentile` = round(quantile(ps_te, 0.99, na.rm = TRUE), 4),
  `Maximum PS`      = round(max(ps_te), 4)
)
write.csv(ps_overlap_tbl, "tables/PS_overlap_diagnostics_test.csv", row.names = FALSE)

ps_df_te <- tibble(
  ps = ps_te,
  DeliveryMode = factor(T_te, labels = c("No C-section", "C-section"))
)

p_overlap <- ggplot(ps_df_te, aes(x = ps, fill = DeliveryMode)) +
  geom_density(alpha = 0.35) +
  labs(
    title = "Propensity score overlap by delivery mode (Test set)",
    x = "Propensity score: P(C-section | X)",
    y = "Density",
    fill = "Delivery mode"
  ) +
  theme_minimal(base_size = 13)

ggsave("figures/Figure_PS_overlap_density_test.png", p_overlap, width = 7.5, height = 5, dpi = 320)

# ============================================================
# 13) Refit PS on FULL analytic sample for IPTW + balance
# ============================================================
d_all_ps <- xgb.DMatrix(data = X_a, label = T_a, weight = W_a)

set.seed(123)
ps_model_all <- xgb.train(
  params  = params_ps,
  data    = d_all_ps,
  nrounds = 300,
  verbose = 0
)

ps_all <- predict(ps_model_all, d_all_ps)

# IPTW for ATE
w_iptw_all <- ifelse(T_a == 1, 1 / ps_all, 1 / (1 - ps_all))

w_stab_tbl <- tibble(
  Minimum = round(min(w_iptw_all), 3),
  Median  = round(median(w_iptw_all), 3),
  Mean    = round(mean(w_iptw_all), 3),
  `90th Percentile` = round(quantile(w_iptw_all, 0.90, na.rm = TRUE), 3),
  `95th Percentile` = round(quantile(w_iptw_all, 0.95, na.rm = TRUE), 3),
  `99th Percentile` = round(quantile(w_iptw_all, 0.99, na.rm = TRUE), 3),
  Maximum = round(max(w_iptw_all), 3)
)
write.csv(w_stab_tbl, "tables/IPTW_weight_stability_full_analytic.csv", row.names = FALSE)

# ============================================================
# 14) Covariate balance (absolute SMD) on SPARSE matrix (memory-safe)
# ============================================================
weighted_mean_by_group_sparse <- function(X, w, g) {
  g1 <- which(g == 1)
  g0 <- which(g == 0)
  
  w1 <- w[g1]; w0 <- w[g0]
  sw1 <- sum(w1); sw0 <- sum(w0)
  
  m1 <- as.numeric(crossprod(X[g1, , drop = FALSE], w1) / sw1)
  m0 <- as.numeric(crossprod(X[g0, , drop = FALSE], w0) / sw0)
  
  list(m1 = m1, m0 = m0)
}

weighted_var_sparse <- function(X, w, mu) {
  sw <- sum(w)
  ex  <- mu
  ex2 <- as.numeric(crossprod(X^2, w) / sw)
  pmax(ex2 - ex^2, 0)
}

compute_smd_sparse <- function(X, T, w = NULL) {
  if (is.null(w)) w <- rep(1, length(T))
  
  keep <- which(!is.na(T) & !is.na(w))
  X <- X[keep, , drop = FALSE]
  T <- T[keep]
  w <- w[keep]
  
  mbg <- weighted_mean_by_group_sparse(X, w, T)
  m1 <- mbg$m1; m0 <- mbg$m0
  
  g1 <- which(T == 1); g0 <- which(T == 0)
  v1 <- weighted_var_sparse(X[g1, , drop = FALSE], w[g1], m1)
  v0 <- weighted_var_sparse(X[g0, , drop = FALSE], w[g0], m0)
  
  sd_pooled <- sqrt((v1 + v0) / 2)
  sd_pooled[sd_pooled == 0] <- NA_real_
  
  abs((m1 - m0) / sd_pooled)
}

smd_un <- compute_smd_sparse(X_a, T_a, w = rep(1, length(T_a)))
smd_wt <- compute_smd_sparse(X_a, T_a, w = w_iptw_all)

balance_tbl <- tibble(
  Feature = colnames(X_a),
  SMD_unweighted = smd_un,
  SMD_weighted   = smd_wt
) %>%
  mutate(
    SMD_unweighted = round(SMD_unweighted, 3),
    SMD_weighted   = round(SMD_weighted, 3),
    Pass_weighted_0.10 = ifelse(!is.na(SMD_weighted) & SMD_weighted < 0.10, "Yes", "No")
  ) %>%
  arrange(desc(SMD_unweighted))

write.csv(balance_tbl, "tables/Covariate_balance_SMD_IPTW_sparse.csv", row.names = FALSE)

prop_bal <- mean(balance_tbl$SMD_weighted < 0.10, na.rm = TRUE)
cat("Proportion balanced after IPTW (|SMD|<0.10): ", round(prop_bal, 4), "\n")

# Love plot (all features; y labels suppressed)
love_df <- balance_tbl %>%
  select(Feature, SMD_unweighted, SMD_weighted) %>%
  pivot_longer(cols = c(SMD_unweighted, SMD_weighted),
               names_to = "Stage", values_to = "SMD") %>%
  mutate(
    Stage = recode(Stage,
                   SMD_unweighted = "Unweighted",
                   SMD_weighted   = "IPTW-weighted")
  )

feat_order <- balance_tbl %>% arrange(SMD_unweighted) %>% pull(Feature)
love_df$Feature <- factor(love_df$Feature, levels = feat_order)

p_love <- ggplot(love_df, aes(x = SMD, y = Feature, color = Stage, shape = Stage)) +
  geom_point(size = 1.8, alpha = 0.85) +
  geom_vline(xintercept = 0.10, linetype = "dashed") +
  labs(
    title = "Covariate balance before and after IPTW (absolute SMD)",
    x = "Absolute standardized mean difference",
    y = NULL
  ) +
  theme_minimal(base_size = 12) +
  theme(
    legend.title = element_blank(),
    axis.text.y  = element_blank(),
    axis.ticks.y = element_blank()
  )

ggsave("figures/Figure_LovePlot_SMD_IPTW_sparse.png", p_love, width = 7.5, height = 6.0, dpi = 320)

# Love plot (top 50, WITH readable labels)
topN <- 50
top_feats <- balance_tbl %>% arrange(desc(SMD_unweighted)) %>% slice(1:topN) %>% pull(Feature)

love_df_top <- love_df %>%
  filter(Feature %in% top_feats) %>%
  mutate(
    Feature_lab = pretty_features(as.character(Feature), base_vars = candidate_vars, label_map = var_label_map),
    Feature_lab = factor(Feature_lab, levels = rev(pretty_features(top_feats, base_vars = candidate_vars, label_map = var_label_map)))
  )

p_love_top <- ggplot(love_df_top, aes(x = SMD, y = Feature_lab, color = Stage, shape = Stage)) +
  geom_point(size = 2.4, alpha = 0.90) +
  geom_vline(xintercept = 0.10, linetype = "dashed") +
  labs(
    title = "Covariate balance before and after IPTW (top 50 imbalances)",
    x = "Absolute standardized mean difference",
    y = NULL
  ) +
  theme_minimal(base_size = 12) +
  theme(legend.title = element_blank())

ggsave("figures/Figure_LovePlot_Top50_SMD_IPTW_sparse.png", p_love_top, width = 8.5, height = 6.5, dpi = 320)

# ============================================================
# 15) Trimming sensitivity (SPARSE; avoids cobalt memory crash)
# ============================================================
cap_w <- function(w, p = 0.99) {
  cap <- as.numeric(quantile(w, p, na.rm = TRUE))
  pmin(w, cap)
}

w_iptw_99 <- cap_w(w_iptw_all, 0.99)
w_iptw_95 <- cap_w(w_iptw_all, 0.95)

smd_99 <- compute_smd_sparse(X_a, T_a, w = w_iptw_99)
smd_95 <- compute_smd_sparse(X_a, T_a, w = w_iptw_95)

balance_trim_tbl <- tibble(
  Feature = colnames(X_a),
  SMD_unweighted = smd_un,
  SMD_IPTW       = smd_wt,
  SMD_trim99     = smd_99,
  SMD_trim95     = smd_95
) %>%
  filter(if_all(everything(), ~ !is.na(.x))) %>%
  mutate(across(starts_with("SMD_"), ~round(.x, 3)))

write.csv(balance_trim_tbl, "tables/Covariate_balance_SMD_trimming_sparse.csv", row.names = FALSE)

trim_summary_tbl <- tibble(
  Scenario = c("IPTW (no trim)", "IPTW capped at 99th pct", "IPTW capped at 95th pct"),
  Weight_cap = c(NA_real_,
                 as.numeric(quantile(w_iptw_all, 0.99, na.rm = TRUE)),
                 as.numeric(quantile(w_iptw_all, 0.95, na.rm = TRUE))),
  Max_weight = c(max(w_iptw_all, na.rm = TRUE), max(w_iptw_99, na.rm = TRUE), max(w_iptw_95, na.rm = TRUE)),
  Prop_SMD_lt_0.10 = c(
    mean(balance_trim_tbl$SMD_IPTW   < 0.10, na.rm = TRUE),
    mean(balance_trim_tbl$SMD_trim99 < 0.10, na.rm = TRUE),
    mean(balance_trim_tbl$SMD_trim95 < 0.10, na.rm = TRUE)
  ),
  Max_SMD = c(
    max(balance_trim_tbl$SMD_IPTW,   na.rm = TRUE),
    max(balance_trim_tbl$SMD_trim99, na.rm = TRUE),
    max(balance_trim_tbl$SMD_trim95, na.rm = TRUE)
  )
) %>%
  mutate(
    Weight_cap = round(Weight_cap, 3),
    Max_weight = round(Max_weight, 3),
    Prop_SMD_lt_0.10 = round(Prop_SMD_lt_0.10, 4),
    Max_SMD = round(Max_SMD, 3)
  )

write.csv(trim_summary_tbl, "tables/Trimming_sensitivity_summary_sparse.csv", row.names = FALSE)

# Trim love plot (top 50) with readable labels
top_feats_trim <- balance_trim_tbl %>%
  arrange(desc(SMD_unweighted)) %>%
  slice(1:50) %>%
  pull(Feature)

love_df_trim <- balance_trim_tbl %>%
  filter(Feature %in% top_feats_trim) %>%
  mutate(
    Feature_lab = pretty_features(Feature, base_vars = candidate_vars, label_map = var_label_map)
  ) %>%
  select(Feature_lab, SMD_unweighted, SMD_IPTW, SMD_trim99, SMD_trim95) %>%
  pivot_longer(cols = -Feature_lab, names_to = "Stage", values_to = "SMD") %>%
  mutate(
    Stage = recode(Stage,
                   SMD_unweighted = "Unweighted",
                   SMD_IPTW       = "IPTW-weighted",
                   SMD_trim99     = "IPTW cap 99th",
                   SMD_trim95     = "IPTW cap 95th"),
    Feature_lab = factor(Feature_lab, levels = rev(unique(Feature_lab)))
  )

p_trim <- ggplot(love_df_trim, aes(x = SMD, y = Feature_lab, color = Stage, shape = Stage)) +
  geom_point(size = 2.2, alpha = 0.90) +
  geom_vline(xintercept = 0.10, linetype = "dashed") +
  labs(
    title = "Covariate balance under IPTW and trimming (top 50 imbalances)",
    x = "Absolute standardized mean difference",
    y = NULL
  ) +
  theme_minimal(base_size = 12) +
  theme(legend.title = element_blank())

ggsave("figures/Figure_LovePlot_Top50_SMD_IPTW_trimming_sparse.png",
       p_trim, width = 9.0, height = 6.8, dpi = 320)

# ============================================================
# 16) PS importance (Top 20) with readable labels
# ============================================================
imp_ps_all <- xgb.importance(model = ps_model_all) %>%
  slice(1:20) %>%
  mutate(
    Feature_lab = pretty_features(Feature, base_vars = candidate_vars, label_map = var_label_map)
  )

p_imp <- ggplot(imp_ps_all, aes(x = reorder(Feature_lab, Gain), y = Gain)) +
  geom_col(fill = "gray35") +
  coord_flip() +
  labs(
    title = "Top 20 predictors of C-section (Propensity score model)",
    x = NULL,
    y = "Importance (Gain)"
  ) +
  theme_minimal(base_size = 13)

ggsave("figures/Figure_PS_importance_top20.png", p_imp, width = 7.8, height = 6.2, dpi = 320)
write.csv(imp_ps_all, "tables/PS_importance_top20.csv", row.names = FALSE)

# ============================================================
# 17) Optional: X-learner CATE for all 5 outcomes + exports (no IDs)
# ============================================================
fit_xlearner_xgb <- function(Y, T, X, ps, W = NULL,
                             nrounds_outcome = 250,
                             nrounds_tau     = 200,
                             max_depth       = 3,
                             eta             = 0.05) {
  
  if (is.null(W)) W <- rep(1, length(Y))
  
  keep <- which(!is.na(Y) & !is.na(T) & !is.na(ps) & !is.na(W))
  Yk <- Y[keep]; Tk <- T[keep]; PSk <- ps[keep]; Wk <- W[keep]
  Xk <- X[keep, , drop = FALSE]
  
  params_reg <- list(
    objective        = "reg:squarederror",
    eval_metric      = "rmse",
    max_depth        = max_depth,
    eta              = eta,
    subsample        = 0.8,
    colsample_bytree = 0.8
  )
  
  d1 <- xgb.DMatrix(data = Xk[Tk == 1, , drop = FALSE], label = Yk[Tk == 1], weight = Wk[Tk == 1])
  d0 <- xgb.DMatrix(data = Xk[Tk == 0, , drop = FALSE], label = Yk[Tk == 0], weight = Wk[Tk == 0])
  
  set.seed(123)
  m1 <- xgb.train(params = params_reg, data = d1, nrounds = nrounds_outcome, verbose = 0)
  set.seed(123)
  m0 <- xgb.train(params = params_reg, data = d0, nrounds = nrounds_outcome, verbose = 0)
  
  dX <- xgb.DMatrix(Xk, weight = Wk)
  mu1 <- predict(m1, dX)
  mu0 <- predict(m0, dX)
  
  D1 <- Yk[Tk == 1] - mu0[Tk == 1]
  D0 <- mu1[Tk == 0] - Yk[Tk == 0]
  
  dD1 <- xgb.DMatrix(data = Xk[Tk == 1, , drop = FALSE], label = D1, weight = Wk[Tk == 1])
  dD0 <- xgb.DMatrix(data = Xk[Tk == 0, , drop = FALSE], label = D0, weight = Wk[Tk == 0])
  
  set.seed(123)
  tau1_model <- xgb.train(params = params_reg, data = dD1, nrounds = nrounds_tau, verbose = 0)
  set.seed(123)
  tau0_model <- xgb.train(params = params_reg, data = dD0, nrounds = nrounds_tau, verbose = 0)
  
  tau1 <- predict(tau1_model, dX)
  tau0 <- predict(tau0_model, dX)
  
  tau_local <- (1 - PSk) * tau1 + PSk * tau0
  
  tau_full <- rep(NA_real_, length(Y))
  tau_full[keep] <- tau_local
  
  list(tau_full = tau_full, keep_idx = keep, m1 = m1, m0 = m0, tau1_model = tau1_model, tau0_model = tau0_model)
}

run_cate <- TRUE

if (run_cate) {
  cate_results <- list()
  
  for (yname in outcomes) {
    ttl <- outcome_title(yname)
    message("CATE (X-learner) for: ", ttl)
    
    fit <- fit_xlearner_xgb(
      Y  = df_analytic[[yname]],
      T  = T_a,
      X  = X_a,
      ps = ps_all,
      W  = W_a
    )
    
    cate_results[[yname]] <- fit
    
    tau_name <- paste0("tau_", sub("^Y_", "", yname))
    df_analytic[[tau_name]] <- fit$tau_full
    
    # tau distribution (colors ok)
    p_tau <- ggplot(df_analytic, aes(x = .data[[tau_name]])) +
      geom_histogram(bins = 40, fill = "gray60", color = "white") +
      labs(
        title = paste0("Distribution of estimated individual treatment effects: ", ttl),
        x = paste0("Estimated CATE: P(", ttl, " | C-section) - P(", ttl, " | Vaginal)"),
        y = "Count"
      ) +
      theme_minimal(base_size = 13)
    
    ggsave(paste0("figures/Figure_CATE_distribution_", yname, ".png"),
           p_tau, width = 7.7, height = 5.2, dpi = 320)
    
    # var importance (top 20) with readable labels
    imp1 <- xgb.importance(model = fit$tau1_model) %>%
      slice(1:20) %>%
      mutate(Feature_lab = pretty_features(Feature, base_vars = candidate_vars, label_map = var_label_map))
    
    imp0 <- xgb.importance(model = fit$tau0_model) %>%
      slice(1:20) %>%
      mutate(Feature_lab = pretty_features(Feature, base_vars = candidate_vars, label_map = var_label_map))
    
    write.csv(imp1, paste0("tables/CATE_varimp_tau1_top20_", yname, ".csv"), row.names = FALSE)
    write.csv(imp0, paste0("tables/CATE_varimp_tau0_top20_", yname, ".csv"), row.names = FALSE)
    
    p_imp1 <- ggplot(imp1, aes(x = reorder(Feature_lab, Gain), y = Gain)) +
      geom_col(fill = "gray35") +
      coord_flip() +
      labs(title = paste0("Top 20 heterogeneity drivers (τ1): ", ttl), x = NULL, y = "Gain") +
      theme_minimal(base_size = 13)
    
    p_imp0 <- ggplot(imp0, aes(x = reorder(Feature_lab, Gain), y = Gain)) +
      geom_col(fill = "gray35") +
      coord_flip() +
      labs(title = paste0("Top 20 heterogeneity drivers (τ0): ", ttl), x = NULL, y = "Gain") +
      theme_minimal(base_size = 13)
    
    ggsave(paste0("figures/Figure_CATE_varimp_tau1_", yname, ".png"), p_imp1, width = 7.8, height = 6.2, dpi = 320)
    ggsave(paste0("figures/Figure_CATE_varimp_tau0_", yname, ".png"), p_imp0, width = 7.8, height = 6.2, dpi = 320)
  }
  
  # Export CATEs safely (no missing-column crash)
  tau_cols <- paste0("tau_", sub("^Y_", "", outcomes))
  
  tau_export <- df_analytic %>%
    select(ID_serial, T_cs, WTANAL, all_of(outcomes), any_of(tau_cols))
  
  write.csv(tau_export, "exports/PRAMS_CATEs_full_analytic_no_identifiers.csv", row.names = FALSE)
}

# ============================================================
# 18) AJPH neat “single table” diagnostics summary
# ============================================================
ajph_diag_tbl <- tibble(
  Domain = c(rep("PS model (TEST)", 6), rep("Weights (FULL analytic)", 6), rep("Balance (FULL analytic)", 3)),
  Item = c(
    "Train/Test split (n)",
    "Log-loss",
    "Brier score",
    "Confusion threshold",
    "Sensitivity",
    "Specificity",
    "Min weight",
    "Median weight",
    "Mean weight",
    "90th percentile",
    "99th percentile",
    "Max weight",
    "Prop |SMD|<0.10 (IPTW)",
    "Max |SMD| after IPTW",
    "Prop |SMD|<0.10 (Unweighted)"
  ),
  Value = c(
    paste0(length(train_idx), " / ", length(test_idx)),
    round(logloss_w(T_te, ps_te, W_te), 4),
    round(brier_w(T_te, ps_te, W_te), 4),
    0.50,
    round(ps_conf_tbl$Sensitivity, 3),
    round(ps_conf_tbl$Specificity, 3),
    round(min(w_iptw_all), 3),
    round(median(w_iptw_all), 3),
    round(mean(w_iptw_all), 3),
    round(quantile(w_iptw_all, 0.90, na.rm = TRUE), 3),
    round(quantile(w_iptw_all, 0.99, na.rm = TRUE), 3),
    round(max(w_iptw_all), 3),
    round(mean(balance_tbl$SMD_weighted < 0.10, na.rm = TRUE), 4),
    round(max(balance_tbl$SMD_weighted, na.rm = TRUE), 3),
    round(mean(balance_tbl$SMD_unweighted < 0.10, na.rm = TRUE), 4)
  )
)

write.csv(ajph_diag_tbl, "tables/AJPH_diagnostics_summary_table.csv", row.names = FALSE)

cat("\nDONE.\n")
cat("Key outputs:\n")
cat(" - PS overlap: figures/Figure_PS_overlap_density_test.png\n")
cat(" - Love plot (all): figures/Figure_LovePlot_SMD_IPTW_sparse.png\n")
cat(" - Love plot (top50): figures/Figure_LovePlot_Top50_SMD_IPTW_sparse.png\n")
cat(" - Trimming love plot: figures/Figure_LovePlot_Top50_SMD_IPTW_trimming_sparse.png\n")
cat(" - Tables in /tables; CATE export (if run) in /exports\n")

df_analytic[[tau_name]] <- fit$tau_full
library(dplyr)

library(dplyr)

tau_df <- df_analytic %>%
  mutate(
    tau_abnor    = cate_results[["Y_abnor"]]$tau_full,
    tau_babydead = cate_results[["Y_babydead"]]$tau_full,
    tau_defect   = cate_results[["Y_defect"]]$tau_full,
    tau_preterm  = cate_results[["Y_preterm"]]$tau_full,
    tau_transfer = cate_results[["Y_transfer"]]$tau_full
  ) %>%
  select(T_cs, starts_with("tau_"))
stopifnot(exists("df_analytic"))
stopifnot(any(grepl("^tau_", names(df_analytic))))

names(df_analytic)[grepl("^tau_", names(df_analytic))]

library(dplyr)
library(tidyr)
library(ggplot2)

set.seed(123)

tau_mat <- df_analytic %>%
  select(tau_defect, tau_babydead, tau_transfer, tau_prekids, tau_abnor)

# smaller subsample reads better on slides
plot_idx <- sample(seq_len(nrow(tau_mat)), 3000)
tau_plot <- tau_mat[plot_idx, ]

# cluster using imputed copy (only for ordering)
tau_plot_imp <- tau_plot %>%
  mutate(across(everything(), ~ ifelse(is.na(.x), median(.x, na.rm = TRUE), .x)))

hc <- hclust(dist(scale(tau_plot_imp)), method = "ward.D2")
tau_plot_ord <- tau_plot[hc$order, ]

tau_long <- tau_plot_ord %>%
  mutate(id = row_number()) %>%
  pivot_longer(-id, names_to = "Outcome", values_to = "tau")

# nicer labels
tau_long$Outcome <- factor(
  tau_long$Outcome,
  levels = c("tau_defect","tau_babydead","tau_transfer","tau_prekids","tau_abnor"),
  labels = c("Congenital defect","Infant death","Maternal transfer","Pregnancy intention","PROM / abnormal labor")
)

# cap color range to avoid one column dominating
cap <- quantile(abs(tau_long$tau), 0.98, na.rm = TRUE)
tau_long <- tau_long %>%
  mutate(tau_cap = pmax(pmin(tau, cap), -cap))

ggplot(tau_long, aes(x = Outcome, y = id, fill = tau_cap)) +
  geom_tile() +
  # NA becomes transparent (no black stripes)
  scale_fill_gradient2(
    low = "#2b6cb0", mid = "white", high = "#c53030", midpoint = 0,
    na.value = "transparent",
    name = expression(tau[i])
  ) +
  labs(
    title = "Individualized Treatment Effects Across Outcomes",
    x = NULL,
    y = "Individuals (clustered subsample)"
  ) +
  theme_minimal(base_size = 14) +
  theme(
    axis.text.y = element_blank(),
    axis.ticks.y = element_blank(),
    panel.grid = element_blank(),
    plot.title = element_text(face = "bold", hjust = 0.5),
    legend.position = "right"
  )


library(dplyr)
library(tidyr)
library(ggplot2)

set.seed(123)

tau_mat <- df_analytic %>%
  select(tau_defect, tau_babydead, tau_transfer, tau_prekids, tau_abnor)

plot_idx <- sample(seq_len(nrow(tau_mat)), 8000)
tau_plot <- tau_mat[plot_idx, ]

# impute for clustering
tau_imp <- tau_plot %>%
  mutate(across(everything(), ~ ifelse(is.na(.x), median(.x, na.rm = TRUE), .x)))

# k-means clusters (fast and clean)
k <- 8
km <- kmeans(
  scale(tau_imp),
  centers  = k,
  nstart   = 50,
  iter.max = 200,
  algorithm = "Lloyd"
)


cluster_df <- tau_plot %>%
  mutate(cluster = factor(km$cluster))

# cluster means (what you plot)
cluster_means <- cluster_df %>%
  group_by(cluster) %>%
  summarise(across(everything(), ~ mean(.x, na.rm = TRUE)), .groups = "drop") %>%
  pivot_longer(-cluster, names_to = "Outcome", values_to = "tau")

cluster_means$Outcome <- factor(
  cluster_means$Outcome,
  levels = c("tau_defect","tau_babydead","tau_transfer","tau_prekids","tau_abnor"),
  labels = c("Congenital defect","Infant death","Maternal transfer","Pregnancy intention","PROM / abnormal labor")
)

cap <- quantile(abs(cluster_means$tau), 0.98, na.rm = TRUE)
cluster_means <- cluster_means %>%
  mutate(tau_cap = pmax(pmin(tau, cap), -cap))

ggplot(cluster_means, aes(x = Outcome, y = cluster, fill = tau_cap)) +
  geom_tile(color = "white", linewidth = 0.6) +
  scale_fill_gradient2(
    low = "#2b6cb0", mid = "white", high = "#c53030", midpoint = 0,
    name = expression(tau[i])
  ) +
  labs(
    title = "Outcome Trade-offs by Treatment-Effect Profile",
    x = NULL,
    y = "CATE profile (cluster)"
  ) +
  theme_minimal(base_size = 14) +
  theme(
    panel.grid = element_blank(),
    plot.title = element_text(face = "bold", hjust = 0.5)
  )
