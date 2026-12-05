#!/usr/bin/env Rscript
# Independent R lme4::lmer() and lme4::glmer() cross-validation script for MENSURA M4.
# Dynamically supports ANY subset of the full M0 canonical hierarchy y[s, i, t, r, j]:
#   i, t, j, si, st, sj, it, ij, tj, sit, sij, stj, itj, sitj, run (plus residual e).
#
# Usage:
#   Rscript scripts/r_validation/validate_against_lme4.R <input_csv> <output_json> <continuous|binary> <comma_separated_components>

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 4) {
  stop("Usage: Rscript validate_against_lme4.R <input_csv> <output_json> <continuous|binary> <components_csv>")
}

suppressPackageStartupMessages({
  library(lme4)
  library(jsonlite)
})

df <- read.csv(args[1], stringsAsFactors = TRUE)
out_path <- args[2]
outcome_type <- args[3]
comps <- unlist(strsplit(args[4], ","))
comps <- comps[comps != "e" & nzchar(comps)]

# Construct exact interaction factors matching MENSURA's incidence.py keys
df$i <- factor(df$item_id)
if ("template_id" %in% names(df)) df$t <- factor(df$template_id)
if ("judge_id" %in% names(df)) df$j <- factor(df$judge_id)

df$si <- interaction(df$system_id, df$item_id, drop = TRUE)
if ("t" %in% names(df)) {
  df$st <- interaction(df$system_id, df$t, drop = TRUE)
  df$it <- interaction(df$item_id, df$t, drop = TRUE)
  df$sit <- interaction(df$system_id, df$item_id, df$t, drop = TRUE)
}
if ("j" %in% names(df)) {
  df$sj <- interaction(df$system_id, df$j, drop = TRUE)
  df$ij <- interaction(df$item_id, df$j, drop = TRUE)
  df$sij <- interaction(df$system_id, df$item_id, df$j, drop = TRUE)
}
if ("t" %in% names(df) && "j" %in% names(df)) {
  df$tj <- interaction(df$t, df$j, drop = TRUE)
  df$stj <- interaction(df$system_id, df$t, df$j, drop = TRUE)
  df$itj <- interaction(df$item_id, df$t, df$j, drop = TRUE)
  df$sitj <- interaction(df$system_id, df$item_id, df$t, df$j, drop = TRUE)
}
if ("run_id" %in% names(df)) {
  tpl_col <- if ("t" %in% names(df)) df$t else factor(rep("SINGLE", nrow(df)))
  df$run <- interaction(df$system_id, df$item_id, tpl_col, df$run_id, drop = TRUE)
}

re_terms <- paste0("(1 | ", comps, ")", collapse = " + ")
form_str <- paste0("score ~ 0 + system_id + ", re_terms)
form <- as.formula(form_str)

if (outcome_type == "continuous") {
  fit <- lmer(form, data = df, REML = TRUE)
} else if (outcome_type == "binary") {
  fit <- glmer(form, data = df, family = binomial(link = "logit"), nAGQ = 1)
} else {
  stop(paste("Unsupported outcome_type:", outcome_type))
}

vc <- as.data.frame(VarCorr(fit))
vc_map <- setNames(as.list(vc$vcov), vc$grp)
if ("Residual" %in% names(vc_map)) {
  vc_map[["e"]] <- vc_map[["Residual"]]
}

res <- list(
  formula = form_str,
  outcome_type = outcome_type,
  fixed_effects = as.list(fixef(fit)),
  variance_components = vc_map,
  logLik = as.numeric(logLik(fit)),
  converged = is.null(fit@optinfo$conv$lme4$messages)
)

write_json(res, out_path, auto_unbox = TRUE, pretty = TRUE)
cat("Wrote R lme4 validation output to", out_path, "\n")
