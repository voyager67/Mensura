#!/usr/bin/env Rscript
# Independent R lme4::lmer() and lme4::glmer() cross-validation script for MENSURA M4.
# Run on a host with R and `lme4` + `jsonlite` installed:
#   Rscript scripts/r_validation/validate_against_lme4.R <input_csv> <output_json> <outcome_type>

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 3) {
  stop("Usage: Rscript validate_against_lme4.R <input_csv> <output_json> <continuous|binary>")
}

suppressPackageStartupMessages({
  library(lme4)
  library(jsonlite)
})

df <- read.csv(args[1], stringsAsFactors = TRUE)
out_path <- args[2]
outcome_type <- args[3]

# Build nested run_key = s:i:t:r
df$run_key <- interaction(df$system_id, df$item_id, df$template_id, df$run_id, drop = TRUE)
df$si <- interaction(df$system_id, df$item_id, drop = TRUE)

if (outcome_type == "continuous") {
  fit <- lmer(score ~ 0 + system_id + (1 | item_id) + (1 | si) + (1 | run_key), data = df, REML = TRUE)
} else if (outcome_type == "binary") {
  fit <- glmer(score ~ 0 + system_id + (1 | item_id) + (1 | si), data = df, family = binomial(link = "logit"))
} else {
  stop(paste("Unsupported outcome_type:", outcome_type))
}

vc <- as.data.frame(VarCorr(fit))
res <- list(
  fixed_effects = as.list(fixef(fit)),
  variance_components = setNames(as.list(vc$vcov), vc$grp),
  logLik = as.numeric(logLik(fit)),
  converged = is.null(fit@optinfo$conv$lme4$messages)
)

write_json(res, out_path, auto_unbox = TRUE, pretty = TRUE)
cat("Wrote R lme4 validation output to", out_path, "\n")
