# =============================================================================
# Regression Analysis - Homework 3: Autocorrelation and GLS
# Stock Price Relationship Analysis (AMZN vs GOOGL)
# Author: Sema Nur ALAN
# =============================================================================

# Load required libraries
suppressPackageStartupMessages({
  library(dplyr)
  library(lubridate)
  library(ggplot2)
  library(lmtest)     # For Durbin-Watson test (dwtest), Breusch-Pagan test
  library(sandwich)   # For Newey-West (HAC) errors
  library(forecast)   # For ggAcf
  library(nlme)       # For GLS (gls function)
  library(broom)      # For tidy model outputs
})

# Create results directory
results_dir <- "results"
if (!dir.exists(results_dir)) dir.create(results_dir)

# =============================================================================
# 1. DATA IMPORT AND PREPARATION
# =============================================================================

cat("\n========== DATA LOADING ==========\n")
all_stocks <- read.csv("data.csv")

# Get AMZN data
amzn_data <- all_stocks %>%
  filter(Name == "AMZN") %>%
  mutate(date = as.Date(date)) %>%
  select(date, amzn_close = close) %>%
  arrange(date)

# Get GOOGL data
googl_data <- all_stocks %>%
  filter(Name == "GOOGL") %>%
  mutate(date = as.Date(date)) %>%
  select(date, googl_close = close) %>%
  arrange(date)

# Join them into one dataframe by date
df <- inner_join(amzn_data, googl_data, by = "date") %>%
  arrange(date)

# Create time index
df <- df %>%
  mutate(
    TimeIndex = 1:n(),
    Month = factor(month(date)),
    Year = year(date)
  )

cat("Number of observations:", nrow(df), "\n")
cat("Date range:", as.character(min(df$date)), "to", as.character(max(df$date)), "\n")
cat("\nFirst few rows:\n")
print(head(df))

# Save data summary
write.csv(df, file.path(results_dir, "stock_data_processed.csv"), row.names = FALSE)

# =============================================================================
# 2. EXPLORATORY DATA ANALYSIS
# =============================================================================

cat("\n\n========== EXPLORATORY DATA ANALYSIS ==========\n")

# Time series plot
png(file.path(results_dir, "time_series_plot.png"), width = 1200, height = 800, res = 120)
par(mfrow = c(2, 1), mar = c(4, 4, 3, 2))
plot(df$date, df$amzn_close, type = "l", col = "blue", lwd = 2,
     main = "AMZN Stock Price Over Time", xlab = "Date", ylab = "Close Price ($)")
plot(df$date, df$googl_close, type = "l", col = "red", lwd = 2,
     main = "GOOGL Stock Price Over Time", xlab = "Date", ylab = "Close Price ($)")
dev.off()
cat("Saved: time_series_plot.png\n")

# Scatter plot
png(file.path(results_dir, "scatter_plot.png"), width = 800, height = 800, res = 120)
plot(df$googl_close, df$amzn_close, pch = 20, col = rgb(0, 0, 1, 0.3),
     main = "AMZN vs GOOGL Stock Prices",
     xlab = "GOOGL Close Price ($)", ylab = "AMZN Close Price ($)")
abline(lm(amzn_close ~ googl_close, data = df), col = "red", lwd = 2)
dev.off()
cat("Saved: scatter_plot.png\n")

# Summary statistics
cat("\nSummary Statistics:\n")
print(summary(df[, c("amzn_close", "googl_close")]))

# =============================================================================
# 3. MODEL 1: NAIVE OLS REGRESSION
# =============================================================================

cat("\n\n")
cat("###########################################################\n")
cat("#                                                         #\n")
cat("#  MODEL 1: NAIVE OLS REGRESSION                          #\n")
cat("#                                                         #\n")
cat("###########################################################\n\n")

# Fit naive OLS model
model_ols <- lm(amzn_close ~ googl_close, data = df)

cat("========== OLS MODEL SUMMARY ==========\n")
print(summary(model_ols))

# Save coefficients
coef_ols <- tidy(model_ols)
write.csv(coef_ols, file.path(results_dir, "model_ols_coefficients.csv"), row.names = FALSE)
cat("\nSaved: model_ols_coefficients.csv\n")

# Model fit statistics
cat("\nModel Fit Statistics:\n")
cat("R-squared:", summary(model_ols)$r.squared, "\n")
cat("Adjusted R-squared:", summary(model_ols)$adj.r.squared, "\n")
cat("F-statistic:", summary(model_ols)$fstatistic[1], "\n")

# =============================================================================
# 4. CHECKING AUTOCORRELATION (GAUSS-MARKOV CONDITIONS)
# =============================================================================

cat("\n\n")
cat("###########################################################\n")
cat("#                                                         #\n")
cat("#  AUTOCORRELATION DIAGNOSTICS                            #\n")
cat("#                                                         #\n")
cat("###########################################################\n\n")

# Get residuals
residuals_ols <- residuals(model_ols)

# --- 4.1 Visual Inspection: Residuals Over Time ---
cat("========== RESIDUALS OVER TIME ==========\n")

png(file.path(results_dir, "residuals_over_time.png"), width = 1000, height = 600, res = 120)
plot(df$TimeIndex, residuals_ols, type = "l", col = "blue", lwd = 1,
     main = "OLS Model Residuals Over Time",
     xlab = "Time Index", ylab = "Residuals")
abline(h = 0, col = "red", lty = 2, lwd = 2)
dev.off()
cat("Saved: residuals_over_time.png\n")

# --- 4.2 ACF Plot ---
cat("\n========== AUTOCORRELATION FUNCTION (ACF) ==========\n")

png(file.path(results_dir, "acf_ols_residuals.png"), width = 800, height = 600, res = 120)
acf(residuals_ols, main = "ACF of OLS Model Residuals", lag.max = 40)
dev.off()
cat("Saved: acf_ols_residuals.png\n")

# Alternative using ggAcf (prettier plot)
png(file.path(results_dir, "acf_ols_residuals_gg.png"), width = 800, height = 600, res = 120)
print(ggAcf(residuals_ols, lag.max = 40) +
  ggtitle("ACF of OLS Model Residuals") +
  theme_minimal())
dev.off()
cat("Saved: acf_ols_residuals_gg.png\n")

# --- 4.3 Durbin-Watson Test ---
cat("\n========== DURBIN-WATSON TEST ==========\n")
dw_test <- dwtest(model_ols)
print(dw_test)

cat("\nInterpretation:\n")
cat("DW statistic:", dw_test$statistic, "\n")
cat("p-value:", dw_test$p.value, "\n")
if (dw_test$p.value < 0.05) {
  cat("Result: Significant autocorrelation detected (p < 0.05)\n")
  cat("The DW statistic deviates significantly from 2, indicating autocorrelation in residuals.\n")
} else {
  cat("Result: No significant autocorrelation detected (p >= 0.05)\n")
}

# Save DW test results
dw_results <- data.frame(
  Test = "Durbin-Watson",
  Statistic = dw_test$statistic,
  p_value = dw_test$p.value,
  Alternative = dw_test$alternative
)
write.csv(dw_results, file.path(results_dir, "durbin_watson_test.csv"), row.names = FALSE)

# --- 4.4 Breusch-Pagan Test (Heteroscedasticity) ---
cat("\n========== BREUSCH-PAGAN TEST (HETEROSCEDASTICITY) ==========\n")
bp_test <- bptest(model_ols)
print(bp_test)

if (bp_test$p.value < 0.05) {
  cat("Result: Significant heteroscedasticity detected (p < 0.05)\n")
} else {
  cat("Result: No significant heteroscedasticity detected (p >= 0.05)\n")
}

# =============================================================================
# 5. METHOD A: ROBUST STANDARD ERRORS (HAC - NEWEY-WEST)
# =============================================================================

cat("\n\n")
cat("###########################################################\n")
cat("#                                                         #\n")
cat("#  METHOD A: HAC (NEWEY-WEST) ROBUST STANDARD ERRORS     #\n")
cat("#                                                         #\n")
cat("###########################################################\n\n")

# Calculate HAC standard errors using Newey-West estimator
model_hac <- coeftest(model_ols, vcov = NeweyWest(model_ols, lag = 5))

cat("========== OLS MODEL WITH HAC STANDARD ERRORS ==========\n")
print(model_hac)

# Save HAC results
# Convert coeftest results to data frame manually
hac_matrix <- as.matrix(model_hac)
hac_results <- data.frame(
  term = rownames(hac_matrix),
  estimate = hac_matrix[, "Estimate"],
  std_error = hac_matrix[, "Std. Error"],
  statistic = hac_matrix[, "t value"],
  p_value = hac_matrix[, "Pr(>|t|)"],
  stringsAsFactors = FALSE
)
rownames(hac_results) <- NULL
write.csv(hac_results, file.path(results_dir, "model_hac_coefficients.csv"), row.names = FALSE)
cat("\nSaved: model_hac_coefficients.csv\n")

# =============================================================================
# 6. METHOD B: GENERALIZED LEAST SQUARES (GLS) WITH AR(1)
# =============================================================================

cat("\n\n")
cat("###########################################################\n")
cat("#                                                         #\n")
cat("#  METHOD B: GENERALIZED LEAST SQUARES (GLS)             #\n")
cat("#                                                         #\n")
cat("###########################################################\n\n")

# Fit GLS model with AR(1) correlation structure
cat("Fitting GLS model with AR(1) correlation structure...\n")
model_gls <- tryCatch({
  gls(amzn_close ~ googl_close, 
      data = df,
      correlation = corAR1(form = ~ TimeIndex))
}, error = function(e) {
  cat("Error fitting GLS model:", e$message, "\n")
  cat("Continuing with OLS results only...\n")
  NULL
})

if (!is.null(model_gls)) {
  cat("\n========== GLS MODEL SUMMARY ==========\n")
  print(summary(model_gls))
  
  # Save GLS coefficients
  # Extract coefficients manually since tidy() doesn't support gls objects
  gls_summary <- summary(model_gls)
  coef_gls <- data.frame(
    term = rownames(gls_summary$tTable),
    estimate = gls_summary$tTable[, "Value"],
    std_error = gls_summary$tTable[, "Std.Error"],
    statistic = gls_summary$tTable[, "t-value"],
    p_value = gls_summary$tTable[, "p-value"],
    stringsAsFactors = FALSE
  )
  rownames(coef_gls) <- NULL
  write.csv(coef_gls, file.path(results_dir, "model_gls_coefficients.csv"), row.names = FALSE)
  cat("\nSaved: model_gls_coefficients.csv\n")
  
  # Extract correlation parameter
  phi <- coef(model_gls$modelStruct$corStruct, unconstrained = FALSE)
  cat("\nEstimated AR(1) correlation parameter (Phi):", phi, "\n")
} else {
  cat("\nGLS model could not be fitted. Skipping GLS analysis.\n")
}

# --- 6.1 Check GLS Residuals ---
if (!is.null(model_gls)) {
  cat("\n========== GLS RESIDUALS DIAGNOSTICS ==========\n")
  
  # Get normalized residuals from GLS model
  residuals_gls <- residuals(model_gls, type = "normalized")
  
  # ACF of GLS residuals
  png(file.path(results_dir, "acf_gls_residuals.png"), width = 800, height = 600, res = 120)
  acf(residuals_gls, main = "ACF of GLS Model (Normalized) Residuals", lag.max = 40)
  dev.off()
  cat("Saved: acf_gls_residuals.png\n")
  
  png(file.path(results_dir, "acf_gls_residuals_gg.png"), width = 800, height = 600, res = 120)
  print(ggAcf(residuals_gls, lag.max = 40) +
    ggtitle("ACF of GLS Model (Normalized) Residuals") +
    theme_minimal())
  dev.off()
  cat("Saved: acf_gls_residuals_gg.png\n")
  
  # Plot GLS residuals over time
  png(file.path(results_dir, "gls_residuals_over_time.png"), width = 1000, height = 600, res = 120)
  plot(df$TimeIndex, residuals_gls, type = "l", col = "darkgreen", lwd = 1,
       main = "GLS Model Residuals Over Time",
       xlab = "Time Index", ylab = "Normalized Residuals")
  abline(h = 0, col = "red", lty = 2, lwd = 2)
  dev.off()
  cat("Saved: gls_residuals_over_time.png\n")
}

# =============================================================================
# 7. ALTERNATIVE: DIFFERENCING (FIRST DIFFERENCES / RETURNS)
# =============================================================================

cat("\n\n")
cat("###########################################################\n")
cat("#                                                         #\n")
cat("#  ALTERNATIVE METHOD: DIFFERENCING (RETURNS MODEL)      #\n")
cat("#                                                         #\n")
cat("###########################################################\n\n")

# Create differenced data (returns)
df_diff <- df %>%
  mutate(
    amzn_diff = amzn_close - lag(amzn_close),
    googl_diff = googl_close - lag(googl_close)
  ) %>%
  filter(!is.na(amzn_diff) & !is.na(googl_diff))

cat("Observations after differencing:", nrow(df_diff), "\n")

# Fit differenced model
model_diff <- lm(amzn_diff ~ googl_diff, data = df_diff)

cat("\n========== DIFFERENCED MODEL SUMMARY ==========\n")
print(summary(model_diff))

# Save differenced model coefficients
coef_diff <- tidy(model_diff)
write.csv(coef_diff, file.path(results_dir, "model_diff_coefficients.csv"), row.names = FALSE)
cat("\nSaved: model_diff_coefficients.csv\n")

# Check autocorrelation in differenced model
cat("\n========== DURBIN-WATSON TEST (DIFFERENCED MODEL) ==========\n")
dw_test_diff <- dwtest(model_diff)
print(dw_test_diff)

if (dw_test_diff$p.value < 0.05) {
  cat("Result: Autocorrelation still present in differenced model (p < 0.05)\n")
} else {
  cat("Result: No significant autocorrelation in differenced model (p >= 0.05)\n")
}

# ACF of differenced model residuals
png(file.path(results_dir, "acf_diff_residuals.png"), width = 800, height = 600, res = 120)
acf(residuals(model_diff), main = "ACF of Differenced Model Residuals", lag.max = 40)
dev.off()
cat("Saved: acf_diff_residuals.png\n")

png(file.path(results_dir, "acf_diff_residuals_gg.png"), width = 800, height = 600, res = 120)
print(ggAcf(residuals(model_diff), lag.max = 40) +
  ggtitle("ACF of Differenced Model Residuals") +
  theme_minimal())
dev.off()
cat("Saved: acf_diff_residuals_gg.png\n")

# =============================================================================
# 8. MODEL COMPARISON
# =============================================================================

cat("\n\n")
cat("###########################################################\n")
cat("#                                                         #\n")
cat("#  MODEL COMPARISON SUMMARY                               #\n")
cat("#                                                         #\n")
cat("###########################################################\n\n")

# Create comparison table
# Extract HAC coefficients from the saved matrix
hac_matrix <- as.matrix(model_hac)
comparison_table <- data.frame(
  Model = c("OLS (Naive)", "OLS + HAC", "GLS (AR1)", "Differenced"),
  Beta_Intercept = c(
    coef(model_ols)[1],
    hac_matrix[1, "Estimate"],
    ifelse(!is.null(model_gls), coef(model_gls)[1], NA),
    coef(model_diff)[1]
  ),
  Beta_Slope = c(
    coef(model_ols)[2],
    hac_matrix[2, "Estimate"],
    ifelse(!is.null(model_gls), coef(model_gls)[2], NA),
    coef(model_diff)[2]
  ),
  SE_Intercept = c(
    summary(model_ols)$coefficients[1, 2],
    hac_matrix[1, "Std. Error"],
    ifelse(!is.null(model_gls), summary(model_gls)$tTable[1, 2], NA),
    summary(model_diff)$coefficients[1, 2]
  ),
  SE_Slope = c(
    summary(model_ols)$coefficients[2, 2],
    hac_matrix[2, "Std. Error"],
    ifelse(!is.null(model_gls), summary(model_gls)$tTable[2, 2], NA),
    summary(model_diff)$coefficients[2, 2]
  ),
  p_value_Slope = c(
    summary(model_ols)$coefficients[2, 4],
    hac_matrix[2, "Pr(>|t|)"],
    ifelse(!is.null(model_gls), summary(model_gls)$tTable[2, 4], NA),
    summary(model_diff)$coefficients[2, 4]
  ),
  R_squared = c(
    summary(model_ols)$r.squared,
    summary(model_ols)$r.squared,  # HAC doesn't change R²
    NA,  # GLS doesn't have R² in traditional sense
    summary(model_diff)$r.squared
  )
)

print(comparison_table)
write.csv(comparison_table, file.path(results_dir, "model_comparison.csv"), row.names = FALSE)
cat("\nSaved: model_comparison.csv\n")

# =============================================================================
# 9. DIAGNOSTIC PLOTS COMPARISON
# =============================================================================

cat("\n\n")
cat("###########################################################\n")
cat("#                                                         #\n")
cat("#  GENERATING COMPARATIVE DIAGNOSTIC PLOTS                #\n")
cat("#                                                         #\n")
cat("###########################################################\n\n")

# Standard OLS diagnostic plots
png(file.path(results_dir, "ols_diagnostic_plots.png"), width = 1200, height = 1200, res = 120)
par(mfrow = c(2, 2))
plot(model_ols)
dev.off()
cat("Saved: ols_diagnostic_plots.png\n")

# Compare residuals across models
png(file.path(results_dir, "residuals_comparison.png"), width = 1200, height = 800, res = 120)
if (!is.null(model_gls)) {
  par(mfrow = c(2, 2))
  plot(df$TimeIndex, residuals_ols, type = "l", col = "blue", 
       main = "OLS Residuals", xlab = "Time", ylab = "Residuals")
  abline(h = 0, col = "red", lty = 2)
  plot(df$TimeIndex, residuals_gls, type = "l", col = "darkgreen", 
       main = "GLS Residuals (Normalized)", xlab = "Time", ylab = "Residuals")
  abline(h = 0, col = "red", lty = 2)
  plot(df_diff$TimeIndex, residuals(model_diff), type = "l", col = "purple", 
       main = "Differenced Model Residuals", xlab = "Time", ylab = "Residuals")
  abline(h = 0, col = "red", lty = 2)
} else {
  par(mfrow = c(1, 2))
  plot(df$TimeIndex, residuals_ols, type = "l", col = "blue", 
       main = "OLS Residuals", xlab = "Time", ylab = "Residuals")
  abline(h = 0, col = "red", lty = 2)
  plot(df_diff$TimeIndex, residuals(model_diff), type = "l", col = "purple", 
       main = "Differenced Model Residuals", xlab = "Time", ylab = "Residuals")
  abline(h = 0, col = "red", lty = 2)
}
abline(h = 0, col = "red", lty = 2)
dev.off()
cat("Saved: residuals_comparison.png\n")

# =============================================================================
# 10. CONCLUSIONS
# =============================================================================

cat("\n\n")
cat("###########################################################\n")
cat("#                                                         #\n")
cat("#  CONCLUSIONS                                            #\n")
cat("#                                                         #\n")
cat("###########################################################\n\n")

cat("SUMMARY OF FINDINGS:\n\n")

cat("1. AUTOCORRELATION DETECTION:\n")
cat(sprintf("   - Durbin-Watson statistic (OLS): %.4f (p = %.4f)\n", 
            dw_test$statistic, dw_test$p.value))
if (dw_test$p.value < 0.05) {
  cat("   - Strong evidence of autocorrelation in OLS residuals\n")
  cat("   - ACF plot shows significant autocorrelation at multiple lags\n")
}

cat("\n2. MODEL COMPARISON:\n")
cat(sprintf("   - OLS Slope: %.4f (SE: %.4f, p: %.4e)\n", 
            coef(model_ols)[2], 
            summary(model_ols)$coefficients[2, 2],
            summary(model_ols)$coefficients[2, 4]))
cat(sprintf("   - HAC Slope: %.4f (SE: %.4f, p: %.4e)\n", 
            hac_matrix[2, "Estimate"], 
            hac_matrix[2, "Std. Error"],
            hac_matrix[2, "Pr(>|t|)"]))
if (!is.null(model_gls)) {
  cat(sprintf("   - GLS Slope: %.4f (SE: %.4f, p: %.4e)\n", 
              coef(model_gls)[2], 
              summary(model_gls)$tTable[2, 2],
              summary(model_gls)$tTable[2, 4]))
} else {
  cat("   - GLS: Not available\n")
}

cat("\n3. IMPLICATIONS:\n")
cat("   - OLS standard errors are too small due to autocorrelation\n")
cat("   - HAC corrects standard errors without changing coefficients\n")
cat("   - GLS provides more efficient estimates by modeling correlation structure\n")

cat("\n4. RECOMMENDATION:\n")
if (dw_test$p.value < 0.05) {
  cat("   - Use GLS or HAC methods for reliable inference\n")
  cat("   - GLS preferred for time series with known correlation structure\n")
  cat("   - HAC preferred when correlation structure is uncertain\n")
} else {
  cat("   - OLS is appropriate as no significant autocorrelation detected\n")
}

cat("\n\nAnalysis complete. All results saved to '", results_dir, "' directory.\n", sep = "")
cat("\n========== END OF ANALYSIS ==========\n")
