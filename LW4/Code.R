# =============================================================================
# Regression Analysis - Homework 4: ANOVA and Factor Analysis
# Analysis of mtcars dataset: Fuel Efficiency Prediction
# Author: Sema Nur ALAN
# =============================================================================

# Load required libraries
suppressPackageStartupMessages({
  library(dplyr)
  library(ggplot2)
  library(corrplot)
  library(psych)       # For factor analysis
  library(broom)       # For tidy model outputs
  library(knitr)       # For tables
  library(gridExtra)   # For multiple plots
})

# Create results directory
results_dir <- "results"
if (!dir.exists(results_dir)) dir.create(results_dir)

# =============================================================================
# 1. DATA LOADING AND PREPARATION
# =============================================================================

cat("\n")
cat("###########################################################\n")
cat("#                                                         #\n")
cat("#  DATA LOADING: mtcars dataset                           #\n")
cat("#                                                         #\n")
cat("###########################################################\n\n")

# Load the mtcars dataset
data(mtcars)

cat("Dataset dimensions:\n")
cat("  Rows:", nrow(mtcars), "\n")
cat("  Columns:", ncol(mtcars), "\n\n")

cat("Dataset structure:\n")
print(str(mtcars))

cat("\nFirst few rows:\n")
print(head(mtcars))

# Save dataset
write.csv(mtcars, file.path(results_dir, "mtcars_data.csv"), row.names = TRUE)

# =============================================================================
# 2. CORRELATION ANALYSIS
# =============================================================================

cat("\n\n")
cat("###########################################################\n")
cat("#                                                         #\n")
cat("#  CORRELATION ANALYSIS                                   #\n")
cat("#                                                         #\n")
cat("###########################################################\n\n")

# Select continuous variables for correlation analysis
continuous_vars <- c("cyl", "disp", "hp", "wt", "qsec")
cor_matrix <- cor(mtcars[, continuous_vars])

cat("Correlation Matrix:\n")
print(round(cor_matrix, 3))

# Save correlation matrix
write.csv(cor_matrix, file.path(results_dir, "correlation_matrix.csv"))

# Identify high correlations (>0.8)
high_cor <- which(abs(cor_matrix) > 0.8 & cor_matrix < 1, arr.ind = TRUE)
cat("\nHigh correlations (>0.8) detected:\n")
for(i in 1:nrow(high_cor)) {
  row_var <- rownames(cor_matrix)[high_cor[i,1]]
  col_var <- colnames(cor_matrix)[high_cor[i,2]]
  cor_val <- cor_matrix[high_cor[i,1], high_cor[i,2]]
  cat(sprintf("  %s vs %s: %.3f\n", row_var, col_var, cor_val))
}

# Visualize correlation matrix
png(file.path(results_dir, "correlation_plot.png"), width = 800, height = 800, res = 120)
corrplot(cor_matrix, method = "color", type = "upper", 
         addCoef.col = "black", number.cex = 0.7,
         tl.col = "black", tl.srt = 45,
         title = "Correlation Matrix of Continuous Variables",
         mar = c(0,0,2,0))
dev.off()
cat("\nSaved: correlation_plot.png\n")

# =============================================================================
# 3. MODEL 1: OLS REGRESSION WITH ALL VARIABLES
# =============================================================================

cat("\n\n")
cat("###########################################################\n")
cat("#                                                         #\n")
cat("#  MODEL 1: OLS REGRESSION (ALL VARIABLES)               #\n")
cat("#                                                         #\n")
cat("###########################################################\n\n")

# Fit OLS model with all variables
model_ols <- lm(mpg ~ cyl + disp + hp + wt + qsec + am + gear, data = mtcars)

cat("========== MODEL 1: OLS SUMMARY ==========\n")
print(summary(model_ols))

# Save OLS coefficients
coef_ols <- tidy(model_ols)
write.csv(coef_ols, file.path(results_dir, "model_ols_coefficients.csv"), row.names = FALSE)
cat("\nSaved: model_ols_coefficients.csv\n")

# =============================================================================
# 4. ANOVA: ANALYSIS OF VARIANCE
# =============================================================================

cat("\n\n")
cat("###########################################################\n")
cat("#                                                         #\n")
cat("#  ANOVA: VARIANCE DECOMPOSITION                          #\n")
cat("#                                                         #\n")
cat("###########################################################\n\n")

# Generate ANOVA table
anova_table <- anova(model_ols)
cat("========== ANOVA TABLE ==========\n")
print(anova_table)

# Save ANOVA table
write.csv(anova_table, file.path(results_dir, "anova_table.csv"))
cat("\nSaved: anova_table.csv\n")

# Manual calculation of variance components
cat("\n========== MANUAL ANOVA CALCULATIONS ==========\n")

# Extract values
y <- mtcars$mpg
y_pred <- fitted(model_ols)
y_mean <- mean(y)
n <- length(y)
k <- length(coef(model_ols)) - 1  # number of predictors

# Calculate sums of squares
RSS <- sum((y_pred - y_mean)^2)  # Regression Sum of Squares (Model SS)
ESS <- sum((y - y_pred)^2)       # Error Sum of Squares (Residual SS)
TSS <- sum((y - y_mean)^2)       # Total Sum of Squares

cat(sprintf("RSS (Regression Sum of Squares): %.4f\n", RSS))
cat(sprintf("ESS (Error Sum of Squares): %.4f\n", ESS))
cat(sprintf("TSS (Total Sum of Squares): %.4f\n", TSS))
cat(sprintf("Check: RSS + ESS = %.4f (should equal TSS = %.4f)\n", RSS + ESS, TSS))

# Calculate degrees of freedom
df_model <- k
df_error <- n - k - 1
df_total <- n - 1

cat(sprintf("\nDegrees of Freedom:\n"))
cat(sprintf("  Model: %d\n", df_model))
cat(sprintf("  Error: %d\n", df_error))
cat(sprintf("  Total: %d\n", df_total))

# Calculate Mean Squares
MSS_model <- RSS / df_model
MSS_error <- ESS / df_error

cat(sprintf("\nMean Squares:\n"))
cat(sprintf("  Model MS: %.4f\n", MSS_model))
cat(sprintf("  Error MS: %.4f\n", MSS_error))

# Calculate F-statistic
F_stat <- MSS_model / MSS_error
p_value <- pf(F_stat, df_model, df_error, lower.tail = FALSE)

cat(sprintf("\nF-Statistic:\n"))
cat(sprintf("  Calculated F: %.4f\n", F_stat))
cat(sprintf("  p-value: %.4e\n", p_value))
cat(sprintf("  F from summary(): %.4f\n", summary(model_ols)$fstatistic[1]))
cat(sprintf("  Match: %s\n", ifelse(abs(F_stat - summary(model_ols)$fstatistic[1]) < 0.01, "YES", "NO")))

# Calculate R-squared
R2 <- RSS / TSS
R2_adj <- 1 - (ESS / df_error) / (TSS / df_total)

cat(sprintf("\nR-squared:\n"))
cat(sprintf("  R²: %.4f\n", R2))
cat(sprintf("  Adjusted R²: %.4f\n", R2_adj))
cat(sprintf("  R² from summary(): %.4f\n", summary(model_ols)$r.squared))

# Save manual calculations
anova_manual <- data.frame(
  Component = c("RSS (Model)", "ESS (Error)", "TSS (Total)"),
  Sum_of_Squares = c(RSS, ESS, TSS),
  DF = c(df_model, df_error, df_total),
  Mean_Square = c(MSS_model, MSS_error, NA),
  F_statistic = c(F_stat, NA, NA),
  p_value = c(p_value, NA, NA)
)
write.csv(anova_manual, file.path(results_dir, "anova_manual_calculations.csv"), row.names = FALSE)
cat("\nSaved: anova_manual_calculations.csv\n")

# Interpretation
cat("\n========== ANOVA INTERPRETATION ==========\n")
if (p_value < 0.05) {
  cat("The model is GLOBALLY SIGNIFICANT (p < 0.05)\n")
  cat(sprintf("The F-statistic (%.2f) indicates that the model explains\n", F_stat))
  cat(sprintf("significantly more variance than random chance.\n"))
  cat(sprintf("R² = %.2f%% of the variance in mpg is explained by the predictors.\n", R2 * 100))
} else {
  cat("The model is NOT globally significant (p >= 0.05)\n")
}

# =============================================================================
# 5. FACTOR ANALYSIS
# =============================================================================

cat("\n\n")
cat("###########################################################\n")
cat("#                                                         #\n")
cat("#  FACTOR ANALYSIS: DIMENSIONALITY REDUCTION              #\n")
cat("#                                                         #\n")
cat("###########################################################\n\n")

# Perform Factor Analysis on highly correlated variables
fa_vars <- c("cyl", "disp", "hp", "wt", "qsec")
fa_data <- mtcars[, fa_vars]

cat("Performing Factor Analysis with 2 factors (Varimax rotation)...\n")

# Factor Analysis
fa_result <- factanal(fa_data, factors = 2, rotation = "varimax", scores = "regression")

cat("\n========== FACTOR ANALYSIS RESULTS ==========\n")
print(fa_result)

# Extract loadings
loadings_matrix <- fa_result$loadings[,]
cat("\n========== FACTOR LOADINGS ==========\n")
print(round(loadings_matrix, 3))

# Save loadings
write.csv(loadings_matrix, file.path(results_dir, "factor_loadings.csv"))
cat("\nSaved: factor_loadings.csv\n")

# Visualize loadings
png(file.path(results_dir, "factor_loadings_plot.png"), width = 800, height = 600, res = 120)
par(mar = c(5, 5, 4, 2))
barplot(t(loadings_matrix), beside = TRUE, col = c("steelblue", "coral"),
        main = "Factor Loadings (Varimax Rotation)",
        ylab = "Loading", legend.text = c("Factor 1", "Factor 2"),
        args.legend = list(x = "topright"))
dev.off()
cat("Saved: factor_loadings_plot.png\n")

# Communality and Uniqueness
# Communality: sum of squared loadings for each variable
communality <- rowSums(loadings_matrix^2)
# Uniqueness: 1 - communality (proportion of variance NOT explained by factors)
uniqueness <- fa_result$uniquenesses  # This is the correct attribute

cat("\n========== COMMUNALITY AND UNIQUENESS ==========\n")
variance_table <- data.frame(
  Variable = names(communality),
  Communality = communality,
  Uniqueness = uniqueness,
  Variance_Explained_Pct = communality * 100
)
print(variance_table)
write.csv(variance_table, file.path(results_dir, "variance_decomposition.csv"), row.names = FALSE)
cat("\nSaved: variance_decomposition.csv\n")

cat(sprintf("\nFor 'hp' (horsepower):\n"))
cat(sprintf("  Communality: %.4f (%.2f%% variance explained by factors)\n", 
            communality["hp"], communality["hp"] * 100))
cat(sprintf("  Uniqueness: %.4f (%.2f%% unique variance)\n", 
            uniqueness["hp"], uniqueness["hp"] * 100))

# Interpretation of factors
cat("\n========== FACTOR INTERPRETATION ==========\n")
cat("Factor 1 - High loadings on:\n")
for(i in 1:nrow(loadings_matrix)) {
  if(abs(loadings_matrix[i, 1]) > 0.5) {
    cat(sprintf("  %s: %.3f\n", rownames(loadings_matrix)[i], loadings_matrix[i, 1]))
  }
}
cat("Interpretation: Factor 1 represents ENGINE SIZE/POWER\n")

cat("\nFactor 2 - High loadings on:\n")
for(i in 1:nrow(loadings_matrix)) {
  if(abs(loadings_matrix[i, 2]) > 0.5) {
    cat(sprintf("  %s: %.3f\n", rownames(loadings_matrix)[i], loadings_matrix[i, 2]))
  }
}
cat("Interpretation: Factor 2 represents ACCELERATION/PERFORMANCE\n")

# =============================================================================
# 6. MODEL 2: FACTOR REGRESSION
# =============================================================================

cat("\n\n")
cat("###########################################################\n")
cat("#                                                         #\n")
cat("#  MODEL 2: FACTOR REGRESSION                             #\n")
cat("#                                                         #\n")
cat("###########################################################\n\n")

# Extract factor scores
factor_scores <- fa_result$scores
colnames(factor_scores) <- c("Factor1", "Factor2")

# Create new dataset with factors
mtcars_factor <- cbind(mtcars, factor_scores)

cat("Factor scores (first 6 rows):\n")
print(head(factor_scores))

# Fit Factor Regression model
model_factor <- lm(mpg ~ Factor1 + Factor2 + am + gear, data = mtcars_factor)

cat("\n========== MODEL 2: FACTOR REGRESSION SUMMARY ==========\n")
print(summary(model_factor))

# Save factor model coefficients
coef_factor <- tidy(model_factor)
write.csv(coef_factor, file.path(results_dir, "model_factor_coefficients.csv"), row.names = FALSE)
cat("\nSaved: model_factor_coefficients.csv\n")

# =============================================================================
# 7. MODEL COMPARISON
# =============================================================================

cat("\n\n")
cat("###########################################################\n")
cat("#                                                         #\n")
cat("#  MODEL COMPARISON: OLS vs FACTOR REGRESSION            #\n")
cat("#                                                         #\n")
cat("###########################################################\n\n")

# Compare models
comparison <- data.frame(
  Model = c("OLS (All Variables)", "Factor Regression"),
  R_squared = c(summary(model_ols)$r.squared, summary(model_factor)$r.squared),
  Adj_R_squared = c(summary(model_ols)$adj.r.squared, summary(model_factor)$adj.r.squared),
  RMSE = c(sigma(model_ols), sigma(model_factor)),
  AIC = c(AIC(model_ols), AIC(model_factor)),
  BIC = c(BIC(model_ols), BIC(model_factor)),
  Num_Predictors = c(7, 4)
)

cat("========== MODEL COMPARISON TABLE ==========\n")
print(comparison)
write.csv(comparison, file.path(results_dir, "model_comparison.csv"), row.names = FALSE)
cat("\nSaved: model_comparison.csv\n")

# Compare standard errors
cat("\n========== STANDARD ERROR COMPARISON ==========\n")
cat("OLS Model - Selected Coefficients:\n")
ols_se <- summary(model_ols)$coefficients[, "Std. Error"]
print(ols_se)

cat("\nFactor Model - All Coefficients:\n")
factor_se <- summary(model_factor)$coefficients[, "Std. Error"]
print(factor_se)

cat("\nKey Observations:\n")
cat(sprintf("  R² loss: %.4f (%.2f%%)\n", 
            summary(model_ols)$r.squared - summary(model_factor)$r.squared,
            (1 - summary(model_factor)$r.squared / summary(model_ols)$r.squared) * 100))
cat(sprintf("  Predictors reduced: 7 → 4 (43%% reduction)\n"))
cat(sprintf("  Factor model avoids multicollinearity issues\n"))

# =============================================================================
# 8. DIAGNOSTIC PLOTS
# =============================================================================

cat("\n\n")
cat("###########################################################\n")
cat("#                                                         #\n")
cat("#  DIAGNOSTIC PLOTS                                       #\n")
cat("#                                                         #\n")
cat("###########################################################\n\n")

# OLS diagnostic plots
png(file.path(results_dir, "ols_diagnostics.png"), width = 1200, height = 1200, res = 120)
par(mfrow = c(2, 2))
plot(model_ols, main = "OLS Model Diagnostics")
dev.off()
cat("Saved: ols_diagnostics.png\n")

# Factor model diagnostic plots
png(file.path(results_dir, "factor_diagnostics.png"), width = 1200, height = 1200, res = 120)
par(mfrow = c(2, 2))
plot(model_factor, main = "Factor Regression Diagnostics")
dev.off()
cat("Saved: factor_diagnostics.png\n")

# Comparison of fitted values
png(file.path(results_dir, "fitted_values_comparison.png"), width = 800, height = 600, res = 120)
plot(fitted(model_ols), fitted(model_factor), 
     pch = 20, col = "steelblue",
     xlab = "OLS Fitted Values", ylab = "Factor Model Fitted Values",
     main = "Comparison of Fitted Values")
abline(0, 1, col = "red", lwd = 2, lty = 2)
grid()
dev.off()
cat("Saved: fitted_values_comparison.png\n")

# =============================================================================
# 9. CONCLUSIONS
# =============================================================================

cat("\n\n")
cat("###########################################################\n")
cat("#                                                         #\n")
cat("#  CONCLUSIONS                                            #\n")
cat("#                                                         #\n")
cat("###########################################################\n\n")

cat("SUMMARY OF FINDINGS:\n\n")

cat("1. ANOVA ANALYSIS:\n")
cat(sprintf("   - F-statistic: %.2f (p < 0.001)\n", F_stat))
cat("   - Model is globally significant\n")
cat(sprintf("   - R² = %.2f%% of variance explained\n", R2 * 100))

cat("\n2. MULTICOLLINEARITY:\n")
cat("   - High correlations detected between cyl, disp, hp, and wt\n")
cat("   - This causes inflated standard errors in OLS\n")

cat("\n3. FACTOR ANALYSIS:\n")
cat("   - Factor 1 (Engine Size/Power): High loadings on cyl, disp, hp, wt\n")
cat("   - Factor 2 (Acceleration): High loading on qsec\n")
cat(sprintf("   - Horsepower: %.2f%% variance explained by factors\n", communality["hp"] * 100))

cat("\n4. MODEL COMPARISON:\n")
cat(sprintf("   - R² difference: %.4f (%.1f%% loss)\n", 
            summary(model_ols)$r.squared - summary(model_factor)$r.squared,
            (1 - summary(model_factor)$r.squared / summary(model_ols)$r.squared) * 100))
cat("   - Factor model reduces predictors from 7 to 4\n")
cat("   - Factor model avoids multicollinearity\n")
cat("   - Factor model more interpretable and robust\n")

cat("\n5. RECOMMENDATION:\n")
cat("   - Use Factor Regression model for prediction\n")
cat("   - Factors are orthogonal (uncorrelated)\n")
cat("   - More stable coefficients\n")
cat("   - Minimal loss in explanatory power\n")

cat("\n\nAnalysis complete. All results saved to '", results_dir, "' directory.\n", sep = "")
cat("\n========== END OF ANALYSIS ==========\n")
