suppressPackageStartupMessages({
  library(tidyverse)
  library(broom)
  library(car)
  library(lmtest)
  library(sandwich)
})

# 1. DATA IMPORT AND PREPARATION

data_path <- "data.csv"
df <- read.csv(data_path, stringsAsFactors = FALSE, fileEncoding = "UTF-8")
names(df) <- make.names(names(df), unique = TRUE)

# Display data structure
cat("\n========== DATA STRUCTURE ==========\n")
cat("Number of rows:", nrow(df), "\n")
cat("Number of columns:", ncol(df), "\n")
cat("\nColumn names:\n")
print(names(df))
cat("\nData structure:\n")
str(df)

# Define dependent variable: Loan_Interest (interest rate)
y_name <- "Loan_Interest"

# Verify dependent variable exists
if (!(y_name %in% names(df))) {
  stop("Dependent variable 'Loan_Interest' not found in the data!")
}

# 2. VARIABLE SELECTION AND PREPARATION

# Define categorical variables that need to be converted to factors
categorical_vars <- c(
  "Loan_status", "Type", "Credit_Rating", "Gender", 
  "Main_Source_of_Income", "Duration_of_Income", "Education",
  "Place_of_Living", "Family_status", "Type_of_Asset", 
  "Open_Debts", "Age.group", "Išlaidų...group"
)

# Convert to factors
for (var in categorical_vars) {
  if (var %in% names(df)) {
    df[[var]] <- as.factor(df[[var]])
  }
}

# Select key predictors for the model based on task requirements
# These are logically related to interest rate determination
key_predictors <- c(
  "Loan_Amount",                # Loan amount
  "Loan_Duration",              # Loan term
  "Family_income",              # Family income
  "Individual_monthly_income",  # Individual income
  "Credit_Rating_Numerical",    # Credit rating (numerical)
  "Age",                        # Client age
  "Education",                  # Education (categorical)
  "Gender",                     # Gender (categorical)
  "Probability_of_Default"      # Probability of default
)

# Filter to predictors that exist in data
available_predictors <- key_predictors[key_predictors %in% names(df)]
cat("\n========== SELECTED PREDICTORS ==========\n")
print(available_predictors)

# Create working dataset with only needed columns
model_vars <- c(y_name, available_predictors)
df_model <- df[, model_vars, drop = FALSE]

# Remove rows with missing values
df_complete <- df_model[complete.cases(df_model), ]
cat("\nRows after removing NAs:", nrow(df_complete), "out of", nrow(df_model), "\n")

# Summary statistics
cat("\n========== SUMMARY STATISTICS ==========\n")
print(summary(df_complete))

# 3. MODEL 1: WITH PROBABILITY OF DEFAULT

cat("\n\n")
cat("###########################################################\n")
cat("#                                                         #\n")
cat("#  MODEL 1: WITH PROBABILITY OF DEFAULT                   #\n")
cat("#                                                         #\n")
cat("###########################################################\n\n")

# Build formula for Model 1 (with Probability_of_Default)
predictors_model1 <- available_predictors
formula_model1 <- as.formula(paste(y_name, "~", paste(predictors_model1, collapse = " + ")))
cat("Model 1 Formula:\n")
print(formula_model1)

# Fit Model 1
model1 <- lm(formula_model1, data = df_complete)

# Model 1 Summary
cat("\n========== MODEL 1 SUMMARY ==========\n")
print(summary(model1))

# Extract R-squared
r2_model1 <- summary(model1)$r.squared
adj_r2_model1 <- summary(model1)$adj.r.squared
cat("\nModel 1 R-squared:", r2_model1, "\n")
cat("Model 1 Adjusted R-squared:", adj_r2_model1, "\n")


# 4. MODEL 2: WITHOUT PROBABILITY OF DEFAULT

cat("\n\n")
cat("###########################################################\n")
cat("#                                                         #\n")
cat("#  MODEL 2: WITHOUT PROBABILITY OF DEFAULT                #\n")
cat("#                                                         #\n")
cat("###########################################################\n\n")

# Build formula for Model 2 (without Probability_of_Default)
predictors_model2 <- setdiff(available_predictors, "Probability_of_Default")
formula_model2 <- as.formula(paste(y_name, "~", paste(predictors_model2, collapse = " + ")))
cat("Model 2 Formula:\n")
print(formula_model2)

# Fit Model 2
model2 <- lm(formula_model2, data = df_complete)

# Model 2 Summary
cat("\n========== MODEL 2 SUMMARY ==========\n")
print(summary(model2))

# Extract R-squared
r2_model2 <- summary(model2)$r.squared
adj_r2_model2 <- summary(model2)$adj.r.squared
cat("\nModel 2 R-squared:", r2_model2, "\n")
cat("Model 2 Adjusted R-squared:", adj_r2_model2, "\n")


# 5. VIF ANALYSIS (MULTICOLLINEARITY CHECK)


cat("\n\n")
cat("###########################################################\n")
cat("#                                                         #\n")
cat("#  VIF ANALYSIS (MULTICOLLINEARITY CHECK)                 #\n")
cat("#                                                         #\n")
cat("###########################################################\n\n")

# VIF for Model 1
cat("========== VIF FOR MODEL 1 ==========\n")
vif_model1 <- tryCatch(
  car::vif(model1),
  error = function(e) {
    cat("VIF calculation error:", e$message, "\n")
    NULL
  }
)
if (!is.null(vif_model1)) {
  print(vif_model1)
  if (is.matrix(vif_model1)) {
    cat("\nVariables with VIF > 5 (Model 1):\n")
    high_vif <- vif_model1[vif_model1[,1] > 5, , drop = FALSE]
    if (nrow(high_vif) > 0) print(high_vif) else cat("None\n")
  } else {
    cat("\nVariables with VIF > 5 (Model 1):\n")
    high_vif <- vif_model1[vif_model1 > 5]
    if (length(high_vif) > 0) print(high_vif) else cat("None\n")
  }
}

# VIF for Model 2
cat("\n========== VIF FOR MODEL 2 ==========\n")
vif_model2 <- tryCatch(
  car::vif(model2),
  error = function(e) {
    cat("VIF calculation error:", e$message, "\n")
    NULL
  }
)
if (!is.null(vif_model2)) {
  print(vif_model2)
  if (is.matrix(vif_model2)) {
    cat("\nVariables with VIF > 5 (Model 2):\n")
    high_vif <- vif_model2[vif_model2[,1] > 5, , drop = FALSE]
    if (nrow(high_vif) > 0) print(high_vif) else cat("None\n")
  } else {
    cat("\nVariables with VIF > 5 (Model 2):\n")
    high_vif <- vif_model2[vif_model2 > 5]
    if (length(high_vif) > 0) print(high_vif) else cat("None\n")
  }
}


# 6. RESIDUAL DIAGNOSTICS

cat("\n\n")
cat("###########################################################\n")
cat("#                                                         #\n")
cat("#  RESIDUAL DIAGNOSTICS                                   #\n")
cat("#                                                         #\n")
cat("###########################################################\n\n")

# Create results directory
results_dir <- "results"
if (!dir.exists(results_dir)) dir.create(results_dir)

# ----- MODEL 1 DIAGNOSTICS -----
cat("========== MODEL 1 DIAGNOSTICS ==========\n")

# Breusch-Pagan Test (Homoscedasticity)
cat("\n--- Breusch-Pagan Test (Model 1) ---\n")
bp_test1 <- tryCatch(
  lmtest::bptest(model1),
  error = function(e) {
    cat("BP test error:", e$message, "\n")
    NULL
  }
)
if (!is.null(bp_test1)) {
  print(bp_test1)
  if (bp_test1$p.value < 0.05) {
    cat("Interpretation: Evidence of heteroscedasticity (p < 0.05)\n")
  } else {
    cat("Interpretation: No significant evidence of heteroscedasticity (p >= 0.05)\n")
  }
}

# Shapiro-Wilk Test (Normality of Residuals)
cat("\n--- Shapiro-Wilk Test (Model 1) ---\n")
resids1 <- residuals(model1)
# Shapiro test has limit of 5000 observations - sample if needed
if (length(resids1) <= 5000) {
  sw_test1 <- shapiro.test(resids1)
} else {
  set.seed(123)
  sw_test1 <- shapiro.test(sample(resids1, 5000))
  cat("(Test performed on 5000 sampled residuals)\n")
}
print(sw_test1)
if (sw_test1$p.value < 0.05) {
  cat("Interpretation: Residuals are not normally distributed (p < 0.05)\n")
} else {
  cat("Interpretation: Residuals appear normally distributed (p >= 0.05)\n")
}

# Durbin-Watson Test (Autocorrelation)
cat("\n--- Durbin-Watson Test (Model 1) ---\n")
dw_test1 <- tryCatch(
  lmtest::dwtest(model1),
  error = function(e) {
    cat("DW test error:", e$message, "\n")
    NULL
  }
)
if (!is.null(dw_test1)) print(dw_test1)

# ----- MODEL 2 DIAGNOSTICS -----
cat("\n\n========== MODEL 2 DIAGNOSTICS ==========\n")

# Breusch-Pagan Test (Homoscedasticity)
cat("\n--- Breusch-Pagan Test (Model 2) ---\n")
bp_test2 <- tryCatch(
  lmtest::bptest(model2),
  error = function(e) {
    cat("BP test error:", e$message, "\n")
    NULL
  }
)
if (!is.null(bp_test2)) {
  print(bp_test2)
  if (bp_test2$p.value < 0.05) {
    cat("Interpretation: Evidence of heteroscedasticity (p < 0.05)\n")
  } else {
    cat("Interpretation: No significant evidence of heteroscedasticity (p >= 0.05)\n")
  }
}

# Shapiro-Wilk Test (Normality of Residuals)
cat("\n--- Shapiro-Wilk Test (Model 2) ---\n")
resids2 <- residuals(model2)
if (length(resids2) <= 5000) {
  sw_test2 <- shapiro.test(resids2)
} else {
  set.seed(123)
  sw_test2 <- shapiro.test(sample(resids2, 5000))
  cat("(Test performed on 5000 sampled residuals)\n")
}
print(sw_test2)
if (sw_test2$p.value < 0.05) {
  cat("Interpretation: Residuals are not normally distributed (p < 0.05)\n")
} else {
  cat("Interpretation: Residuals appear normally distributed (p >= 0.05)\n")
}

# Durbin-Watson Test (Autocorrelation)
cat("\n--- Durbin-Watson Test (Model 2) ---\n")
dw_test2 <- tryCatch(
  lmtest::dwtest(model2),
  error = function(e) {
    cat("DW test error:", e$message, "\n")
    NULL
  }
)
if (!is.null(dw_test2)) print(dw_test2)


# 7. DIAGNOSTIC PLOTS


cat("\n\n")
cat("###########################################################\n")
cat("#                                                         #\n")
cat("#  GENERATING DIAGNOSTIC PLOTS                            #\n")
cat("#                                                         #\n")
cat("###########################################################\n\n")

# Model 1 diagnostic plots
png(file.path(results_dir, "model1_residuals_vs_fitted.png"), width = 800, height = 600)
plot(model1, which = 1, main = "Model 1: Residuals vs Fitted")
dev.off()
cat("Saved: model1_residuals_vs_fitted.png\n")

png(file.path(results_dir, "model1_qq_plot.png"), width = 800, height = 600)
plot(model1, which = 2, main = "Model 1: Normal Q-Q")
dev.off()
cat("Saved: model1_qq_plot.png\n")

png(file.path(results_dir, "model1_scale_location.png"), width = 800, height = 600)
plot(model1, which = 3, main = "Model 1: Scale-Location")
dev.off()
cat("Saved: model1_scale_location.png\n")

png(file.path(results_dir, "model1_cooks_distance.png"), width = 800, height = 600)
plot(model1, which = 4, main = "Model 1: Cook's Distance")
dev.off()
cat("Saved: model1_cooks_distance.png\n")

# Model 2 diagnostic plots
png(file.path(results_dir, "model2_residuals_vs_fitted.png"), width = 800, height = 600)
plot(model2, which = 1, main = "Model 2: Residuals vs Fitted")
dev.off()
cat("Saved: model2_residuals_vs_fitted.png\n")

png(file.path(results_dir, "model2_qq_plot.png"), width = 800, height = 600)
plot(model2, which = 2, main = "Model 2: Normal Q-Q")
dev.off()
cat("Saved: model2_qq_plot.png\n")

png(file.path(results_dir, "model2_scale_location.png"), width = 800, height = 600)
plot(model2, which = 3, main = "Model 2: Scale-Location")
dev.off()
cat("Saved: model2_scale_location.png\n")

png(file.path(results_dir, "model2_cooks_distance.png"), width = 800, height = 600)
plot(model2, which = 4, main = "Model 2: Cook's Distance")
dev.off()
cat("Saved: model2_cooks_distance.png\n")


# 8. MODEL COMPARISON SUMMARY


cat("\n\n")
cat("###########################################################\n")
cat("#                                                         #\n")
cat("#  MODEL COMPARISON SUMMARY                               #\n")
cat("#                                                         #\n")
cat("###########################################################\n\n")

comparison_table <- data.frame(
  Metric = c("R-squared", "Adjusted R-squared", "AIC", "BIC", "Residual Std. Error"),
  Model1_With_PD = c(
    round(r2_model1, 4),
    round(adj_r2_model1, 4),
    round(AIC(model1), 2),
    round(BIC(model1), 2),
    round(summary(model1)$sigma, 4)
  ),
  Model2_Without_PD = c(
    round(r2_model2, 4),
    round(adj_r2_model2, 4),
    round(AIC(model2), 2),
    round(BIC(model2), 2),
    round(summary(model2)$sigma, 4)
  )
)

print(comparison_table)

# Save comparison table
write.csv(comparison_table, file.path(results_dir, "model_comparison.csv"), row.names = FALSE)
cat("\nSaved: model_comparison.csv\n")


# 9. SIGNIFICANT PREDICTORS ANALYSIS


cat("\n\n")
cat("###########################################################\n")
cat("#                                                         #\n")
cat("#  SIGNIFICANT PREDICTORS (alpha = 0.05)                  #\n")
cat("#                                                         #\n")
cat("###########################################################\n\n")

# Model 1 significant predictors
cat("========== MODEL 1 SIGNIFICANT PREDICTORS ==========\n")
coef_model1 <- tidy(model1)
sig_model1 <- coef_model1[coef_model1$p.value < 0.05, ]
print(sig_model1)

# Model 2 significant predictors
cat("\n========== MODEL 2 SIGNIFICANT PREDICTORS ==========\n")
coef_model2 <- tidy(model2)
sig_model2 <- coef_model2[coef_model2$p.value < 0.05, ]
print(sig_model2)

# 10. SAVE MODEL COEFFICIENTS

# Save coefficients to CSV
write.csv(coef_model1, file.path(results_dir, "model1_coefficients.csv"), row.names = FALSE)
write.csv(coef_model2, file.path(results_dir, "model2_coefficients.csv"), row.names = FALSE)
cat("\nSaved: model1_coefficients.csv, model2_coefficients.csv\n")

# Save model objects
saveRDS(model1, file.path(results_dir, "model1.rds"))
saveRDS(model2, file.path(results_dir, "model2.rds"))
cat("Saved: model1.rds, model2.rds\n")


# 11. FINAL CONCLUSIONS

cat("\n\n")
cat("###########################################################\n")
cat("#                                                         #\n")
cat("#  CONCLUSIONS                                            #\n")
cat("#                                                         #\n")
cat("###########################################################\n\n")

cat("MODEL EQUATIONS:\n\n")

# Model 1 equation
cat("Model 1 (with Probability of Default):\n")
coefs1 <- coef(model1)
cat(paste0(y_name, " = ", round(coefs1[1], 4)))
for (i in 2:length(coefs1)) {
  sign <- ifelse(coefs1[i] >= 0, " + ", " - ")
  cat(paste0(sign, round(abs(coefs1[i]), 4), " * ", names(coefs1)[i]))
}
cat("\n\n")

# Model 2 equation
cat("Model 2 (without Probability of Default):\n")
coefs2 <- coef(model2)
cat(paste0(y_name, " = ", round(coefs2[1], 4)))
for (i in 2:length(coefs2)) {
  sign <- ifelse(coefs2[i] >= 0, " + ", " - ")
  cat(paste0(sign, round(abs(coefs2[i]), 4), " * ", names(coefs2)[i]))
}
cat("\n\n")

# Summary analysis
cat("SUMMARY ANALYSIS:\n\n")

cat("1. R-squared Comparison:\n")
cat(paste0("   - Model 1 (with PD): R² = ", round(r2_model1, 4), ", Adj-R² = ", round(adj_r2_model1, 4), "\n"))
cat(paste0("   - Model 2 (without PD): R² = ", round(r2_model2, 4), ", Adj-R² = ", round(adj_r2_model2, 4), "\n"))
r2_diff <- r2_model1 - r2_model2
cat(paste0("   - Difference: ", round(r2_diff * 100, 2), "% improvement with Probability_of_Default\n\n"))

cat("2. Model Fit:\n")
if (r2_model1 > 0.5) {
  cat("   - Model 1 explains more than 50% of variance in interest rate.\n")
} else {
  cat("   - Model 1 explains less than 50% of variance - moderate fit.\n")
}

cat("\n3. Effect of Probability of Default:\n")
if ("Probability_of_Default" %in% sig_model1$term) {
  pd_coef <- coef_model1[coef_model1$term == "Probability_of_Default", ]
  cat(paste0("   - Probability_of_Default is statistically significant (p = ", 
             format(pd_coef$p.value, scientific = TRUE), ")\n"))
  cat(paste0("   - For each 1 unit increase in Probability_of_Default, interest rate changes by ",
             round(pd_coef$estimate, 4), " percentage points\n"))
} else {
  cat("   - Probability_of_Default is NOT statistically significant at alpha = 0.05\n")
}

cat("\n")
cat("Analysis complete. All results saved to '", results_dir, "' directory.\n", sep = "")
