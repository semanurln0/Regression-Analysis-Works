# Regression Analysis Lab 1: by Sema Nur ALAN

library(readr)

# 1. Data Import
democracy <- read_csv("data.csv", locale=locale(encoding="UTF-8"), col_names=TRUE)
names(democracy) <- make.names(names(democracy), unique=TRUE)

# 2. Select variables
Y <- democracy$Overall_score
X <- democracy$Civil_liberties

# 3. Manual calculation (Least Squares Method)
n <- length(Y)
x_bar <- mean(X, na.rm=TRUE)
y_bar <- mean(Y, na.rm=TRUE)
Sxy <- sum((X - x_bar)*(Y - y_bar), na.rm=TRUE)
Sxx <- sum((X - x_bar)^2, na.rm=TRUE)
b1 <- Sxy / Sxx # Slope
b0 <- y_bar - b1 * x_bar # Intercept

# Predicted values
Y_hat <- b0 + b1 * X

# Error variance
error_var <- sum((Y - Y_hat)^2, na.rm=TRUE) / (n - 2)

# Coefficient of determination (R^2)
R2 <- sum((Y_hat - y_bar)^2, na.rm=TRUE) / sum((Y - y_bar)^2, na.rm=TRUE)

# 4. Hypothesis test for slope
se_b1 <- sqrt(error_var / Sxx)
t_b1 <- b1 / se_b1
p_value <- 2 * pt(-abs(t_b1), df=n-2)

# 5. Scatter plot with regression line and 90% confidence interval
plot(X, Y, main="Democracy Index: Overall Score vs Civil Liberties", xlab="Civil Liberties", ylab="Overall Score", pch=19)
abline(b0, b1, col="blue", lwd=2)

conf_level <- 0.90
model <- lm(Y ~ X)
CI <- predict(model, interval="confidence", level=conf_level)
lines(X, CI[,2], col="red", lty=2) # lower
lines(X, CI[,3], col="red", lty=2) # upper

PI <- predict(model, interval="prediction", level=conf_level)
outliers <- which(Y < PI[,2] | Y > PI[,3])
points(X[outliers], Y[outliers], col="red", pch=19)

# Print results only
cat(
  "Intercept:", b0, 
  "\nSlope:", b1, 
  "\nError Variance:", error_var, 
  "\nR^2:", R2, 
  "\nSlope p-value:", p_value, "\n"
)

# Regression summary (no residuals, no confidence predictions printed)
summary(model)