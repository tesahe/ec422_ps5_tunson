# Problem Set 5 , Tesahe Tunson, EC 422, 12/07/2026

library(tidyverse)
library(fpp3)
library(glmnet)
library(ranger)
library(xgboost)
library(fredr)
library(pROC)


fm <- read_csv("data/fredmd_transformed.csv", show_col_types = FALSE)
dim(fm)

fm_u <- fm |>
  mutate(y_next = lead(UNRATE)) |>     # next month's change in the unemployment rate
  filter(!is.na(y_next))

X <- fm_u |> select(-date, -y_next) |> as.matrix()   # predictors: all series this month
y <- fm_u$y_next                                     # target: next month's change

train <- fm_u$date < as.Date("1979-12-01")                                     # 1960-1979
val   <- fm_u$date >= as.Date("1979-12-01") & fm_u$date < as.Date("1989-12-01") # 1980-1989

X_train <- X[train, ]
y_train <- y[train]
X_val   <- X[val, ]
y_val   <- y[val]

mean(y_train) # 0.002531646
mean(y_val) # -0.005

# The means are very close to zero, with 0.0025 and -0.005. 
# Training change = 0.0025 * 237 = 0.6 p.p
# Validation set = -0.005 x 120 = -0.6 pp
# The level doesn't trend, the percentage point changes are very low and the 
# unemployment rate ends a little higher or lower each period. It has no upward
# or downward drift.

 #2.2

grid <- 10^seq(2, -3, length.out = 60)

fit_lasso <- glmnet(X_train, y_train, alpha = 1, lambda = grid)
fit_ridge <- glmnet(X_train, y_train, alpha = 0, lambda = grid)

validation <- bind_rows(
  tibble(method = "Lasso", lambda = grid,
         rmse = sqrt(colMeans((y_val - predict(fit_lasso, X_val))^2))),
  tibble(method = "Ridge", lambda = grid,
         rmse = sqrt(colMeans((y_val - predict(fit_ridge, X_val))^2))))

ggplot(validation, aes(lambda, rmse, color = method)) +
  geom_line() +
  scale_x_log10() +
  labs(title = "Validation RMSE, 1980-1989",
       x = "lambda (log scale)", y = "RMSE", color = NULL) +
  theme_minimal()

lam_lasso <- grid[which.min(validation$rmse[validation$method == "Lasso"])]
lam_ridge <- grid[which.min(validation$rmse[validation$method == "Ridge"])]
c(lasso = lam_lasso, ridge = lam_ridge)

# lasso = 0.01263848, ridge = 0.2863168
# When the lambda is very large, the parameters are shrunk to 0. This is underfitting
# with high bias as you get little information from the predictors. The RMSE is large
# as the forecast is just the training sample average change.
# When the lambda is small, the RMSE goes up again.The model overfits as it has too many predictors
# with 121 predictors and only 237 months of training data.
# Each end is going too far on one side, either overfitting or underfitting.
# At the bottom of each curve the penalty is in the best spot, lowering the RMSE.

# 2.3

first <- fm_u$date < as.Date("1989-12-01")
b <- coef(glmnet(X[first, ], y[first], alpha = 1, lambda = grid), s = lam_lasso)

kept <- tibble(series = rownames(b), beta = b[, 1]) |>
  filter(series != "(Intercept)", beta != 0) |>
  arrange(desc(abs(beta)))

kept
nrow(kept)

# The lasso keps 19 of the 121 series. The signs of all the top five are negative
# except CUSR... (CPI: Services). This makes sense for the next month's change in unemployment
# because the four top series are All Employees Trade: Transportation & Utilities, Nondurable goods,
# IP: Materials, and Housing Starts, West. Fast employment trade should lower unemployment. Faster
# industrial growth for materials means a stronger economy => lower unemployment. 
# More housing should also show economy growth. CPI: Services is weird that it's negative,
# I'm unsure about that one. UNRATE is not among them.

# 2.4

origins <- which(fm_u$date >= as.Date("1989-12-01"))
own <- X[, "UNRATE"]           # this month's change in unemployment, for the AR(1)

e_ar <- e_ridge <- e_lasso <- n_kept <- numeric(length(origins))
for (j in seq_along(origins)) {
  T <- origins[j]
  tr <- 1:(T - 1)               # rows in this training sample
  e_ar[j] <- y[T] - sum(coef(lm(y[tr] ~ own[tr])) * c(1, own[T]))
  f_r <- glmnet(X[tr, ], y[tr], alpha = 0, lambda = grid)
  f_l <- glmnet(X[tr, ], y[tr], alpha = 1, lambda = grid)
  e_ridge[j] <- y[T] - predict(f_r, X[T, ], s = lam_ridge)
  e_lasso[j] <- y[T] - predict(f_l, X[T, ], s = lam_lasso)
  n_kept[j] <- sum(coef(f_l, s = lam_lasso)[-1] != 0)
}

unrate_results <- tibble(
  Model = c("AR(1)", "Ridge", "Lasso"),
  RMSE = sqrt(c(mean(e_ar^2), mean(e_ridge^2), mean(e_lasso^2))),
  MAE = c(mean(abs(e_ar)), mean(abs(e_ridge)), mean(abs(e_lasso))))
unrate_results
#  A tibble: 3 × 3
#Model  RMSE   MAE
#<chr> <dbl> <dbl>
#1 AR(1) 0.152 0.116
#2 Ridge 0.144 0.111
#3 Lasso 0.136 0.107

# 2.4a 
length(origins)
# There are 360 forecasts in this horse race. 30 years at 12 months each year.
# The lasso forecasts best overall, with both lower RMSE and MAE than ridge and AR(1)
# Ridge cuts RMSE by 5.3% relative to AR(1)

# 2.4b 
forecast::dm.test(e_ar, e_lasso, h = 1, power = 2)

# p = 0.001697, DM = 3.8003. 0.0016 < 0.05, so we reject the null hypothesis that AR(1) 
# and lasso are equally accurate. DM is positive, so AR(1) has larger squared errors.
# We conclude that lasso is more accurate that AR(1), and this is statistically significant.

#2.4c
plot(fm_u$date[origins], n_kept, type = "l",
     main = "Number of Series Kept by the Lasso",
     xlab = "Date", ylab = "Series kept")
# The lasso does not keep the same amount of series in every training sample. 
# n_kept is around 18 in 1990, up to 24 around 1996, and down to 16 around 2012. 
# The lasso always keeps a small set, at least 14 of the series with no crazy jumps.
# There is probably a core set of predictors that are always kept, 
# so I would say the choice is stable, it just tests swapping predictors in some cases.

# 2.5 
penalized_race <- function(target) {
  d <- fm |> mutate(y_next = lead(.data[[target]])) |> filter(!is.na(y_next))
  X <- d |> select(-date, -y_next) |> as.matrix()
  y <- d$y_next
  own <- X[, target]
  train <- d$date < as.Date("1979-12-01")
  val   <- d$date >= as.Date("1979-12-01") & d$date < as.Date("1989-12-01")
  lam <- c(ridge = 0, lasso = 1) |>            # choose lambda on the validation sample
    map_dbl(function(a) {
      f <- glmnet(X[train, ], y[train], alpha = a, lambda = grid)
      grid[which.min(colMeans((y[val] - predict(f, X[val, ]))^2))]
    })
  origins <- which(d$date >= as.Date("1989-12-01"))
  e_ar <- e_ridge <- e_lasso <- numeric(length(origins))
  for (j in seq_along(origins)) {
    T <- origins[j]
    tr <- 1:(T - 1)
    e_ar[j] <- y[T] - sum(coef(lm(y[tr] ~ own[tr])) * c(1, own[T]))
    f_r <- glmnet(X[tr, ], y[tr], alpha = 0, lambda = grid)
    f_l <- glmnet(X[tr, ], y[tr], alpha = 1, lambda = grid)
    e_ridge[j] <- y[T] - predict(f_r, X[T, ], s = lam["ridge"])
    e_lasso[j] <- y[T] - predict(f_l, X[T, ], s = lam["lasso"])
  }
  tibble(target,
         RMSE_AR = sqrt(mean(e_ar^2)),
         RMSE_ridge = sqrt(mean(e_ridge^2)),
         RMSE_lasso = sqrt(mean(e_lasso^2)))
}

penalized_race("UNRATE")    # should match your results in 2.4
penalized_race("HOUST")

# UNRATE matches my results from 2.4 
# For housing starts, RMSE_lasso is lower at 0.0761 compared to ridge at 0.102.
# Lasso is about tied with AR, with AR being slightly worse at 0.0765.
# Ridge does so much worse here than for unemployment because the full forecast 
# is a bunch of loosely related series, while ridge's error penalty grows with the 
# square of parameters, one big parameter gets a lot of weight => shrunk.
# ridge is trying to do a dense problem, but this doesn't fit.







