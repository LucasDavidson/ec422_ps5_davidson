# EC 422 Problem Set 5

# Load packages
library(tidyverse)
library(fpp3)
library(glmnet)
library(ranger)
library(xgboost)
library(fredr)
library(pROC)

# 2.1a

fm <- read_csv("data/fredmd_transformed.csv", show_col_types = FALSE)
dim(fm)

fm_u <- fm |>
  mutate(y_next = lead(UNRATE)) |>
  filter(!is.na(y_next))

X <- fm_u |> select(-date, -y_next) |> as.matrix()
y <- fm_u$y_next

train <- fm_u$date < as.Date("1979-12-01")
val <- fm_u$date >= as.Date("1979-12-01") & fm_u$date < as.Date("1989-12-01")

X_train <- X[train, ]
y_train <- y[train]
X_val <- X[val, ]
y_val <- y[val]

# 2.1b
mean(y_train)
mean(y_val)

# 2.2

grid <- 10^seq(2, -3, length.out = 60)

fit_lasso <- glmnet(X_train, y_train, alpha = 1, lambda = grid)
fit_ridge <- glmnet(X_train, y_train, alpha = 0, lambda = grid)

validation <- bind_rows(
  tibble(method = "Lasso", lambda = grid, rmse = sqrt(colMeans((y_val - predict(fit_lasso, X_val))^2))),
  tibble(method = "Ridge", lambda = grid, rmse = sqrt(colMeans((y_val - predict(fit_ridge, X_val))^2))))

ggplot(validation, aes(lambda, rmse, color = method)) +
  geom_line() +
  scale_x_log10() +
  labs(title = "Validation RMSE, 1980-1989", x = "lambda (log scale)", y = "RMSE", color = NULL) +
  theme_minimal()

lam_lasso <- grid[which.min(validation$rmse[validation$method == "Lasso"])]
lam_ridge <- grid[which.min(validation$rmse[validation$method == "Ridge"])]

c(lasso = lam_lasso, ridge = lam_ridge)


# 2.3

first <- fm_u$date < as.Date("1989-12-01")
b <- coef(glmnet(X[first, ], y[first], alpha = 1, lambda = grid), s = lam_lasso)

kept <- tibble(series = rownames(b), beta = b[, 1]) |>
  filter(series != "(Intercept)", beta != 0) |>
  arrange(desc(abs(beta)))

kept
nrow(kept)
head(kept, 5)
"UNRATE" %in% kept$series


# 2.4

origins <- which(fm_u$date >= as.Date("1989-12-01"))
own <- X[, "UNRATE"]

e_ar <- e_ridge <- e_lasso <- n_kept <- numeric(length(origins))

for (j in seq_along(origins)) {
  T <- origins[j]
  tr <- 1:(T - 1)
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

length(origins)
100 * (1 - min(unrate_results$RMSE) / unrate_results$RMSE[1])
saveRDS(list(unrate_results = unrate_results, e_ar = e_ar, e_ridge = e_ridge, e_lasso = e_lasso, n_kept = n_kept, dates = fm_u$date[origins]), "results/unrate_race.rds")

# 2.4b
forecast::dm.test(e_ar, e_lasso, h = 1, power = 2)

# 2.4c
tibble(date = fm_u$date[origins], n_kept = n_kept) |>
  ggplot(aes(date, n_kept)) +
  geom_line() +
  labs(title = "Number of Predictors Selected by Lasso", x = "Date", y = "Number of Predictors") +
  theme_minimal()

range(n_kept)
mean(n_kept)


# 2.5
penalized_race <- function(target) {
  d <- fm |> mutate(y_next = lead(.data[[target]])) |> filter(!is.na(y_next))
  X <- d |> select(-date, -y_next) |> as.matrix()
  y <- d$y_next
  own <- X[, target]
  
  train <- d$date < as.Date("1979-12-01")
  val <- d$date >= as.Date("1979-12-01") & d$date < as.Date("1989-12-01")
  
  lam <- c(ridge = 0, lasso = 1) |>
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

race_unrate <- penalized_race("UNRATE")
race_houst <- penalized_race("HOUST")
race_unrate
race_houst

penalized_results <- bind_rows(race_unrate, race_houst)
penalized_results

saveRDS(penalized_results, "results/penalized_results.rds")


# 3.1a
elec <- vic_elec |>
  index_by(Date = as_date(Time)) |>
  summarise(Peak = max(Demand) / 1e3, Temp = max(Temperature), Holiday = any(Holiday)) |>
  mutate(Day = wday(Date, label = TRUE), Lag1 = lag(Peak, 1), Lag7 = lag(Peak, 7), TempLag1 = lag(Temp, 1)) |>
  filter(!is.na(Lag7)) |>
  as_tibble()

head(elec)
dim(elec)

# 3.1b

ggplot(elec, aes(x = Temp, y = Peak)) +
  geom_point(alpha = 0.5) +
  labs(title = "Peak Electricity Demand vs. Temperature", x = "Maximum Temperature (°C)", y = "Peak Electricity Demand (GW)") +
  theme_minimal()

# 3.2

features <- c("Day", "Holiday", "Temp", "Lag1", "Lag7")

fit_xgb <- function(d, depth, eta, rounds) {
  xgboost(x = d[features], y = d$Peak, nrounds = rounds, max_depth = depth, learning_rate = eta, nthreads = 1, seed = 422)
}

tr <- filter(elec, year(Date) == 2012)
va <- filter(elec, year(Date) == 2013)

xgb_grid <- expand_grid(depth = c(2, 4, 6), eta = c(0.05, 0.3), rounds = c(100, 500))
xgb_grid$val_rmse <- NA

for (i in 1:nrow(xgb_grid)) {
  m <- fit_xgb(tr, xgb_grid$depth[i], xgb_grid$eta[i], xgb_grid$rounds[i])
  xgb_grid$val_rmse[i] <- sqrt(mean((va$Peak - predict(m, va[features]))^2))
}

xgb_grid <- arrange(xgb_grid, val_rmse)
xgb_grid
best <- xgb_grid[1, ]
nrow(xgb_grid)
best
saveRDS(xgb_grid, "results/xgb_grid.rds")

# 3.3a
test_dates <- elec$Date[year(elec$Date) == 2014]
refit_dates <- test_dates[seq(1, length(test_dates), by = 28)]

elec_fc <- NULL

for (k in seq_along(refit_dates)) {
  start <- refit_dates[k]
  end <- if (k < length(refit_dates)) refit_dates[k + 1] - 1 else max(elec$Date)
  train <- filter(elec, Date < start)
  test <- filter(elec, Date >= start, Date <= end)
  
  m_lin <- lm(Peak ~ Day + Holiday + Temp + Lag1 + Lag7, data = train)
  m_quad <- lm(Peak ~ Day + Holiday + Temp + I(Temp^2) + Lag1 + Lag7, data = train)
  m_rf <- ranger(Peak ~ Day + Holiday + Temp + Lag1 + Lag7, data = train, seed = 422)
  m_xgb <- fit_xgb(train, best$depth, best$eta, best$rounds)
  
  elec_fc <- bind_rows(elec_fc, tibble(
    Date = test$Date, Actual = test$Peak,
    srw = test$Lag7,
    linear = predict(m_lin, test),
    quadratic = predict(m_quad, test),
    forest = predict(m_rf, test)$predictions,
    boosting = predict(m_xgb, test[features])))
}

elec_accuracy <- function(fc) {
  fc |>
    pivot_longer(-c(Date, Actual), names_to = "Model", values_to = "Forecast") |>
    group_by(Model) |>
    summarise(RMSE = sqrt(mean((Actual - Forecast)^2)), MAE = mean(abs(Actual - Forecast))) |>
    arrange(RMSE)
}

elec_accuracy(elec_fc)
saveRDS(elec_fc, "results/elec_fc.rds")

# 3.3b
max(elec$Peak[year(elec$Date) <= 2013])

elec_fc |>
  filter(Actual > max(elec$Peak[year(elec$Date) <= 2013]))

# 3.4
features2 <- c(features, "TempLag1")

elec_fc2 <- NULL

for (k in seq_along(refit_dates)) {
  start <- refit_dates[k]
  end <- if (k < length(refit_dates)) refit_dates[k + 1] - 1 else max(elec$Date)
  train <- filter(elec, Date < start)
  test <- filter(elec, Date >= start, Date <= end)
  
  m_quad2 <- lm(Peak ~ Day + Holiday + Temp + I(Temp^2) + TempLag1 + I(TempLag1^2) + Lag1 + Lag7, data = train)
  m_xgb2 <- xgboost(x = train[features2], y = train$Peak, nrounds = best$rounds, max_depth = best$depth, learning_rate = best$eta, nthreads = 1, seed = 422)
  
  elec_fc2 <- bind_rows(elec_fc2, tibble(
    Date = test$Date, Actual = test$Peak,
    quadratic_templag = predict(m_quad2, test),
    boosting_templag = predict(m_xgb2, test[features2])))
}

elec_accuracy(elec_fc2)
bind_rows(elec_accuracy(elec_fc), elec_accuracy(elec_fc2)) |> arrange(RMSE)
100 * (1 - elec_accuracy(elec_fc2)$RMSE[elec_accuracy(elec_fc2)$Model == "quadratic_templag"] / elec_accuracy(elec_fc)$RMSE[elec_accuracy(elec_fc)$Model == "quadratic"])
100 * (1 - elec_accuracy(elec_fc2)$RMSE[elec_accuracy(elec_fc2)$Model == "boosting_templag"] / elec_accuracy(elec_fc)$RMSE[elec_accuracy(elec_fc)$Model == "boosting"])
saveRDS(elec_fc2, "results/elec_fc2.rds")

# 4.1
ids <- c("USREC", "GS10", "TB3MS", "UNRATE")

rec_raw <- map(ids, \(id) fredr(series_id = id) |> select(date, value) |> rename(!!id := value)) |>
  reduce(inner_join, by = "date")
write_csv(rec_raw, "data/recession_data.csv")
rec_raw <- read_csv("data/recession_data.csv", show_col_types = FALSE)


# 4.2
rec_race <- function(h) {
  d <- rec_raw |>
    mutate(term = GS10 - TB3MS, dunemp = UNRATE - lag(UNRATE, 3), rec_h = lead(USREC, h)) |>
    filter(date >= as.Date("1954-01-01"), date <= as.Date("2024-12-01") - months(h))
  
  first <- which(d$date == as.Date("1979-12-01"))
  out <- NULL
  
  for (o in first:nrow(d)) {
    train <- d[1:(o - h), ]
    
    m_term <- glm(rec_h ~ term, family = binomial, data = train)
    m_unemp <- glm(rec_h ~ dunemp, family = binomial, data = train)
    m_both <- glm(rec_h ~ term + dunemp, family = binomial, data = train)
    m_rf <- ranger(factor(rec_h) ~ term + dunemp, data = train, probability = TRUE, num.trees = 500)
    
    out <- bind_rows(out, tibble(
      origin = d$date[o],
      target = d$date[o] + months(h),
      y = d$rec_h[o],
      bench = mean(train$rec_h),
      logit_term = predict(m_term, d[o, ], type = "response"),
      logit_unemp = predict(m_unemp, d[o, ], type = "response"),
      logit_both = predict(m_both, d[o, ], type = "response"),
      forest = predict(m_rf, d[o, ])$predictions[, "1"]))
  }
  
  out
}

set.seed(422)
rec_fc_3 <- rec_race(3)
set.seed(422)
rec_fc_12 <- rec_race(12)

saveRDS(rec_fc_3, "results/rec_fc_3.rds")
saveRDS(rec_fc_12, "results/rec_fc_12.rds")

# 4.3
score <- function(fc) {
  fc |>
    pivot_longer(bench:forest, names_to = "Model", values_to = "p") |>
    group_by(Model) |>
    summarise(Brier = mean((y - p)^2), AUC = as.numeric(auc(y, p, quiet = TRUE)))
}

score(rec_fc_3)
score(rec_fc_12)

# 4.3b
rec_raw |>
  filter(date >= as.Date("1954-01-01"), date <= as.Date("2024-12-01")) |>
  summarise(recessions = sum(USREC == 1 & lag(USREC, default = 0) == 0))
mean(rec_fc_3$y)
mean(rec_fc_12$y)


# 4.4a
rec_fc_3 |>
  ggplot(aes(target)) +
  geom_area(aes(y = y), fill = "grey85") +
  geom_line(aes(y = logit_unemp), color = "orange") +
  labs(title = "Probability of Recession in Three Months, Logit with Unemployment Change", x = "Month being forecast", y = "Probability") +
  theme_minimal()

# 4.4b 
roc_3 <- roc(rec_fc_3$y, rec_fc_3$logit_unemp, quiet = TRUE)
plot(roc_3, legacy.axes = TRUE)

rec_fc_3 |>
  mutate(bin = cut(logit_unemp, c(0, 0.1, 0.2, 0.4, 1))) |>
  group_by(bin) |>
  summarise(months = n(), avg_forecast = mean(logit_unemp), share_recession = mean(y))

# 4.4c
rec_fc_3 |>
  summarise(TPR = mean(logit_unemp[y == 1] > 0.25), FPR = mean(logit_unemp[y == 0] > 0.25))
