## Tests borm()'s scale-free tausd prior on tau (yde coefficients):
## the default, the Stan data it passes, and the invariance of the
## prior to the units of the yde predictor and of ytrans.  The prior
## changes only the prior: the saved tau stays on the user's own units.
##
## Claude Sonnet 5.5 High 2027-01-01          entire file

require(rmsb)
if (exists("cmdstan")) cstanSet(cmdstan)

## ----------------------------------------------------------------------
## 1. default is tausd=1; Inf means no prior on tau; finite tausd puts the
## prior on a whitened basis (taumat); for one balanced binary Z and one
## ytrans column taumat is 2/sqrt(n), i.e. the prior is the old one.
## ----------------------------------------------------------------------
cat("\n=== 1. default tausd, tauprior flag, taumat for the simplest case ===\n")
stopifnot(identical(formals(borm)$tausd, 1))
set.seed(21)
n <- 200
x <- rep(0:1, length.out = n)
y <- sample(1:6, n, TRUE) + x
d <- data.frame(y, x)
g1 <- function(y) 1 * (y == 2)
sd0 <- borm(y ~ x, yde = ~x, ytrans = g1, data = d, standata = TRUE)
sdI <- borm(y ~ x, yde = ~x, ytrans = g1, data = d, tausd = Inf, standata = TRUE)
cat("default: tauprior =", sd0$tauprior, " tausd =", sd0$tausd, " taumat =", sd0$taumat, "\n")
cat("Inf    : tauprior =", sdI$tauprior, "\n")
stopifnot(sd0$tauprior == 1L, sd0$tausd == 1, sdI$tauprior == 0L)
stopifnot(abs(drop(sd0$taumat) - 2 / sqrt(n)) < 1e-10)
cat("OK\n")

## ----------------------------------------------------------------------
## 2. invariance: with a tight prior the posterior of the tau that is
## implied on the user's own units must scale with the units of ytrans
## and of the yde predictor; the old prior was not invariant to the
## latter.  Compared with ordinary MCMC noise tolerances.
## ----------------------------------------------------------------------
cat("\n=== 2. invariance of the posterior under unit changes (tight prior) ===\n")
set.seed(22)
n <- 400
x <- rnorm(n)
y <- round(3 + 0.6 * x + rnorm(n, 0, 1.5))
y <- pmax(1, pmin(7, y))
d <- data.frame(y, x); d$x10 <- 10 * x
fit <- function(form, gfun, dat) {
  f <- borm(form, yde = as.formula(paste("~", all.vars(form)[2])), ytrans = gfun, data = dat,
            tausd = 0.05, iter = 2000, warmup = 1000, chains = 2, refresh = 0,
            sampling.args = list(seed = 3))
  dr <- f$draws
  dr[, grep(" \\* g[0-9]*$", colnames(dr))]
}
t0 <- fit(y ~ x, function(y) y, d)
tg <- fit(y ~ x, function(y) 10 * y, d)      # ytrans in units 10x larger
tx <- fit(y ~ x10, function(y) y, d)         # predictor in units 10x larger
cat("posterior sd of tau:  base", sd(t0), " ytrans x10 (x10 back)", 10 * sd(tg),
    " x x10 (x10 back)", 10 * sd(tx), "\n")
cat("posterior mean of tau: base", mean(t0), " ytrans x10 (x10 back)", 10 * mean(tg),
    " x x10 (x10 back)", 10 * mean(tx), "\n")
stopifnot(abs(10 * sd(tg) / sd(t0) - 1) < 0.15, abs(10 * sd(tx) / sd(t0) - 1) < 0.15)
stopifnot(abs(10 * mean(tg) - mean(t0)) < 0.5 * sd(t0), abs(10 * mean(tx) - mean(t0)) < 0.5 * sd(t0))
cat("OK\n")
