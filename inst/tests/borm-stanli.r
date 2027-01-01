## Checks borm(backend='stanli') against backend='rstan' (and 'cmdstan' when
## cmdstanr and CmdStan are available).  Self-contained.  Requires the stanli
## package (https://seantalts.r-universe.dev, then stanli::stanli_install()).
##
## Claude Opus 5.5 High 2026-12-12          entire file

require(rmsb)
if (!requireNamespace("stanli", quietly = TRUE)) stop("stanli is not installed")
havecmd <- requireNamespace("cmdstanr", quietly = TRUE) &&
  !inherits(try(cmdstanr::cmdstan_version(), silent = TRUE), "try-error")
chk <- function(ok, what) {
  cat(sprintf("%-68s %s\n", what, if (isTRUE(ok)) "OK" else "FAILED"))
  if (!isTRUE(ok)) nfail <<- nfail + 1
}
nfail <- 0

set.seed(3)
n <- 300
x1 <- rnorm(n); x2 <- sample(0:1, n, TRUE)
y  <- round(10 + 3 * x1 + 2 * x2 + 3 * rnorm(n))
a  <- y; b <- y
b[1:30]  <- Inf             # right censored
a[31:50] <- -Inf            # left censored
b[51:70] <- y[51:70] + 3    # interval censored
d <- data.frame(a, b, x1, x2, y)
dd <- datadist(d); options(datadist = "dd")

## ----------------------------------------------------------------------
## 1. Censored Y with a Y-dependent effect, method='both': modes agree
##    with rstan's, posterior means within Monte Carlo error, same loo
## ----------------------------------------------------------------------
cat("\n=== 1. stanli vs rstan", if (havecmd) "and cmdstan", ": censored, yde ===\n")
fit <- function(backend)
  borm(Ocens(a, b) ~ x1 + x2, yde = ~ x2, ytrans = function(y) y, data = d,
       backend = backend, inito = 0, sampling.args = list(seed = 11), aprior='dirichlet')
fs <- fit("stanli")
fr <- fit("rstan")
print(fs)
chk(fs$backend == "stanli" && inherits(fs$rstan, "stanli_fit"), "fit records backend and keeps the stanli fit")
# Claude Opus 5.5 High 2026-12-17          7 lines
# stanli (>= 0.36.0) computes its own modes (optimize_model, jacobian = FALSE);
# the likelihood is flat enough that two optimizers' default tolerances give
# coefficients differing by about 1e-3 at the same deviance
cat("max |mode difference|, stanli vs rstan:", signif(max(abs(fs$param["mode", ] - fr$param["mode", ])), 3), "\n")
chk(max(abs(fs$param["mode", ] - fr$param["mode", ])) < 5e-3,
    "posterior modes agree with rstan (< 5e-3)")
# Claude Sonnet 5 2026-12-26
# stanli::as_draws_array no longer exists as of stanli >= 0.44.1; use the
# posterior:: generic, which dispatches to it via S3 (see borm.r).
v <- posterior::variables(posterior::as_draws_array(fs$rstan))
chk(all(sub("\\[.*", "", v) %in% c("alpha", "beta", "tau", "log_lik", "lp__")),
    "stanli keeps only the parameters borm uses (pars=)")
z <- function(f1, f2) {
  m1 <- colMeans(f1$draws); m2 <- colMeans(f2$draws)
  s  <- apply(rbind(f1$draws, f2$draws), 2, sd)
  max(abs(m1 - m2) / s)
}
cat("max |posterior mean difference| / posterior SD, stanli vs rstan:", round(z(fs, fr), 3), "\n")
chk(z(fs, fr) < 0.15, "posterior means agree with rstan (< 0.15 posterior SD)")
cat("elpd_loo stanli", fs$loo$estimates["elpd_loo", 1], " rstan", fr$loo$estimates["elpd_loo", 1], "\n")
chk(abs(fs$loo$estimates["elpd_loo", 1] - fr$loo$estimates["elpd_loo", 1]) < 1,
    "elpd_loo agrees with rstan within 1")
if (havecmd) {
  fc <- fit("cmdstan")
  cat("max |posterior mean difference| / posterior SD, stanli vs cmdstan:", round(z(fs, fc), 3), "\n")
  chk(z(fs, fc) < 0.15, "posterior means agree with cmdstan (< 0.15 posterior SD)")
  chk(abs(fs$loo$estimates["elpd_loo", 1] - fc$loo$estimates["elpd_loo", 1]) < 1,
      "elpd_loo agrees with cmdstan within 1")
}
chk(is.null(stanDx(fs)), "stanDx() prints stanli diagnostics")
ds <- fs$diagnostics$diagnostic_summary
chk(length(ds$ebfmi) == 4 && all(ds$ebfmi > 0.3) && length(ds$num_divergent) == 4,
    "per-chain E-BFMI and divergence counts stored")

## ----------------------------------------------------------------------
## 2. Seeds and argument translation
## ----------------------------------------------------------------------
cat("\n=== 2. seeds, sampling.args, inits ===\n")
f0 <- function(...) borm(y ~ x1 + x2, data = d, backend = "stanli", method = "sampling",
                         iter = 400, loo = FALSE, ...)
set.seed(1); g1 <- f0()
set.seed(1); g2 <- f0()
set.seed(2); g3 <- f0()
chk(identical(g1$draws, g2$draws), "set.seed() makes stanli fits reproducible")
chk(!identical(g1$draws, g3$draws), "no fixed default seed: different set.seed gives different draws")
g <- f0(sampling.args = list(seed = 5, control = list(adapt_delta = 0.95, max_treedepth = 12)))
chk(g$rstan$delta == 0.95 && g$rstan$max_depth == 12, "rstan-style control=list(adapt_delta, max_treedepth) translated")
g <- f0(sampling.args = list(seed = 5, adapt_delta = 0.9))
chk(g$rstan$delta == 0.9, "cmdstanr-style adapt_delta translated")
chk(!inherits(try(f0(inits = 0), silent = TRUE), "try-error"), "inits = 0")
chk(!inherits(try(f0(inits = "0"), silent = TRUE), "try-error"), "inits = '0'")
k <- length(unique(d$y))
il <- list(beta = c(0, 0), pi = rep(1 / k, k))
chk(!inherits(try(f0(inits = il), silent = TRUE), "try-error"), "inits = one named list (partial), reused for all chains")
chk(!inherits(try(f0(inits = rep(list(il), 4)), silent = TRUE), "try-error"), "inits = list of per-chain lists")
chk(!inherits(try(f0(inits = function(chain_id) il), silent = TRUE), "try-error"), "inits = function(chain_id)")
chk(inherits(try(f0(inits = rep(list(il), 3)), silent = TRUE), "try-error"), "wrong number of per-chain inits is an error")

## ----------------------------------------------------------------------
## 3. method='optimizing', file= caching, ppairs, stanDxplot, cluster
## ----------------------------------------------------------------------
cat("\n=== 3. optimizing, file caching, ppairs, stanDxplot, cluster ===\n")
os <- borm(y ~ x1 + x2, data = d, backend = "stanli", method = "optimizing", inito = 0)
or <- borm(y ~ x1 + x2, data = d, backend = "rstan",  method = "optimizing", inito = 0)
# Claude Opus 5.5 High 2026-12-17          6 lines
chk(abs(os$deviance - or$deviance) < 1e-6 * or$deviance,
    "method='optimizing': same deviance as rstan (relative 1e-6)")
chk(max(abs(os$coefficients - or$coefficients)) < 1e-2,
    "method='optimizing': coefficients agree with rstan (< 1e-2)")
om <- orm(y ~ x1 + x2, data = d)
chk(max(abs(os$coefficients[c("x1", "x2")] - coef(om)[c("x1", "x2")])) < 1e-3,
    "method='optimizing': slopes agree with rms::orm (< 1e-3)")
tf <- tempfile(fileext = ".rds")
h1 <- borm(y ~ x1 + x2, data = d, backend = "rstan", iter = 400, loo = FALSE,
           method = "sampling", file = tf, sampling.args = list(seed = 1))
h2 <- borm(y ~ x1 + x2, data = d, backend = "stanli", iter = 400, loo = FALSE,
           method = "sampling", file = tf, sampling.args = list(seed = 1))
h3 <- borm(y ~ x1 + x2, data = d, backend = "stanli", iter = 400, loo = FALSE,
           method = "sampling", file = tf, sampling.args = list(seed = 1))
chk(h2$backend == "stanli" && is.null(h3$rstan) && identical(h2$draws, h3$draws),
    "file= cache: stanli does not reuse another backend's fit, reuses its own")
pf <- tempfile(fileext = ".png")
h <- borm(y ~ x1 + x2, data = d, backend = "stanli", iter = 400, loo = FALSE,
          method = "sampling", ppairs = pf)
chk(file.exists(pf) && file.size(pf) > 0, "ppairs png written")
chk(inherits(stanDxplot(h, rstan = TRUE), "ggplot"), "stanDxplot(rstan=TRUE) via stanli::as_stanfit")
id <- sample(1:20, n, TRUE)
d$id <- id
set.seed(4)
cs <- borm(y ~ x1 + x2 + cluster(id), family = "probit", data = d, backend = "stanli", loo = FALSE)
cr <- borm(y ~ x1 + x2 + cluster(id), family = "probit", data = d, backend = "rstan",  loo = FALSE,
           sampling.args = list(seed = 4))
cat("probit + cluster: posterior mean sigmag stanli", round(mean(cs$omega), 3),
    " rstan", round(mean(cr$omega), 3), "; max |mean diff|/SD", round(z(cs, cr), 3), "\n")
chk(z(cs, cr) < 0.15 && abs(mean(cs$omega) - mean(cr$omega)) < 0.15 * sd(c(cs$omega, cr$omega)),
    "probit + cluster agrees with rstan")

cat("\n", if (nfail) paste(nfail, "check(s) FAILED") else "All checks passed", "\n")
