# Claude Opus 5.5 High 2026-12-12          51 lines
# borm() with yde: ytrans stored through Hmisc::compactFunction();
# summary()/Predict() with ycut agree with contrast(); fits made by older
# rmsb (ytrans stored as text) still work; the file= cache is keyed by
# backend.
require(rmsb)
options(mc.cores=4, rmsbmsg=FALSE)
chk <- function(ok, what) cat(if(isTRUE(ok)) 'OK  ' else 'FAIL', what, '\n')

set.seed(3); n <- 300
x1 <- rnorm(n); x2 <- factor(sample(c('a', 'b'), n, TRUE)); x3 <- rnorm(n)
y  <- round(10 + 3 * x1 + 2 * (x2 == 'b') + x3 + 3 * rnorm(n))
d  <- data.frame(y, x1, x2, x3); dd <- datadist(d); options(datadist='dd')
nd <- data.frame(x1=0, x2='b', x3=0)
yt <- function(y, bar) y - bar
formals(yt)$bar <- mean(y)

tf <- tempfile(fileext='.rds')
f  <- borm(y ~ x1 + x2 + x3, yde = ~ x2, ytrans=yt, data=d, backend='rstan',
           sampling.args=list(seed=1), file=tf)

chk(is.function(f$ytrans) && identical(environment(f$ytrans), globalenv()),
    'ytrans stored as a function with environment globalenv()')
chk(is.function(readRDS(tf)$ytrans), 'file= copy stores ytrans as a function')
m <- 5
chk(inherits(try(borm(y ~ x1 + x2, yde = ~ x2, ytrans=function(y) y - m, data=d),
                 silent=TRUE), 'try-error'),
    'non-self-contained ytrans is an error')

k <- contrast(f, list(x2='b'), list(x2='a'), ycut=10)$Contrast
s <- summary(f, x2='a', ycut=10)
p <- Predict(f, x2, ycut=10, conf.int=FALSE)
chk(abs(s[grepl('^x2', rownames(s)), 'Effect'][1] - k) < 1e-10, 'summary(ycut=) matches contrast')
chk(abs(diff(p$yhat) - k) < 1e-10,                              'Predict(ycut=) matches contrast')
chk(! inherits(try(summary(f), silent=TRUE), 'try-error'),        'summary() without ycut runs')

# Fit object as stored by rmsb <= 2.0-0: ytrans as deparsed text
old <- f; old$ytrans <- deparse(f$ytrans)
s0 <- Survival(f)(times=10, newdata=nd)
chk(max(abs(Survival(old)(times=10, newdata=nd) - s0)) < 1e-12, 'old text-form ytrans: Survival')
chk(max(abs(Predict(old, x1, ycut=10)$yhat - Predict(f, x1, ycut=10)$yhat)) < 1e-12,
    'old text-form ytrans: Predict')

# Cache hit returns a fit whose post-fit functions work
g <- borm(y ~ x1 + x2 + x3, yde = ~ x2, ytrans=yt, data=d, backend='rstan',
          sampling.args=list(seed=1), file=tf)
chk(identical(coef(g), coef(f)),                         'file= cache hit')
chk(identical(Survival(g)(times=10, newdata=nd), s0),   'Survival on cache-hit fit')

# The cache is keyed by backend: an rstan fit is not reused for cmdstan
if(requireNamespace('cmdstanr', quietly=TRUE) &&
# Claude Sonnet 5.6 High 2026-12-28          1 line
   ! inherits(try(cmdstanr::cmdstan_path(), silent=TRUE), 'try-error')) {
  h <- borm(y ~ x1 + x2 + x3, yde = ~ x2, ytrans=yt, data=d, backend='cmdstan',
            sampling.args=list(seed=1), file=tf)
  chk(h$backend == 'cmdstan', 'file= cache not reused across backends')
}
