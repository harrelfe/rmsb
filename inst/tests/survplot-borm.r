## survplot() for borm fits, with and without Y-dependent effects.
## survplot.rms used to give "need at least two non-NA values to
## interpolate" (zero-width time axis); borm fits are now plotted by
## rms's survplot.orm, which uses survest.borm.
require(rmsb)
set.seed(3); n <- 200
x   <- rnorm(n); trt <- factor(sample(c('a','b'), n, TRUE))
y   <- round(exp(rnorm(n, 2 + x + .5 * (trt == 'b'))), 1)
d   <- data.frame(x, trt, y)
dd  <- datadist(d); options(datadist='dd')
f   <- borm(y ~ x + trt, data=d, iter=400, chains=1, refresh=0)
print(survplot(f, trt))
print(survplot(f, trt, conf.int=TRUE))
print(survplot(f))
w <- survplot(f, trt, onlydata=TRUE)
stopifnot(diff(range(w$time)) > 0, 'surv' %in% names(w))
# Y binned so that P(Y >= y | X, Z) stays decreasing with ytrans=I
d$yb <- as.numeric(cutGn(d$y, m=20))
fy  <- borm(yb ~ x + trt, ~ trt, I, data=d, iter=400, chains=1, refresh=0)
print(survplot(fy, trt, conf.int=TRUE))

## what='cdf': 1 - survival, with limits 1 - upper and 1 - lower
flipped <- function(ds, dc)
  isTRUE(all.equal(c(dc$surv, dc$lower, dc$upper), c(1 - ds$surv, 1 - ds$upper, 1 - ds$lower)))
stopifnot(flipped(survplot(f, trt, conf.int=.95, onlydata=TRUE),
                  survplot(f, trt, conf.int=.95, onlydata=TRUE, what='cdf')))
survplot(f, trt, what='cdf', conf.int=.95)
stopifnot(flipped(survplot(fy, trt, conf.int=.95, onlydata=TRUE),
                  survplot(fy, trt, conf.int=.95, onlydata=TRUE, what='cdf')))
print(survplot(fy, trt, what='cdf', conf.int=.95))
