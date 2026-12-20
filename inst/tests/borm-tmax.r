## Restricted means (tmax) for borm (with and without yde) and blrm
require(rmsb)
cstanSet(cmdstan)
set.seed(3); n <- 200
x   <- rnorm(n); trt <- factor(sample(c('a','b'), n, TRUE))
y   <- as.numeric(cutGn(round(exp(rnorm(n, 2 + x + .5 * (trt == 'b'))), 2), m=15))
d   <- data.frame(x, trt, y); dd <- datadist(d); options(datadist='dd')
nd  <- data.frame(x=c(-1, 0, 1), trt=c('a', 'b', 'b'))
tmax <- 12
err <- function(expr) tryCatch({expr; ''}, error=function(e) conditionMessage(e))

# The restricted mean is linear in P(Y=y), so its posterior mean is
# sum over y of min(y, tmax) * posterior mean of P(Y=y)
chk <- function(f, yde) {
  yl <- as.numeric(if(length(f$ylevels)) f$ylevels else f$yunique)
  r  <- predict(f, nd, type='mean', tmax=tmax, cint=.95)
  Pe <- if(yde) as.matrix(predict(f, nd, type='fitted.ind', posterior.summary='mean'))
        else apply(predict(f, nd, type='fitted.ind', posterior.summary='all'), c(2, 3), mean)
  if(ncol(Pe) != length(yl)) Pe <- t(Pe)
  stopifnot(isTRUE(all.equal(unname(r$mean), unname(drop(Pe %*% pmin(yl, tmax))), tolerance=1e-6)),
            all(r$lower < r$mean & r$mean < r$upper),
            all(r$mean < predict(f, nd, type='mean', cint=0)),
            isTRUE(all.equal(predict(f, nd, type='mean', tmax=max(yl), cint=0),
                             predict(f, nd, type='mean', cint=0))),
            grepl('maximum observed Y', err(predict(f, nd, type='mean', tmax=1e4))),
            grepl('only to type="mean"', err(predict(f, nd, type='lp', tmax=5))))
  p  <- Predict(f, trt, fun='mean', tmax=tmax)
  pm <- predict(f, data.frame(x=median(d$x), trt=c('a', 'b')), type='mean', tmax=tmax, cint=.95)
  stopifnot(isTRUE(all.equal(c(p$yhat, p$lower, p$upper),
                             unname(c(pm$mean, pm$lower, pm$upper)), tolerance=1e-6)))
  if(yde) stopifnot(isTRUE(all.equal(unname(Mean(f)(newdata=nd, tmax=tmax)), unname(r$mean))))
  else {
    lp <- predict(f, nd, type='lp', posterior.summary='mean', cint=0)
    stopifnot(all(Mean(f, tmax=tmax)(lp) < Mean(f)(lp)))
  }
  p
}

f <- borm(y ~ x + trt, data=d, iter=1000, chains=2, refresh=0)
chk(f, FALSE)
f <- borm(y ~ x + trt, yde=~ trt, ytrans=I, data=d, iter=1000, chains=2, refresh=0)
chk(f, TRUE)
f <- blrm(y ~ x + trt, data=d, iter=1000, chains=2, refresh=0)
chk(f, FALSE)

# Right-censored Y with yde: restricted mean survival time
set.seed(4); cens <- runif(n, 2, 40)
Y <- Ocens(pmin(y, cens), ifelse(y <= cens, pmin(y, cens), Inf))
f <- borm(Y ~ x + trt, yde=~ trt, ytrans=I, data=d, iter=1000, chains=2, refresh=0)
Predict(f, trt, fun='mean', tmax=tmax)

# contrast(fun='mean', tmax=): posterior draws of restricted means
a  <- list(trt='b', x=c(-1, 1)); b <- list(trt='a', x=c(-1, 1))
k  <- contrast(f, a, b, fun='mean', tmax=tmax)
pa <- predict(f, data.frame(trt='b', x=c(-1, 1)), type='mean', tmax=tmax, posterior.summary='all')
stopifnot(isTRUE(all.equal(unname(k$esta), unname(as.matrix(pa)))))
k
