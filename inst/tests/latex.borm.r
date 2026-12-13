# latex() for borm fits: point estimates from the posterior draws,
# typeset by rms::latex.orm
require(rmsb)
cstanSet()
options(prType='plain')
set.seed(1)
n  <- 200
x  <- runif(n); x2 <- factor(sample(c('a', 'b'), n, TRUE))
y  <- cutGn(round(runif(n) + .3 * x, 3), m=12)
d  <- data.frame(x, x2, y)

# No yde
f <- borm(y ~ rcs(x, 3) + x2, data=d, iter=400, chains=1, refresh=-1)
w <- capture.output(latex(f, file=''))
w
stopifnot(any(grepl(format(coef(f)['x'], digits=7), w, fixed=TRUE)))

# yde with a spline ytrans; posterior mean, median and mode
g <- function(y, k=c(.4, .7, 1)) rcspline.eval(y, k, inclx=TRUE)
f <- borm(y ~ rcs(x, 3) + x2, ~ x + x2, g, data=d, iter=400, chains=1, refresh=-1)
for(s in c('mean', 'median', 'mode')) {
  w <- capture.output(latex(f, file='', intercepts=FALSE, posterior.summary=s))
  co <- coef(f, stat=s)
  stopifnot(any(grepl('Z\\hat{{\\tau}}g(y)= &', w, fixed=TRUE)),
            any(grepl(format(co['x * g1'], digits=7), w, fixed=TRUE)),
            any(grepl("y'= & ", w, fixed=TRUE)))
}
w

# ytrans='all'
y3 <- sample(0 : 4, n, TRUE)
f <- borm(y3 ~ x, ~ x, ytrans='all', data=data.frame(x, y3),
          iter=400, chains=1, refresh=-1)
w <- capture.output(latex(f, file=''))
w
stopifnot(any(grepl('g_{v}(y)= & 1~\\mathrm{if}~y = v', w, fixed=TRUE)))

# Random intercepts
id <- sample(1 : 20, n, TRUE)
f <- borm(y ~ x + cluster(id), data=data.frame(d, id), iter=400, chains=1, refresh=-1)
w <- capture.output(latex(f, file=''))
w
stopifnot(any(grepl(format(mean(f$omega[, "sigmag"]), digits=7), w, fixed=TRUE)),
          any(grepl('u_{j}', w, fixed=TRUE)))
