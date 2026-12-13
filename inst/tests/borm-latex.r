require(rmsb)
options(prType='html')
set.seed(1); x <- runif(100)
y <- round(runif(100), 3)
y <- cutGn(y, m=10)
g <- function(y) cbind(lin=y, quad=y^2)
g <- function(y) pol(y, 2)
g <- function(y) cbind('y>=.4'=y>=.4, 'y>=.6'=y>=.6)
f <- orm(y ~ rcs(x, 4), ~ pol(x, 2), g)
g <- function(y) {
  knots <- c(.3, .5, .7)
  w <- rcspline.eval(y, knots, inclx=TRUE)
  ltx <- function(coefs, knots)
    attr(rcspline.restate(knots, coefs), 'latex')
  formals(ltx)$knots <- knots
  ltx <- compactFunction(ltx)
  structure(w, latex=ltx)
}
g <- function(y)
  rcspline.eval(y, c(.3, .5, .7), inclx=TRUE)
f <- orm(y ~ rcs(x, 3), ~ rcs(x, 3), g)
loadpkg(rms); loadpkg(rmsb)
latex(f)
cstanSet()
options(rmsb.backend='stanli')
g <- borm(y ~ x, ~ x, I, refresh=-1)

  