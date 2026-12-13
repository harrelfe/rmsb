require(rmsb)
options(prType='html')
set.seed(1); x <- runif(100)
y <- round(runif(100), 3)
y <- cutGn(y, m=10)

G <-
  list(
    function(y) cbind(lin=y, quad=y^2),
    function(y) pol(y, 2),
    function(y) cbind('y>=.4'=y>=.4, 'y>=.6'=y>=.6),
    function(y)
       rcspline.eval(y, c(.3, .5, .7), inclx=TRUE)
  )
for(g in G) {
  f <- orm(y ~ rcs(x, 4), ~ pol(x, 2), g)
  latex(f)
  f <- orm(y ~ rcs(x, 3), ~ rcs(x, 3), g)
  latex(f)
}

cstanSet()
options(rmsb.backend='stanli')
g <- borm(y ~ x, ~ x, I, refresh=-1)
latex(g)

  