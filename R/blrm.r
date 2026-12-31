##' Bayesian Binary and Ordinal Logistic Regression
##'
##' Uses `rstan` with pre-compiled Stan code, or `cmdstan` to get posterior draws of parameters from a binary logistic or proportional odds semiparametric ordinal logistic model.  The Stan code internally using the qr decompositon on the design matrix so that highly collinear columns of the matrix do not hinder the posterior sampling.  The parameters are transformed back to the original scale before returning results to R.   Design matrix columns are centered before running Stan, so Stan diagnostic output will have the intercept terms shifted but the results of [blrm()] for intercepts are for the original uncentered data.  The only prior distributions for regression betas are normal with mean zero.  Priors are specified on contrasts so that they can be specified on a meaningful scale and so that more complex patterns can be imposed.  Parameters that are not involved in any contrasts in `pcontrast` or `npcontrast` have non-informative priors.  Contrasts are automatically converted to the QR space used in Stan code.
##'
##' The partial proportional odds model of Peterson and Harrell (1990) is implemented, and is invoked when the user specifies a second model formula as the `ppo` argument.  This formula has no left-hand-side variable, and has right-side variables that are a subset of those in `formula` specifying for which predictors the proportional odds assumption is relaxed.
##'
##' The Peterson and Harrell (1990) constrained partial proportional odds is also implemented, and is usually preferred to the above unconstrained PPO model as it adds a vector of coefficients instead of a matrix of coefficients.  In the constrained PPO model the user provides a function `cppo` that computes a score for all observed values of the dependent variable.  For example with a discrete ordinal outcome `cppo` may return a value of 1.0 for a specific value of Y and zero otherwise.  That will result in a departure from the proportional odds assumption for just that one level of Y.  The value returned by `cppo` at the lowest Y value is never used in any case.
##'
##' [blrm()] also handles single-level hierarchical random effects models for the case when there are repeated measurements per subject which are reflected as random intercepts, and a different experimental model that allows for AR(1) serial correlation within subject.  For both setups, a `cluster` term in the model signals the existence of subject-specific random effects.
##'
##' When using the `cmdstan` backend, `cmdstanr` will need to compile the Stan code once per computer, only recompiling the code when the Stan source code changes.  By default the compiled code is stored in directory `.rmsb` under your home directory.  Specify `options(rmsbdir=)` to specify a different location.  You should specify `rmsbdir` to be in a project-specific location if you want to archive code for old projects.
##'
##' If you want to run MCMC sampling even when no inputs or Stan code have changed, i.e., to use a different random number seed for the sampling process when you did not specify `sampling.args(seed=...)`, remove the `file` before running `blrm`.
##'
##' Set `options(rmsbmsg=FALSE)` to suppress certain information messages.
##'
##' See [here](https://hbiostat.org/R/examples/blrm/blrm.html) and [here](https://hbiostat.org/R/examples/blrm/blrmc.html) for multiple examples with results.
##' @param formula a R formula object that can use `rms` package enhancements such as the restricted interaction operator
##' @param ppo formula specifying the model predictors for which proportional odds is not assumed
##' @param cppo a function that if present causes a constrained partial PO model to be fit.  The function specifies the values in the Gamma vector in Peterson and Harrell (1990) equation (6).  Sometimes to make posterior sampling better behaved, the function should be scaled and centered.  This is done by wrapping `cppo` in a function that scales the `cppo` result before returning the vector value, when `normcppo` is `TRUE`. The default normalization is based on the mean and standard deviation of the function values over the distribution of observed Y.  For getting predicted values and estimates post-[blrm()], `cppo` must not reference any functions that are not available at such later times.
##' @param data a data frame; defaults to using objects from the calling environment
##' @param subset a logical vector or integer subscript vector specifying which subset of data whould be used
##' @param na.action default is `na.delete` to remove missings and report on them
##' @param priorsdppo vector of prior standard deviations for non-proportional odds parameters.  The last element is the only one for which the SD corresponds to the original data scale.  This only applies to the unconstrained PPO model.
##' @param iprior specifies whether to use a Dirichlet distribution for the cell probabilities, which induce a more complex prior distribution for the intercepts (`iprior=0`, the default), non-informative priors (`iprior=1`) directly on the intercept parameters,  or to directly use a t-distribution with 3 d.f. and scale parameter `ascale` (`iprior=2`).
##' @param conc the Dirichlet distribution concentration parameter for the prior distribution of cell probabilities at covariate means.  The default is the reciprocal of 0.8 + 0.35 max(k, 3) where k is the number of Y categories.  The default is chosen to make the posterior mean of the intercepts more closely match the MLE.  For optimizing, the concentration parameter is always 1.0 when `iprior=0` to obtain results very close to the MLE for providing the posterior mode.
##' @param ascale scale parameter for the t-distribution for priors for the intercepts if `iprior=2`, defaulting to 1.0
##' @param psigma defaults to 1 for a half-t distribution with 4 d.f., location parameter `rsdmean` and scale parameter `rsdsd`.  Set `psigma=2` to use the exponential distribution.
##' @param rsdmean the assumed mean of the prior distribution of the standard deviation of random effects.  When `psigma=2` this is the mean of an exponential distribution and defaults to 1.  When `psigma=1` this is the mean of the half-t distribution and defaults to zero.
##' @param rsdsd applies only to `psigma=1` and is the scale parameter for the half t distribution for the SD of random effects, defaulting to 1.
##' @param normcppo set to `TRUE` to modify the `cppo` function automatically centering and scaling the result
##' @param pcontrast a list specifying contrasts that are to be given Gaussian prior distributions.  The predictor combinations specified in `pcontrast` are run through [rms::gendata()] so that contrasts are specified in units of original variables, and unspecified variables are set to medians or modes as saved by [rms::datadist()].  Thanks to `Stan`, putting priors on combinations and transformations of model parameters has the same effect of putting different priors on the original parameters without figuring out how to do that.  The syntax used here allows specification of differences, double differences (e.g., interactions or nonlinearity), triple differences (e.g., to put contraints on nonlinear interactions), etc.  The requested predictor combinations must be named so they may be referred to inside `contrast`.  The syntax is `pcontrast=list(..., contrast=expression(...), mu=, sd=, weights=, expand=)`.  `...` denotes one or more `list()`s with predictor combinations, and each `list()` must be named, e.g., `pcontrast=list(c1=list(sex='female'), c2=list(sex='male'))` to set up for a `female - male` contrast specified as `contrast=expression(c1 - c2)`.  The `c1 - c2` subtraction will operate on the design matrices generated by the covariate settings in the `list()`s.  For `weights, expand` see [rms::Xcontrast()] and [rms::contrast.rms()].  `mu` is a vector of prior means associated with the rows of the stacked contrasts, and `sd` is a corresponding vector of Gaussian prior SDs.  When `mu` is not given it defaults to 0.0, and `sd` defaults to 100.0.  Values of `mu` and/or `sd` are repeated to the number of contrasts if they are of length 1.  Full examples are given [here](https://hbiostat.org/rmsc/genreg#bayes).
##' @param npcontrast like `pcontrast` but applies to the non-proportional odds submodel in `ppo`.  Priors for the amount of departure from proportional odds are isolated from the priors of the "main effects" in `formula`.  The mean and standard deviation for the non-PO contrasts are on the scale of Z*tau before `cppo` is applied, unless `npcontrast` includes `ycut`: a single Y value applied to every named setting, or a named vector/list giving a separate Y value per named setting (e.g. to contrast an effect at one Y value against the same effect at another), in which case each setting's Z-row is automatically weighted by `cppo(ycut)` first, and `mu`/`sd` are then on the scale of the actual (cppo-weighted) effect at that Y value rather than the raw Z*tau scale.  Without `ycut`: if `cppo` picks off a single condition, i.e., death is the highest level of Y and you want a special effect of treatment on death, then `cppo` will be something like `function(y) y == 4` and the contrast prior will be on the scale of the additional treatment effect for death.  If `cppo` is more of a continuous function you will have to take into account the values of that function when figuring the prior mean and SD.  For example, if y ranges from 10-90 and `cppo` is `sqrt(y)`, and you want to specify a prior on the log odds ratio for y=10 vs. y=90 you'll need to divide the prior standard deviation in `npcontrast` by `sqrt(90) - sqrt(10)` -- or, equivalently, just supply `ycut=c(<name for y=10 setting>=10, <name for y=90 setting>=90)` and let `npcontrast` do that scaling for you.  A named `ycut` must give a value for every named setting, otherwise an error is issued.  An unnamed `ycut` with more than one element silently uses its first element for every setting.  A setting here contributes only its non-PO part and never the main effect of the predictor, unlike [borm()]'s `npcontrast`, where a setting without `ycut` is a pure-`beta` row and a setting with `ycut` includes `beta`.  To check that a prior acts as intended, temporarily set `sd` very small and confirm that the targeted coefficient is shrunk to about zero.
##' @param backend set to `cmdstan` to use `cmdstan` through the R `cmdstanr` package instead of the default `rstan`.  You can also specify this with a global option `rmsb.backend`.  If that option is `'stanli'` (a backend only [borm()] implements), `blrm()` uses `rstan`.
##' @param iter number of posterior samples per chain for [rstan::sampling()] to run, counting warmups
##' @param warmup number of warmup iterations to discard.  Default is `iter`/2.
##' @param chains number of separate chains to run
##' @param refresh see [rstan::sampling()] and [cmdstanr::sample()].  The default is 0, indicating that no progress notes are output.  If `refresh > 0` and `progress` is not `''`, progress output will be appended to file `progress`.  The default file name is `'stan-progress.txt'`.
##' @param progress see `refresh`.  Defaults to `''` if `refresh = 0`.  Note: If running interactively but not under RStudio, `rstan` will open a browser window for monitoring progress.
##' @param x set to `FALSE` to not store the design matrix in the fit.  `x=TRUE` is needed if running `blrmStats` for example.
##' @param y set to `FALSE` to not store the response variable in the fit
##' @param loo set to `FALSE` to not run `loo` and store its result as object `loo` in the returned object.  `loo` defaults to `FALSE` if the sample size is greater than 1000, as `loo` requires the per-observation likelihood components, which creates a matrix N times the number of posterior draws.
##' @param ppairs set to a file name to run `rstan` `pairs` or, if `backend='cmdstan'` `bayesplot::mcmc_pairs` and store the resulting png plot there.  Set to `TRUE` instead to directly plot these diagnostics.  The default is not to run pair plots.
##' @param method set to `'optimizing'` to run the Stan optimizer and not do posterior sampling, `'both'` (the default) to run both the optimizer and posterior sampling, or `'sampling'` to run only the posterior sampling and not compute posterior modes. Running `optimizing` is a way to obtain maximum likelihood estimates and allows one to quickly study the effect of changing the prior distributions.  When `method='optimizing'` is used the result returned is not a standard [blrm()] object but is instead the parameter estimates, -2 log likelihood, and optionally the Hession matrix (if you specify `hessian=TRUE` in ...; not available with `cmdstan`).  When `method='both'` is used, [rstan::sampling()] and [rstan::optimizing()] are both run, and parameter estimates (posterior modes) from `optimizing` are stored in a matrix `param` in the fit object, which also contains the posterior means and medians, and other results from `optimizing` are stored in object `opt` in the [blrm()] fit object.  When random effects are present, `method` is automatically set to `'sampling'` as maximum likelihood estimates without marginalizing over the random effects do not make sense.  When you specify `method='optimizing'` specify `iprior=` to get regular MLEs in which no prior is put on the intercepts.
##' @param inito intial value for optimization.  The default is the `rstan` default `'random'`.  Frequently specifying `init=0` will benefit when the number of distinct Y categories grows or when using `ppo` hence 0 is the default for that.
##' @param inits initial value for sampling, defaults to `inito`
##' @param standata set to `TRUE` to return the Stan data list and not run the model
##' @param debug set to `TRUE` to output timing and progress information to /tmp/debug.txt
##' @param file a file name for a `saveRDS`-created file containing or to contain the saved fit object.  If `file` is specified and the file does not exist, it will be created right before the fit object is returned, less the large `rstan` object.  If the file already exists, its stored `md5` hash string `datahash` fit object component is retrieved and compared to that of the current `rstan` inputs.  If the data to be sent to `rstan`, the priors, and all sampling and optimization options and stan code are identical, the previously stored fit object is immediately returned and no new calculatons are done.  Set the global option `rmsb.force.refit` to `TRUE` (e.g. `options(rmsb.force.refit=TRUE)`) to always refit and overwrite `file`, regardless of whether its stored inputs still match -- useful for forcing a one-off rerun (e.g. after a `rmsb`/Stan code update that `datahash` would not detect) without having to delete or rename `file`.
##' @param sampling.args a list containing parameters to pass to [rstan::sampling()] or to the `rcmdstan` `sample` function, other than these arguments: `iter, warmup, chains, refresh, init` which are already arguments to `blrm`.  A good use of this is `sampling.args=list(seed=3)` to get reproducible sampling. If Stan reports many divergent transitions -- which can happen for near-separated data, e.g. two groups whose Y distributions barely overlap -- try `sampling.args=list(control=list(adapt_delta=0.995, max_treedepth=15))` (for `rstan`; `cmdstanr`'s `sample()` takes `adapt_delta`/`max_treedepth` directly rather than nested in `control`) before concluding the model itself is wrong: in one such case this cut divergent transitions by about 85% with no change to the model or data. This is not `blrm()`'s own default because it roughly doubles sampling time on an otherwise well-behaved fit for no benefit (confirmed directly: 2.4x slower, identical zero divergences, on ordinary non-separated data) -- raise it only when you actually see divergence warnings.
##' @param showopt set to `TRUE` to show Stan optimizer output
##' @param cores_loo number of cores for [loo::loo()]'s own internal Pareto-smoothing computation (passed as its `cores` argument, for both backends). Defaults to `1`, not to the number of cores `options('mc.cores')` may be set to for other purposes (e.g. parallelizing chains), because `loo()` tries to fork the R session whenever `cores > 1`, and forking is unavailable in some environments -- e.g. the Positron IDE -- causing `loo()` to fail with an uninformative "loo failed" warning until that error is actually surfaced. Increase this only when you know forking is safe in your environment.
##' @param ... passed to [rstan::optimizing()] or the `rcmdstan` optimizing function.  `sampling.args` is usually used instead.
##' @return an `rms` fit object of class `blrm`, `rmsb`, `rms` that also contains `rstan` or `cmdstanr` results under the name `rstan`.  In the `rstan` results, which are also used to produce diagnostics, the intercepts are shifted because of the centering of columns of the design matrix done by [blrm()].  With `method='optimizing'` a class-less list is return with these elements: `coefficients` (MLEs), `beta` (non-intercept parameters on the QR decomposition scale), `deviance` (-2 log likelihood), `return_code` (see [rstan::optimizing()]), and, if you specified `hessian=TRUE` to [blrm()], the Hessian matrix.  To learn about the scaling of orthogonalized QR design matrix columns, look at the `xqrsd` object in the returned object.  This is the vector of SDs for all the columns of the transformed matrix.  The returned element `sampling_time` is the elapsed time for running posterior samplers, in seconds.  This will be just a little more than the time for running one CPU core for one chain.
##' @examples
##' \dontrun{
##'   getHdata(titanic3)
##'   dd <- datadist(titanic3); options(datadist='dd')
##'   f <- blrm(survived ~ (rcs(age, 5) + sex + pclass)^2, data=titanic3)
##'   f                   # model summary using print.blrm
##'   coef(f)             # compute posterior mean parameter values
##'   coef(f, 'median')   # compute posterior median values
##'   stanDx(f)           # print basic Stan diagnostics
##'   s <- stanGet(f)     # extract rstan object from fit
##'   plot(s, pars=f$betas)       # Stan posteriors for beta parameters
##'   stanDxplot(s)       # Stan diagnostic plots by chain
##'   blrmStats(f)        # more details about predictive accuracy measures
##'   ggplot(Predict(...))   # standard rms output
##'   summary(f, ...)     # invokes summary.rms
##'   contrast(f, ...)    # contrast.rms computes HPD intervals
##'   plot(nomogram(f, ...)) # plot nomogram using posterior mean parameters
##'
##'   # Fit a random effects model to handle multiple observations per
##'   # subject ID using cmdstan
##'   # options(rmsb.backend='cmdstan')
##'   f <- blrm(outcome ~ rcs(age, 5) + sex + cluster(id), data=mydata)
##' }
##' @author Frank Harrell and Ben Goodrich
##' @seealso [print.blrm()], [blrmStats()], [stanDx()], [stanGet()], [coef.rmsb()], [vcov.rmsb()], [print.rmsb()], [coef.rmsb()]
##' @export
##' @md
blrm <- function(formula, ppo = NULL, cppo = NULL,
                 data = environment(formula), subset, na.action = na.delete,
                 priorsdppo = rep(100, pppo),
                 iprior = 0, conc = 1. / (0.8 + 0.35 * max(k, 3)),
                 ascale = 1., psigma = 1, rsdmean = if (psigma == 1) 0 else 1,
                 rsdsd = 1, normcppo = FALSE, pcontrast = NULL, npcontrast = NULL,
                 backend = c("rstan", "cmdstan"),
                 iter = 2000, warmup = iter / 2, chains = 4, refresh = 0,
                 progress = if (refresh > 0) "stan-progress.txt" else "",
                 x = TRUE, y = TRUE, loo = n <= 1000, ppairs = NULL,
                 method = c("both", "sampling", "optimizing"),
                 inito = if (length(ppo)) 0 else "random", inits = inito,
                 standata = FALSE, file = NULL, debug = FALSE,
                 sampling.args = NULL, showopt = FALSE, cores_loo = 1, ...) {
  call <- match.call()
  method <- match.arg(method)
  backend <- if (missing(backend)) {
    getOption("rmsb.backend", "rstan")
  } else {
    match.arg(backend)
  }
  # Claude Opus 5.5 High 2026-12-12          4 lines
  # options(rmsb.backend='stanli') is for borm(); blrm() has no stanli
  # backend, so fall back to the precompiled rstan models (no toolchain).
  if (backend == "stanli") {
    if (getOption("rmsbmsg", TRUE)) message("blrm() does not implement the stanli backend; using rstan")
    backend <- "rstan"
  }

  if (backend == "cmdstan") {
    rmsbdir <- getOption("rmsbdir")
    if (!length(rmsbdir)) {
      rmsbdir <- "~/.rmsb"
      if (getOption("rmsbmsg", TRUE)) {
        message("Compiled Stan code will be stored in ~/.rmsb.  Use options(rmsbdir=) to override.")
      }
    }
    dir.create(rmsbdir, showWarnings = FALSE)
  }

  ## Use modelData because model.frame did not work
  ## correctly when called the second time for ppo, and because of
  ## problems evaluating subset

  callenv <- parent.frame() # don't delay these evaluations
  subset <- if (!missing(subset)) eval(substitute(subset), data, callenv)

  data <- rms::modelData(data, formula, ppo,
    subset = subset,
    na.action = na.action, callenv = callenv
  )
  if (length(ppo)) {
    data2 <- attr(data, "data2")
    attr(data, "data2") <- NULL
  }

  prevhash <- NULL
  # Claude Sonnet 5.6 High 2026-12-31          1 line
  # rmsb.force.refit=TRUE skips the cache lookup entirely (no point in
  # reading a possibly-large prevfit object just to discard it below)
  if (length(file) && file.exists(file) && !getOption("rmsb.force.refit", FALSE)) {
    prevfit <- readRDS(file)
    if (length(prevfit$cppo)) {
      prevfit$cppo <- eval(parse(text = prevfit$cppo))
    }
    prevhash <- prevfit$datahash
  }

  if (debug) {
    debug <- function(...) {
      cat(..., format(Sys.time()), "\n", file = "/tmp/debug.txt", append = TRUE)
    }
  } else {
    debug <- function(...) {}
  }

  ## Function to drop only the ith dimension of a 3-array when subscripting
  ## that dimension to the jth element where j is a single integer
  ## result is a matrix
  ## Note: a[,,j, drop=TRUE] drops dimensions other than the 3rd
  ## when they have only one element
  dropadim <- function(a, i, j) {
    n <- dimnames(a)
    d <- dim(a)
    b <- if (i == 1) {
      a[j, , , drop = FALSE]
    } else if (i == 2) {
      a[, j, , drop = FALSE]
    } else {
      a[, , j, drop = FALSE]
    }
    d <- d[-i]
    dn <- if (length(n)) n[-i]
    matrix(as.vector(b), nrow = d[1], ncol = d[2], dimnames = dn)
  }

  nact <- NULL

  yname <- as.character(formula[2])

  en <- environment(formula)

  requireNamespace("rstan", quietly = TRUE)

  ## Design handles cluster()
  X <- rms::Design(data, formula = formula, specials = "cluster")

  cluster <- attr(X, "cluster")
  clustername <- attr(X, "clustername")

  atrx <- attributes(X)
  # Claude Sonnet 5.6 High 2026-12-27          3 lines
  # offset() is not in the Stan likelihood; stop rather than silently drop it
  if (length(atrx$offset)) stop("blrm() does not support offset() terms")
  sformula <- atrx$sformula
  nact <- atrx$na.action
  Terms <- atrx$terms
  attr(Terms, "formula") <- formula
  atr <- atrx$Design
  mmcolnames <- atr$mmcolnames

  Y <- model.extract(X, "response")
  ## model.extract (which calls model.response) not keeping class
  isOcens <- inherits(Y, "Ocens") || NCOL(Y) == 2
  # Claude Sonnet 5 2026-11-14          2 lines
  # Matches rms::orm.fit()'s own default for a non-Ocens response.
  zero3 <- c(left = 0L, right = 0L, interval = 0L)
  Ncens1 <- Ncens2 <- zero3

  if (!isOcens) {
    Y <- Ocens2ord(Ocens(Y))
    ay <- attributes(Y)
    k <- length(ay$levels)
  } else {
    Y <- Ocens2ord(Y)
    ay <- attributes(Y)
    k <- length(ay$levels)
    # Claude Sonnet 5 2026-11-14          6 lines
    # Ncens1/Ncens2 are Ocens2ord's own attributes -- original vs.
    # post-coding censoring counts, matching rms::orm.fit() exactly.
    # The two differ when right-censored points at/beyond the highest
    # uncensored value are reclassified as uncensored at a new tail
    # category; recomputing counts from is.infinite() on Ocens2ord's
    # output (the previous approach) silently matched Ncens2, not
    # Ncens1, in that case. Attributes are absent only when Ocens2ord
    # hit its no-censoring fast path, where zero3 is already correct.
    if (length(ay$Ncens1)) Ncens1 <- ay$Ncens1
    if (length(ay$Ncens2)) Ncens2 <- ay$Ncens2
  }

  X <- model.matrix(Terms, X)
  alt <- attr(mmcolnames, "alt")
  if (!all(mmcolnames %in% colnames(X)) && length(alt)) mmcolnames <- alt
  X <- X[, mmcolnames, drop = FALSE]
  colnames(X) <- atr$colnames

  Z <- zatr <- zsformula <- NULL

  if (length(ppo)) {
    ## Response variable is not present in data2
    Z <- rms::Design(data2, formula = ppo)

    zatrx <- attributes(Z)
    # Claude Sonnet 5.6 High 2026-12-27          1 line
    if (length(zatrx$offset)) stop("blrm() does not support offset() terms in ppo")
    zsformula <- zatrx$sformula
    zTerms <- zatrx$terms
    attr(zTerms, "formula") <- ppo
    zatr <- zatrx$Design
    mmcolnames <- zatr$mmcolnames

    Z <- model.matrix(zTerms, Z)
    alt <- attr(mmcolnames, "alt")
    if (!all(mmcolnames %in% colnames(Z)) && length(alt)) mmcolnames <- alt
    Z <- Z[, mmcolnames, drop = FALSE]
    colnames(Z) <- zatr$colnames
  }

  zbar <- NULL

  ## Get rid of row names and other attributes that rstan barks about
  trimit <- function(x) {
    attr(x, "scaled:center") <- NULL # added by QR process
    dimnames(x) <- NULL # list(NULL, dimnames(x)[[2]])
    x
  }

  # Claude Sonnet 5.6 High 2026-12-27          13 lines
  # Ocens2ord sets y to NA (with y2 = Inf) for observations whose censoring
  # interval includes every Y level, e.g. right-censored before the first
  # uncensored value.  They carry no information, so Stan receives only the
  # other rows (use).  All rows are kept in the fit object
  omit <- if (is.matrix(Y)) is.na(Y[, 1]) & is.infinite(Y[, 2]) else logical(NROW(Y))
  n_omitted_censored <- sum(omit)
  use <- !omit
  if (n_omitted_censored) {
    warning(n_omitted_censored, " of ", length(omit), " observations were omitted from the likelihood ",
      "because their censoring intervals include every Y level, e.g. they are right-censored ",
      "before the first uncensored value, and so carry no information")
  }

  # Claude Sonnet 5.6 High 2026-12-27          1 line
  wqrX <- selectedQr(if (n_omitted_censored) X[use, , drop = FALSE] else X, center = TRUE)
  Xs <- trimit(wqrX$X)
  xbar <- wqrX$xbar
  xqrsd <- apply(Xs, 2, sd)
  wqrX$X <- NULL

  if (length(ppo)) {
    # Claude Sonnet 5.6 High 2026-12-27          1 line
    wqrZ <- selectedQr(if (n_omitted_censored) Z[use, , drop = FALSE] else Z, center = TRUE)
    Zs <- trimit(wqrZ$X)
    zbar <- wqrZ$xbar
    wqrZ$X <- NULL
  }

  n <- nrow(X)
  p <- ncol(X)

  ylev <- ay$levels
  mediany <- ay$median
  midy <- ay$mid
  numy <- ay$freq
  names(numy) <- ylev

  # Claude Sonnet 5.6 High 2026-12-27          5 lines
  # Intercept whose Y level is nearest the median, as in rms::orm.fit().  The
  # median need not equal an observed level.  Factor Y has only midy (codes).
  kmid <- if (length(mediany)) which.min(abs(ylev - mediany)) - 1L else
    which.min(abs(seq_along(ylev) - midy)) - 1L
  kmid <- max(1, kmid)

  pppo <- if (length(ppo)) ncol(Z) else 0
  if (length(cppo) && (pppo == 0)) stop("may not specify cppo without ppo")

  nrp <- length(ylev) - 1L
  if (nrp == 1) kmid <- 1

  ass <- rms::DesignAssign(atr, nrp, Terms)
  zass <- if (pppo > 0) rms::DesignAssign(zatr, 0, zTerms) ##  0? 1?

  ## Unconstrained PPO model does not handle censoring
  if (k > 2 && length(ppo) && !length(cppo)) {
    # Claude Sonnet 5 2026-11-14          2 lines
    # as.integer() on a left-censored -Inf lower bound would silently
    # become NA; fail clearly instead of corrupting the response.
    if (sum(Ncens1) > 0) {
      stop("the unconstrained partial PO model (ppo without cppo) does not support censored Y")
    }
    Y <- as.integer(Y[, 1])
  }
  ## Go to trouble of keeping list elements in order from previous
  ## version so that existing models fitted with iprior=0 will not
  ## have to be re-run

  # Claude Sonnet 5 2026-11-14          entire block
  # Precompute the per-observation intercept subscripts (ia, ia2, sgn)
  # that drive the log-likelihood, using rms::ormIdx() -- the same
  # Fortran routine rms::orm.fit() uses -- instead of sending the raw
  # censored y to Stan. This removes all censoring-type conditionals
  # from the Stan code (see the .stan files) and uses the exact same
  # efficient mechanism orm.fit() already uses, as rmsb's future borm()
  # will too. kalpha is the number of intercepts (one less than the
  # number of outcome categories k). Y is a 2-column Ocens2ord matrix
  # (uncensored rows have equal columns) unless the unconstrained-PPO-
  # without-cppo branch above already collapsed it to a plain vector.
  kalpha <- k - 1L
  if (is.matrix(Y)) {
    # Claude Sonnet 5.6 High 2026-12-27          2 lines
    a   <- Y[use, 1]
    b   <- Y[use, 2]
    y0  <- a - 1L
    y20 <- b - 1L
    y0 [is.infinite(a)] <- -1L
    y20[is.infinite(b)] <- kalpha + 1L
  } else {
    y0 <- y20 <- Y - 1L
  }
  idx <- rms::ormIdx(y0, y20, k = kalpha)

  d <- if (iprior == 0) {
    list(
      X = Xs,
      ia = idx$ia, ia2 = idx$ia2, sgn = idx$sgn,
      N = sum(use), p = p, k = k, conc = conc
    )
  } else {
    list(
      X = Xs,
      ia = idx$ia, ia2 = idx$ia2, sgn = idx$sgn,
      N = sum(use), p = p, k = k, iprior = iprior, ascale = ascale
    )
  }

  ## Need to negate alphas from Stan if use flat or t-distribution prior
  ## for intercepts (iprior > 0)

  alphasign <- if (iprior == 0) 1. else -1.

  if (length(cppo)) {
    # Claude Sonnet 5 2026-11-16          6 lines
    # normcppo=TRUE centers and scales cppo(y) automatically; confirmed
    # directly (same mechanism and same test as yde's ytrans, which
    # reversed this) that this (a) distorts the reported beta
    # coefficient(s) for any predictor appearing in both the main
    # formula and the ppo submodel by roughly tau*mean(cppo(y)), and
    # (b) was, until the fix just below, not even correctly scaled back
    # when reporting tau. FALSE (the default) remains preferred;
    # warn rather than silently changing existing normcppo=TRUE behavior.
    if (normcppo) {
      warning(
        "normcppo=TRUE centers and scales cppo(y) automatically. ",
        "This can distort the reported beta coefficient(s) for any ",
        "predictor appearing in both the main formula and the ppo ",
        "submodel (confirmed: beta can shift by roughly ",
        "tau * mean(cppo(y))). normcppo=FALSE (the default) is ",
        "preferred; use normcppo=TRUE only if you need its sampling ",
        "behavior and accept this trade-off."
      )
      Cppo <- function(y, fun, center, scale) (fun(y) - center) / scale
      formals(Cppo)$fun <- cppo
      ## Evaluate function on original scale
      # Claude Sonnet 5.6 High 2026-12-27          1 line
      cppoy <- cppo(ylev[Y[use, 1]])
      formals(Cppo)$center <- mean(cppoy)
      formals(Cppo)$scale <- sd(cppoy)
      cppo <- Cppo
    }
    d$pposcore <- cppo(ylev) # now it's centered and scaled
    # Claude Sonnet 5 2026-11-16          3 lines
    # Stored so both back-transform sites (optimizing-mode and the
    # posterior-draws loop) can divide the reported tau back to raw
    # cppo(y) units -- see the fix at each "taus <- ... %*% Rinv" site.
    d$cppo_scale <- if (normcppo) sd(cppoy) else 1
  } else {
    d$pposcore <- numeric()
  }
  d$lpposcore <- length(d$pposcore)

  Nc <- 0
  d$psigma <- as.integer(psigma)
  if (length(cluster)) {
    d$rsdmean <- as.array(rsdmean)
    d$rsdsd <- if (psigma == 1) as.array(rsdsd) else numeric(0)
    cl <- as.integer(as.factor(cluster))
    Nc <- max(cl, na.rm = TRUE)
    d$Nc <- Nc
    # Claude Sonnet 5.6 High 2026-12-27          1 line
    d$cluster <- cl[use]
    method <- "sampling"
  } else {
    Nc <- d$Nc <- 0L
    d$rsdmean <- d$rsdsd <- numeric()
    d$cluster <- integer()
  }

  # Claude Sonnet 5.6 High 2026-12-27          1 line
  d$Z <- if (pppo) Zs else matrix(0., nrow = sum(use), ncol = 0)
  d$q <- pppo


  d$cn <- d$cn2 <- 0L
  d$cmus <- d$cmus2 <- d$csds <- d$csds2 <- array(numeric(0))
  d$C <- array(0., c(0, p))
  d$C2 <- array(0., c(0, pppo))

  # Claude Sonnet 5.6 High 2026-12-27          2 lines
  if (any(is.na(Xs)) | any(is.na(if (is.matrix(Y)) Y[use, ] else Y)))
    stop("program logic error")

  unconstrainedppo <- pppo > 0 && length(cppo) == 0
  if (unconstrainedppo) {
    priorsdppo <- rep(priorsdppo, length = pppo)
    d$sdsppo <- as.array(priorsdppo)
  }

  fitter <- if (unconstrainedppo) {
    "lrmcppo"
  } else if (iprior == 0) "lrmconppo" else "lrmconppot"
  if (unconstrainedppo) d$pposcore <- d$lpposcore <- NULL
  if (standata) {
    return(d)
  }

  switch(backend,
    rstan = {
      mod <- stanmodels[[fitter]]
      stancode <- rstan::get_stancode(mod)
    },
    cmdstan = {
      sfile <- file.path(
        system.file(package = "rmsb"), "stan",
        paste0(fitter, ".stan")
      )
      stancode <- readLines(sfile)
    }
  )

  ## See if previous fit had identical inputs and Stan code
  ## If using cmdstand, no need to even compile the code if so
  ## Object d does not yet have C in it so use the precursor of C (pcontrast, npcontrast)
  ## in hash digest
  hashobj <- list(
    d, pcontrast, npcontrast, inito, inits, iter, warmup, chains, loo, ppairs, method,
    stancode, sampling.args, ...
  )
  # Claude Sonnet 5.6 High 2026-12-27          5 lines
  # d is the data Stan receives.  The fit object also holds any omitted rows,
  # so include them too: a change in them must not return an outdated cached fit
  if (n_omitted_censored) {
    hashobj <- c(hashobj, list(omitted = list(which(omit), X[omit, ], if (length(Z)) Z[omit, ], cluster[omit])))
  }
  datahash <- digest::digest(hashobj)
  if (length(prevhash) && prevhash == datahash) {
    return(prevfit)
  }

  hashobj <- NULL

  itfailed <- function(w) is.list(w) && length(w$fail) && w$fail

  opt <- parm <- taus <- NULL

  sigmagname <- if (length(cluster)) "sigmag[1]"

  if (backend == "cmdstan") {
    if (!requireNamespace("cmdstanr", quietly = TRUE)) {
      stop("to use cmdstan backend you must install the cmdstanr package")
    }
    mod <- suppressMessages(cmdstanr::cmdstan_model(sfile, dir = rmsbdir))
  }

  fit.object <- list(
    call = call, fitter = fitter, link = "logistic",
    yname = yname, ylevels = ylev, freq = numy,
    pppo = pppo, cppo = cppo,
    Design = atr, zDesign = zatr,
    scale.pred = c("log odds", "Odds Ratio"),
    terms = Terms, assign = ass, zassign = zass,
    na.action = atrx$na.action, fail = FALSE,
    non.slopes = nrp, interceptRef = kmid,
    sformula = sformula, zsformula = zsformula,
    pcontrast = pcontrast, npcontrast = npcontrast
  )

  fo <- fit.object

  # Claude Sonnet 5 2026-11-19          1 line
  # docon() (the pcontrast/npcontrast design-matrix-and-prior builder)
  # is now a shared top-level function in stanMisc.r, used by borm()
  # too -- see its own documentation there for why (CLAUDE.md: a helper
  # needed in more than one file must not live inside a single
  # function body). ylev/pppo were previously captured from this
  # function's own local scope; now passed explicitly.

  if (length(pcontrast)) {
    w <- docon(fo, X, wqrX, pcontrast, main = TRUE, ylev = ylev, pppo = pppo,
               clas = c("blrm", "rmsb", "rms"))
    fit.object$Contrast <- w$Contrast
    # Claude Sonnet 5 2026-11-22          1 line
    # docon() returns the QR-transformed contrast under the name C,
    # not Contrastt (confirmed directly: w$Contrastt is always NULL,
    # silently -- this field has never actually held anything).
    fit.object$Contrastt <- w$C
    d$cn <- w$cn
    d$C <- w$C
    d$cmus <- w$cmus
    d$csds <- w$csds
  }

  if (length(npcontrast)) {
    fo$Design <- zatr
    fo$terms <- zTerms
    fo$assign <- zass
    fo$sformula <- zsformula
    w <- docon(fo, Z, wqrZ, npcontrast, main = FALSE, ylev = ylev, pppo = pppo,
               clas = c("blrm", "rmsb", "rms"))
    fit.object$nContrast <- w$Contrast
    fit.object$nContrastt <- w$C
    d$cn2 <- w$cn
    d$C2 <- w$C
    d$cmus2 <- w$cmus
    d$csds2 <- w$csds
  }

  if (method != "sampling") {
    # Temporarily make concentration parameter = 1.0
    d$conc <- 1.0

    if (showopt) {
      g <- switch(backend,
        rstan   = rstan::optimizing(mod, data = d, init = inito, ...),
        cmdstan = mod$optimize(data = d, init = if (!all(inito == "random")) inito, ...)
      )
    } else {
      if (backend == "rstan") {
        capture.output(g <- rstan::optimizing(mod, data = d, init = inito, ...))
      } else {
        capture.output(g <- mod$optimize(
          data = d,
          init = if (!all(inito == "random")) inito, ...
        ))
      }
    }

    d$conc <- conc # restore
    rc <- switch(backend,
      rstan = g$return_code,
      cmdstan = g$return_codes()
    )
    if (rc != 0) {
      warning(paste(
        "Optimizing did not work; return code", rc,
        "\nPosterior modes not computed"
      ))
      opt <- list(
        coefficients = NULL,
        sigmag = NA, deviance = NA,
        return_code = rc, hessian = NULL
      )
    } else {
      parm <- switch(backend,
        rstan = g$par,
        cmdstan = g$mle()
      )
      nam <- names(parm)
      al <- nam[grep("alpha\\[", nam)]
      be <- nam[grep("beta\\[", nam)]
      ta <- nam[grep("tau\\[", nam)]
      alphas <- alphasign * parm[al]
      betas <- parm[be]
      if (getOption("blrmdebugqr", FALSE)) prn(llist(betas, wqrX$Rinv), file = "/tmp/z")
      betas <- matrix(betas, nrow = 1) %*% t(wqrX$Rinv)
      names(betas) <- atr$colnames
      if (getOption("blrmdebugqr", FALSE)) prn(betas, file = "/tmp/z")
      alphas <- alphas - sum(betas * xbar)
      if (pppo) {
        if (length(cppo)) { # constrained PPO model
          taus <- matrix(parm[ta], nrow = pppo, ncol = 1)

          taus <- wqrZ$Rinv %*% taus
          alphas <- alphas - d$pposcore[-1] * sum(taus * zbar)
          # zbartau <- sum(taus * zbar)    # longhand
          # for(j in 1 : (k-1)) alphas[j] <- alphas[j] - d$pposcore[j + 1] * zbartau
          # Claude Sonnet 5 2026-11-16          2 lines
          # Scale back to raw cppo(y) units AFTER the alphaadj line
          # above, which must match pposcore's own (possibly
          # normcppo-scaled) units -- same order bormYdeBT() uses.
          taus <- taus / d$cppo_scale
          subscript <- as.integer(gsub("tau\\[(.*)\\]", "\\1", ta)) # Z column
          namtau <- paste(colnames(Z)[subscript], "x f(y)")
        } else {
          taus <- matrix(parm[ta], nrow = pppo, ncol = k - 2)
          taus <- wqrZ$Rinv %*% taus
          alphas[-1] <- alphas[-1] - matrix(zbar, ncol = pppo) %*% taus
          ro <- as.integer(gsub("tau\\[(.*),.*", "\\1", ta)) # y cutoff
          co <- as.integer(gsub("tau\\[.*,(.*)\\]", "\\1", ta)) # Z column
          namtau <- paste0(colnames(Z)[ro], ":y>=", ylev[-(1:2)][co])
        }
        names(taus) <- namtau
      }
      names(alphas) <- if (nrp == 1) "Intercept" else paste0("y>=", ylev[-1])
      opt <- list(
        coefficients = c(alphas, betas, taus),
        cppo = deparse(cppo), zbar = zbar, # prevent huge environment for cppo
        sigmag = parm[sigmagname],
        deviance = -2 * switch(backend,
          rstan = g$value,
          cmdstan = g$lp()
        ),
        return_code = g$return_code, hessian = g$hessian
      )
      # cmdstan does not yet have hessian
    }
    if (method == "optimizing") {
      return(opt)
    }
  }

  if (progress != "") sink(progress, append = TRUE)

  debug(1)
  incpars <- c("alpha", "beta", if (length(cluster)) c("gamma", "sigmag"), if (pppo) "tau", if (backend == "rstan" & loo) "log_lik")

  stime <- system.time({
    args <- switch(backend,
      # Claude Sonnet 5 2026-11-24          1 line
      # init=inits was previously omitted entirely from the rstan
      # branch's args (only the cmdstan branch set it, confirmed
      # directly by the identical gap found and fixed in borm.r), so
      # any user-supplied inits was silently ignored for
      # backend='rstan'. rstan::sampling() accepts the literal string
      # "random" (inits' own default) directly, so no conditional
      # wrapper is needed here.
      rstan = c(
        list(mod,
          pars = incpars, data = d, iter = iter,
          warmup = warmup, chains = chains,
          refresh = refresh, init = inits
        ),
        sampling.args
      ),
      cmdstan = c(
        list(
          data = d, iter_sampling = iter - warmup,
          iter_warmup = warmup, chains = chains,
          refresh = refresh,
          init = if (!all(inits == "random")) inits
        ),
        sampling.args
      )
    )
    g <- switch(backend,
      rstan   = do.call(rstan::sampling, args),
      cmdstan = do.call(mod$sample, args)
    )
  })
  sampling_time <- unname(stime["elapsed"])
  if (backend == "rstan" && (is.null(g) || g@mode == 2)) {
    stop("Stan rstan sampler failed")
  }
  debug(2)

  if (progress != "") sink()

  draws <- switch(backend,
    cmdstan = {
      draws <- g$draws()
      nam <- dimnames(draws)[[3]]
      regx <- paste(paste0("^", incpars, "\\["), collapse = "|") # make "or" regular expression
      nam <- nam[grep(regx, nam)]
      # Combine all chains
      matrix(draws[, , nam], ncol = length(nam), dimnames = list(NULL, nam))
    },
    rstan = {
      nam <- names(g)
      as.matrix(g)
    }
  )

  al <- nam[grep("alpha\\[", nam)]
  be <- nam[grep("beta\\[", nam)]
  ga <- nam[grep("gamma\\[", nam)]

  ndraws <- nrow(draws)
  alphas <- alphasign * draws[, al, drop = FALSE]
  betas <- draws[, be, drop = FALSE]
  betas <- betas %*% t(wqrX$Rinv)

  omega <- NULL # non-intercepts, non-slopes
  clparm <- character(0)
  gammas <- NULL

  if (length(cluster)) {
    omega <- cbind(sigmag = draws[, sigmagname])
    clparm <- "sigmag"
    cle <- draws[, ga, drop = FALSE]
    gammas <- apply(cle, 2, median) # posterior median per subject
  }

  debug(3)
  tau <- ta <- tauInfo <- NULL
  if (pppo) {
    ta <- nam[grep("tau\\[", nam)]
    clparm <- c(clparm, ta)
    if (length(cppo)) { # constrained partial PO model
      subscript <- as.integer(gsub("tau\\[(.*)\\]", "\\1", ta)) # Z column
      xt <- colnames(Z)[subscript]
      namtau <- paste(xt, "x f(y)")
      taus <- draws[, ta, drop = FALSE]
      taus <- taus %*% t(wqrZ$Rinv)

      tauInfo <- data.frame(name = namtau, x = xt)
      ## Make sure mtaus is not referenced later when length(cppo) > 0
    } else {
      ro <- as.integer(gsub("tau\\[(.*),.*", "\\1", ta)) # y cutoff
      co <- as.integer(gsub("tau\\[.*,(.*)\\]", "\\1", ta)) # Z column
      xt <- colnames(Z)[ro]
      yt <- ylev[-(1:2)][co]
      namtau <- paste0(xt, ":y>=", yt)
      taus <- draws[, ta, drop = FALSE]
      tauInfo <- data.frame(intercept = 1 + co, name = namtau, x = xt, y = yt)
      ## Need taus as a 3-dim array for intercept correction for centering
      ## Also helps with undoing the QR orthogonalization
      mtaus <- array(taus, dim = c(ndraws, pppo, k - 2))

      for (j in 1:(k - 2)) {
        mtaus[, , j] <- dropadim(mtaus, 3, j) %*% t(wqrZ$Rinv)
      }
      taus <- matrix(as.vector(mtaus), nrow = ndraws, ncol = pppo * (k - 2))
    }
    colnames(taus) <- namtau
  }

  debug(4)

  epsmed <- NULL

  debug(5)
  switch(backend,
    rstan = {
      diagnostics <-
        tryCatch(rstan::summary(g, pars = c(al, be, clparm), probs = NULL),
          error = function(...) list(fail = TRUE)
        )
      if (itfailed(diagnostics)) {
        warning("rstan::summary failed; see fit component diagnostics")
        diagnostics <- list(pars = c(al, be, clparm), failed = TRUE)
      } else {
        diagnostics <- diagnostics$summary[, c("n_eff", "Rhat")]
      }
    },
    cmdstan = {
      vsum <- setdiff(incpars, "gamma")
      dm <- capture.output(g$cmdstan_diagnose())[-(1:2)] # remove csv temp file descriptions
      diagnostics <- list(
        message = dm,
        diagnostic_summary = g$diagnostic_summary(),
        summary = as.data.frame(g$summary(variables = vsum))
      )
    }
  )

  debug(6)

  if (length(ppairs)) {
    if (backend == "cmdstan") {
      if (!requireNamespace("bayesplot", quietly = TRUE)) {
        stop("bayesplot package must be installed if using ppairs and cmdstan")
      }
    }
    if (is.character(ppairs)) png(ppairs, width = 1000, height = 1000, pointsize = 11)
    ppa <- tryCatch(
      switch(backend,
        rstan = pairs(g, pars = c(al[1], be, clparm)),
        cmdstan = print(bayesplot::mcmc_pairs(g$draws(c(al[1], be, clparm)),
          np = bayesplot::nuts_params(g)
        ))
      ),
      error = function(...) list(fail = TRUE)
    )
    if (itfailed(ppa)) warning("ppairs failed, probably because of too many parameters for available space")
    if (itfailed(ppa) || is.character(ppairs)) dev.off()
  }

  debug(7)
  # Back-scale to original data scale
  alphacorr <- rowSums(sweep(betas, 2, xbar, "*")) # was xbar/xsd
  alphas <- sweep(alphas, 1, alphacorr, "-")
  if (length(cppo)) {
    sc <- d$pposcore[-1]
    for (i in 1:ndraws) alphas[i, ] <- alphas[i, , drop = FALSE] - sc * sum(taus[i, ] * zbar)
    # Claude Sonnet 5 2026-11-16          2 lines
    # Scale back to raw cppo(y) units AFTER the alphaadj loop above,
    # which must match pposcore's own (possibly normcppo-scaled) units.
    taus <- taus / d$cppo_scale
  } else if (pppo > 0) {
    for (i in 1:ndraws) {
      for (j in 3:k) {
        alphas[i, j - 1] <- alphas[i, j - 1, drop = FALSE] -
          sum(mtaus[i, , j - 2] * zbar)
      }
    }
  }

  #  alphas[, -1] <- alphas[, -1, drop=FALSE] - zalphacorr
  colnames(alphas) <- if (nrp == 1) "Intercept" else paste0("y>=", ylev[-1])
  colnames(betas) <- atr$colnames

  draws <- cbind(alphas, betas, taus)

  debug(8)
  # Claude Sonnet 5 2026-12-22          1 line
  # pMedian (Hodges-Lehmann pseudomedian: the median of all pairwise
  # averages of the draws, computed efficiently by Hmisc::pMedian rather
  # than actually forming all pairs) -- highly robust to outlying
  # posterior draws while being nearly as efficient as the mean.
  param <- rbind(mean = colMeans(draws), median = apply(draws, 2, median),
                 pMedian = apply(draws, 2, Hmisc::pMedian))
  if (method != "sampling") {
    param <- rbind(mode = opt$coefficients, param)
    opt$coefficients <- NULL
  }

  Loo <- lootime <- NULL
  if (loo) {
    lootime <- system.time(
      Loo <- tryCatch(
        switch(backend,
          rstan = rstan::loo(g, cores = cores_loo),
          cmdstan = g$loo(cores = cores_loo)
        ),
        # Claude Sonnet 5 2026-11-23          1 line
        # Capture the real error message instead of discarding it --
        # confirmed directly (in borm()'s identical code) that loo()
        # throws a real, specific error (e.g. "All input values must
        # be finite or -Inf", "NAs not allowed in input") whenever
        # log_lik contains even one -Inf/NaN entry, which this
        # package's own "loo failed" message previously gave no way
        # to see.
        error = function(e) list(fail = TRUE, message = conditionMessage(e))
      )
    )
    if (itfailed(Loo)) {
      # Claude Opus 5.5 2026-12-18          4 lines
      # loo() has no method for cmdstanr's CmdStanMCMC objects
      warning("loo failed: ", Loo$message, "; try running ",
              if (backend == "cmdstan") "stanGet(fit object)$loo(cores=1)"
              else "loo(stanGet(fit object), cores=1)",
              " for more information")
      Loo <- NULL
    }
  }

  debug(9)

  res <- c(
    fit.object,
    list(
      draws = draws, omega = omega,
      gammas = gammas, eps = epsmed,
      param = param,
      psigma = psigma, rsdmean = rsdmean, rsdsd = rsdsd, iprior = iprior,
      xqrsd = xqrsd,
      N = n, Ncens1 = Ncens1, Ncens2 = Ncens2, p = p,
      # Claude Sonnet 5.6 High 2026-12-27          1 line
      n_omitted_censored = n_omitted_censored,
      alphas = al, betas = be, taus = ta, tauInfo = tauInfo,
      xbar = xbar, zbar = zbar, Design = atr, zDesign = zatr,
      scale.pred = c("log odds", "Odds Ratio"),
      x = if (x) X, y = if (y) Y, z = if (x) Z,
      loo = Loo, lootime = lootime,
      clusterInfo = if (length(cluster)) {
        list(
          cluster = if (x) cluster else NULL,
          n = Nc, name = clustername
        )
      },
      opt = opt, diagnostics = diagnostics,
      iter = iter, chains = chains, stancode = stancode, datahash = datahash,
      backend = backend, sampling_time = sampling_time
    )
  )

  if (iprior == 0) res$conc <- conc
  if (iprior == 2) res$ascale <- ascale
  class(res) <- c("blrm", "rmsb", "rms")
  if (length(file)) {
    ## When the fit object is serialized by saveRDS (same issue with save()),
    ## any function in the fit object will have a huge environment stored
    ## with it.  So instead store the function as character strings.
    if (length(cppo)) {
      res2 <- res
      res2$cppo <- deparse(cppo)
      saveRDS(res2, file, compress = "xz")
    } else {
      saveRDS(res, file, compress = "xz")
    }
  }
  res$rstan <- g
  res
}

# Claude Sonnet 5.6 High 2026-12-27          10 lines
# Event Y >= level r (levels 0:k) from a stored response (codes 1:(k+1), or a
# 2-column matrix with -Inf / Inf for censoring); NA if censoring leaves it unknown
brierEvent <- function(y, r, k) {
  a  <- if (is.matrix(y)) y[, 1] - 1 else as.integer(y) - 1
  b  <- if (is.matrix(y)) y[, 2] - 1 else a
  lo <- ifelse(is.infinite(b), pmin(a + 1, k), pmax(a, 0))
  hi <- ifelse(is.infinite(b), k, ifelse(is.infinite(a), pmax(b - 1, 0), b))
  unname(ifelse(lo >= r, 1, ifelse(hi < r, 0, NA)))
}

##' Compute Indexes of Predictive Accuracy and Their Uncertainties
##'
##' For a binary or ordinal logistic regression fit from [blrm()], computes several indexes of predictive accuracy along with highest posterior density intervals for them.  Optionally plots their posterior densities.
##' When there are more than two levels of the outcome variable, computes Somers' Dxy and c-index on a random sample of 10,000 observations.
##' @param fit an object produced by [blrm()]
##' @param ns number of posterior draws to use in the calculations (default is 400)
##' @param prob HPD interval probability (default is 0.95)
##' @param pl set to `TRUE` to plot the posterior densities using base graphics
##' @param dist if `pl` is `TRUE` specifies whether to plot the density estimate (the default) or a histogram
##' @return list of class `blrmStats` whose most important element is `Stats`.  The indexes computed are defined below, with gp, B, EV, and vp computed using the intercept corresponding to the median value of Y.  See <https://fharrell.com/post/addvalue> for more information.
##' \describe{
##'  \item{"Dxy"}{Somers' Dxy rank correlation between predicted and observed.  The concordance probability (c-index; AUROC in the binary Y case) may be obtained from the relationship Dxy=2(c-0.5).  `Dxy` and `C` are `NA` if there is any left or interval censoring.}
##'  \item{"g"}{Gini's mean difference: the average absolute difference over all pairs of linear predictor values}
##'  \item{"gp"}{Gini's mean difference on the predicted probability scale}
##'  \item{"B"}{Brier score for Y >= the level of the middle intercept}
##'  \item{"EV"}{explained variation}
##'  \item{"v"}{variance of linear predictor}
##'  \item{"vp"}{variable of estimated probabilities}
##' }
##' @seealso [Hmisc::rcorr.cens()]
##' @examples
##' \dontrun{
##'   f <- blrm(...)
##'   blrmStats(f, pl=TRUE)   # print and plot
##' }
##' @author Frank Harrell
##' @export
##' @importFrom utils capture.output
blrmStats <- function(fit, ns = 400, prob = 0.95, pl = FALSE,
                      dist = c("density", "hist")) {
  dist <- match.arg(dist)

  f <- fit[c(
    "x", "y", "z", "non.slopes", "interceptRef", "pppo", "cppo",
    "draws", "ylevels", "tauInfo", "Ncens1"
  )]
  X <- f$x
  Z <- f$z
  y <- f$y
  if (length(X) == 0 | length(y) == 0) {
    stop("must have specified x=TRUE, y=TRUE to blrm")
  }
  # Claude Sonnet 5.6 High 2026-12-28          2 lines
  # As in borm() and rms::orm(), no C or Dxy with left or interval censoring
  leftint <- any(f$Ncens1[c("left", "interval")] > 0, na.rm = TRUE)
  # Claude Sonnet 5.6 High 2026-12-28          4 lines
  # Sy: the response used for C and Dxy, with right censoring as in borm()
  anycens <- any(f$Ncens1 > 0)
  Sy <- if (anycens && !leftint) Ocens2Surv(y)
  if (is.matrix(y)) y <- y[, 1]
  # Claude Sonnet 5.6 High 2026-12-28          1 line
  y[is.infinite(y)] <- NA     # left censored; as.integer(-Inf) would warn
  y <- as.integer(y) - 1
  nrp <- f$non.slopes
  kmid <- f$interceptRef # intercept close to median
  s <- tauFetch(f, intercept = kmid, what = "nontau")
  # old fit objects did not include pppo for non-PPO models:
  pppo <- if (!length(f$pppo)) 0 else f$pppo
  ## tauFetch automatically multiplies tau by cppo function if present
  if (pppo > 0) stau <- tauFetch(f, intercept = kmid, what = "tau")
  ndraws <- nrow(s)
  ns <- min(ndraws, ns)
  if (ns < ndraws) {
    j <- sample(1:ndraws, ns, replace = FALSE)
    s <- s[j, , drop = FALSE]
    if (pppo > 0) stau <- stau[j, , drop = FALSE]
  }
  ylev <- f$ylevels
  ybin <- length(ylev) == 2
  stats <- matrix(NA, nrow = ns, ncol = 8)
  colnames(stats) <- c("Dxy", "C", "g", "gp", "B", "EV", "v", "vp")
  # Claude Sonnet 5.6 High 2026-12-27          3 lines
  # B: Brier score for Y >= the level of the middle intercept; omitted if unknown
  event <- brierEvent(f$y, kmid, length(ylev) - 1L)
  if (anyNA(event)) stats <- stats[, colnames(stats) != "B", drop = FALSE]
  # Claude Sonnet 5.6 High 2026-12-28          3 lines
  if (!length(Sy)) Sy <- survival::Surv(y)
  dxy <- function(x, Sy) {
    con <- survival::concordancefit(Sy, x)$count
    conc <- con["concordant"]
    disc <- con["discordant"]
    (conc - disc) / (conc + disc)
  }
  brier <- function(x, y) mean((x - y)^2)
  br2 <- function(p) var(p) / (var(p) + sum(p * (1 - p)) / length(p))

  nobs <- length(y)
  is <- if ((nobs <= 10000) || (length(ylev) == 2)) {
    1:nobs
  } else {
    sample(1:nobs, 10000, replace = FALSE)
  }

  for (i in 1:ns) {
    beta <- s[i, , drop = FALSE]
    lp <- cbind(1, X) %*% t(beta)
    if (pppo > 0) {
      tau <- stau[i, , drop = FALSE]
      lp <- lp + Z %*% t(tau)
    }
    prb <- plogis(lp)
    # Claude Sonnet 5.6 High 2026-12-27          2 lines
    ok <- is[!is.na(y[is])]   # y is NA for omitted censored rows
    # Claude Sonnet 5.6 High 2026-12-28          1 line
    d <- if (leftint) NA_real_ else dxy(lp[ok], Sy[ok])
    C <- (d + 1.) / 2.
    st <- c(
      d, C, GiniMd(lp), GiniMd(prb),
      # Claude Sonnet 5.6 High 2026-12-27          1 line
      if (!anyNA(event)) brier(prb, event),
      br2(prb), var(lp), var(prb)
    )
    stats[i, ] <- st
  }
  sbar <- colMeans(stats)
  se <- apply(stats, 2, sd)
  hpd <- apply(stats, 2, HPDint, prob = prob)
  # Claude Sonnet 5.6 High 2026-12-28          1 line
  sym <- apply(stats, 2, distSym, na.rm = TRUE)

  # Claude Sonnet 5 2026-11-22
  # bormFmtCI (shared, defined in borm.r -- one namespace across R/)
  # wraps the brackets/comma-space in markupSpecs[[lang]]$smaller for
  # non-plain output.
  text <- bormFmtCI(sbar, hpd[1, ], hpd[2, ], dec = 3)
  Stats <- rbind(Mean = sbar, SE = se, hpd = hpd, Symmetry = sym)
  statnames <- colnames(Stats)
  names(text) <- statnames

  if (pl) {
    oldpar <- par(no.readonly = TRUE)
    on.exit(par(oldpar))
    par(mfrow = c(4, 2), mar = c(3, 2, 0.5, 0.5), mgp = c(1.75, .55, 0))
    # Claude Sonnet 5.6 High 2026-12-28          1 line
    for (w in setdiff(statnames, c("C", if (leftint) "Dxy"))) {
      p <- switch(dist,
        density = {
          den <- density(stats[, w])
          plot(den, xlab = w, ylab = "", type = "l", main = "")
        },
        hist = {
          den <- hist(stats[, w],
            probability = TRUE,
            nclass = 100, xlab = w, ylab = "", main = ""
          )
          den$x <- den$breaks
          den$y <- den$density
        }
      )
      ref <- c(sbar[w], hpd[1, w], hpd[2, w])
      abline(v = ref, col = gray(0.85))
      text(min(den$x), max(den$y), paste0("Symmetry:", round(sym[w], 2)),
        adj = c(0, 1), cex = 0.7
      )
    }
  }
  structure(list(
    stats = Stats, text = text, ndraws = ndraws, ns = ns,
    non.slopes = nrp, intercept = kmid
  ), class = "blrmStats")
}

##' Print Details for `blrmStats` Predictive Accuracy Measures
##'
##' Prints results of `blrmStats` with brief explanations
##' @param x an object produced by `blrmStats`
##' @param dec number of digits to round indexes
##' @param ... ignored
##' @examples
##' \dontrun{
##'   f <- blrm(...)
##'   s <- blrmStats(...)
##'   s    # print with defaults
##'   print(s, dec=4)
##' }
##' @author Frank Harrell
##' @export
print.blrmStats <- function(x, dec = 3, ...) {
  ns <- x$ns
  ndraws <- x$ndraws
  if (ns < ndraws) {
    cat(
      "Indexes computed for a random sample of", ns, "of", ndraws,
      "posterior draws\n\n"
    )
  } else {
    cat("Indexes computed on", ndraws, "posterior draws\n\n")
  }

  if (x$non.slopes > 1) {
    cat(
      "gp, B, EV, and vp are for intercept", x$intercept,
      "out of", x$non.slopes, "intercepts\n\n"
    )
  }
  print(round(x$stats, dec))
  cat("\nDxy: 2*(C - 0.5)   C: concordance probability",
    "g: Gini mean |difference| on linear predictor (lp)",
    # Claude Sonnet 5.6 High 2026-12-27          2 lines
    paste0("gp: Gini on predicted probability",
           if ("B" %in% colnames(x$stats)) "        B: Brier score"),
    "EV: explained variation on prob. scale   v: var(lp)   vp: var(prob)\n",
    sep = "\n"
  )
}


##' Print [blrm()] Results
##'
##' Prints main results from [blrm()] along with indexes and predictive accuracy and their highest posterior density intervals computed from `blrmStats`.
##' @param x object created by [blrm()]
##' @param dec number of digits to print to the right of the decimal
##' @param coefs specify `FALSE` to suppress printing parameter estimates, and in integer k to print only the first k
##' @param intercepts set to `FALSE` to suppress printing intercepts.   Default is to print them unless there are more than 9.
##' @param prob HPD interval probability for summary indexes
##' @param ns number of random samples of the posterior draws for use in computing HPD intervals for accuracy indexes
##' @param title title of output, constructed by default
##' @param ... passed to `prModFit`
##' @examples
##' \dontrun{
##'   f <- blrm(...)
##'   options(prType='html')   # default is prType='plain'; also can be
##'                            # 'latex' or 'typst'
##'   f               # print using defaults
##'   print(f, posterior.summary='median')   # instead of post. means
##' }
##' @author Frank Harrell
##' @export
print.blrm <- function(x, dec = 4, coefs = TRUE, intercepts = x$non.slopes < 10,
                       prob = 0.95, ns = 400, title = NULL, ...) {
  latex <- prType() == "latex"

  if (!length(title)) {
    title <- paste0(
      "Bayesian",
      if (length(x$cppo)) " Constrained",
      if (x$pppo > 0) " Partial",
      if (length(x$ylevels) > 2) " Proportional Odds Ordinal",
      " Logistic Model"
    )
  }
  iprior <- x$iprior
  if (!length(iprior)) iprior <- 0 ## backward compatibility
  iprior <- as.character(iprior)
  conc <- x[["conc"]]
  ascale <- x$ascale
  subtitle <-
    switch(iprior,
      "0" = paste(
        "Dirichlet Priors With Concentration Parameter",
        round(conc, 3), "for Intercepts"
      ),
      "1" = "Non-informative Priors for Intercepts",
      "2" = paste(
        "t-Distribution Priors With 3 d.f. and Scale Parameter",
        round(ascale, 2), "for Intercepts"
      )
    )

  z <- list()

  if (length(x$freq) > 3 && length(x$freq) < 50)
    z <- c(z, list(rms::prModItem(
      "print", list(x$freq),
      title = "Frequencies of Responses"
    )))
  if (length(x$na.action))
    z <- c(z, list(rms::prModItem(
      paste("naprint", class(x$na.action), sep = "."),
      list(x$na.action)
    )))
  qro <- function(x) {
    hpd <- HPDint(x, prob)
    bormFmtCI(median(x), hpd[1], hpd[2], dec = 4)
  }
  ci <- x$clusterInfo
  sigmasum <- NULL
  if (length(ci)) sigmasum <- qro(x$omega[, "sigmag"])

  loo <- x$loo
  elpd_loo <- p_loo <- looic <- NULL
  if (length(loo)) {
    lo <- loo$estimates
    nlo <- rownames(lo)
    lo <- bormFmtPM(lo[, "Estimate"], lo[, "SE"], dec = 2)
    elpd_loo <- lo[1]
    p_loo <- lo[2]
    looic <- lo[3]
  }
  # Claude Sonnet 5 2026-11-14          1 line
  # Matches print.orm(), which displays Ncens1 (original counts), not
  # Ncens2 (post-coding counts after tail-category reclassification).
  Ncens <- x$Ncens1
  L <- if (Ncens[1] > 0) paste0("L=", Ncens[1])
  R <- if (Ncens[2] > 0) paste0("R=", Ncens[2])
  int <- if (Ncens[3] > 0) paste0("I=", Ncens[3])
  ce <- if (sum(Ncens) > 0) sum(Ncens)
  ced <- if (sum(Ncens) > 0) {
    paste0(paste(c(L, R, int), collapse = ", "))
  }
  stime <- if (length(x$sampling_time)) paste0(round(x$sampling_time, 1), "s")

  misc <- rms::reListclean(
    Obs = x$N,
    Censored = ce,
    " " = ced,
    Draws = nrow(x$draws),
    Chains = x$chains,
    Time = stime,
    Imputations = x$n.impute,
    p = x$p,
    "Cluster on" = ci$name,
    Clusters = ci$n,
    "sigma gamma" = sigmasum
  )

  ## "~~" vs " " spacing prefix below is latex-only, missing a dedicated
  ## typst case (typst falls into the plain-space "else" branch) --
  ## cosmetic, not broken output, so left as-is here, matching the same
  ## item flagged but deliberately not changed in rms's print.lrm and
  ## print.orm.
  if (length(x$freq) < 4) {
    names(x$freq) <- paste(if (latex) "~~" else " ",
      names(x$freq),
      sep = ""
    )
    misc <- c(misc[1], x$freq, misc[-1])
  }
  a <- blrmStats(x, ns = ns)$text
  mixed <- rms::reListclean(
    "LOO log L" = elpd_loo,
    "LOO IC" = looic,
    "Effective p" = p_loo,
    B = a["B"]
  )

  disc <- rms::reListclean(
    g = a["g"],
    gp = a["gp"],
    EV = a["EV"],
    v = a["v"],
    vp = a["vp"]
  )

  discr <- rms::reListclean(
    C = a["C"],
    Dxy = a["Dxy"]
  )


  headings <- c(
    "", "Mixed Calibration/\nDiscrimination Indexes",
    "Discrimination\nIndexes",
    "Rank Discrim.\nIndexes"
  )

  data <- list(misc, c(mixed, NA), c(disc, NA), c(discr, NA))
  # Claude Sonnet 5 2026-11-22
  # Plain-text-only, matching print.borm()'s own identical change: see
  # prStats()'s widthadj= argument.
  widthadj <- c(3, 0, -5, 0)
  z <- c(z, list(rms::prModItem(
    "stats", list(headings = headings, data = data, widthadj = widthadj)
  )))

  if (coefs)
    z <- c(z, list(rms::prModItem(
      "coefmatrix",
      list(bayes = print.rmsb(x,
        prob = prob, intercepts = intercepts,
        pr = FALSE
      ))
    )))

  if (length(x$pcontrast))
    z <- c(z, list(rms::prModItem(
      "print", list(deparse(x$pcontrast)),
      title = "Contrasts Given Priors"
    )))

  if (length(x$npcontrast))
    z <- c(z, list(rms::prModItem(
      "print", list(deparse(x$npcontrast)),
      title = "Contrasts Given Priors for Non-Proportional Odds Effects"
    )))

  rms::prModFit(x,
    title = title, z, digits = dec, coefs = coefs,
    subtitle = subtitle, ...
  )
}

##' Make predictions from a [blrm()] fit
##'
##' Predict method for [blrm()] objects
##' @param object,...,type,se.fit,codes see [rms::predict.lrm()]
##' @param kint	This is only useful in a multiple intercept model such as the ordinal	logistic model. There to use to second of three intercepts, for example,	specify `kint=2`. The default is the middle	intercept corresponding to the median `y`.  You can specify `ycut` instead, and the intercept	corresponding to Y >= `ycut` will be used for `kint`.
##' @param ycut for an ordinal model specifies the Y cutoff to use in evaluating departures from proportional odds, when the constrained partial proportional odds model is used.  When omitted, `ycut`	is implied by `kint`.  The only time it is absolutely mandatory	to specify `ycut` is when computing an effect (e.g., odds ratio) at a level of the response variable that did not occur in the data.	This would only occur when the `cppo` function given to	`blrm` is a continuous function.  If `type='x'` and neither `kint` nor `ycut` are given, the partial PO part of the design matrix is not multiplied by the `cppo` function.  If `type='x'`, the number of predicted observations is 1, `ycut` is longer than 1, and `zcppo` is `TRUE`, predictions are duplicated to the length of `ycut` as it is assumed that the user wants to see the effect of varying `ycut`, e.g., to see cutoff-specific odds ratios.
##' @param zcppo applies only to `type='x'` for a constrained partial PO model.  Set to `FALSE` to prevent multiplication of Z matrix by `cppo(ycut)`.
##' @param Zmatrix set to `FALSE` to exclude the partial PO Z matrix from the returned design matrix if `type='x'`
##' @param fun a function to evaluate on the linear predictor, e.g. a function created by [Mean.blrm()] or [Quantile.blrm()]
##' @param funint set to `FALSE` if `fun` is not a function such as the result of [Mean.blrm()], [Quantile.blrm()], or [ExProb.blrm()] that	contains an `intercepts` argument
##' @param posterior.summary set to `'median'` to use the posterior median instead of the mean, or (as of 2026-12-22) `'pMedian'` for the Hodges-Lehmann pseudomedian -- the median of all pairwise averages of the posterior draws, computed efficiently by [Hmisc::pMedian()] rather than by forming all pairs -- which is highly robust to outlying draws while being almost as efficient as the mean. Set to `'all'` to compute the needed quantity for all posterior draws, and return one more dimension in the array.
##' @param cint probability for highest posterior density interval.  Set to `FALSE` to suppress calculation of the interval.
##' @param tmax for `type='mean'`, values of Y above `tmax` are set to `tmax` in computing the mean, giving for example restricted mean survival time for censored Y.  Must not exceed the largest Y value.
##' @return a data frame,  matrix, or vector with posterior summaries for the requested quantity, plus an attribute `'draws'` that has all the posterior draws for that quantity.  For `type='fitted'` and `type='fitted.ind'` this attribute is a 3-dimensional array representing draws x observations generating predictions x levels of Y.
##' @examples
##' \dontrun{
##'   f <- blrm(...)
##'   predict(f, newdata, type='...', posterior.summary='median')
##' }
##' @seealso [rms::predict.lrm()]
##' @author Frank Harrell
##' @md
##' @export
predict.blrm <-
  function(object, ...,
           kint = NULL, ycut = NULL, zcppo = TRUE, Zmatrix = TRUE,
           fun = NULL, funint = TRUE,
           type = c(
             "lp", "fitted", "fitted.ind", "mean", "x", "data.frame",
             "terms", "cterms", "ccterms", "adjto", "adjto.data.frame",
             "model.frame"
           ),
           se.fit = FALSE, codes = FALSE,
           posterior.summary = c("mean", "median", "pMedian", "all"), cint = 0.95,
           tmax = NULL) {
    type <- match.arg(type)
    posterior.summary <- match.arg(posterior.summary)
    # Claude Opus 5.5 2026-12-20          1 line
    if (length(tmax) && type != "mean") stop('tmax applies only to type="mean"')

    if (se.fit) warning("se.fit does not apply to Bayesian models")
    if (posterior.summary == "all" && !missing(cint) && cint) {
      warn_once('cint ignored when posterior.summary="all"')
    }

    kintgiven <- length(kint) > 0
    iref <- object$interceptRef
    if (!kintgiven) kint <- iref

    ylevels <- object$ylevels
    ycutgiven <- length(ycut) > 0
    # if(kintgiven && ycutgiven) stop('may only specify one of kint, ycut')
    if (!ycutgiven) ycut <- ylevels[kint + 1]
    if (ycutgiven) {
      if (type == "lp" && length(ycut) > 1) {
        stop('ycut may only be a scalar for type="lp"')
      }
      kint <- if (all.is.numeric(ylevels)) {
        which(ylevels == ycut[1]) - 1
      } else {
        max((1:length(ylevels))[ylevels <= ycut[1]]) - 1
      }
    }

    pppo <- object$pppo
    if (pppo == 0) zcppo <- FALSE

    if (type == "x" && (pppo == 0 || !Zmatrix)) {
      return(predictrms(object, ..., type = "x"))
    }

    if (type %in% c(
      "data.frame", "terms", "cterms", "ccterms",
      "adjto", "adjto.data.frame", "model.frame"
    )) {
      return(predictrms(object, ..., type = type))
    }

    if (pppo > 0) {
      cppo <- object$cppo
      if (!length(cppo)) {
        stop("only constrained partial PO models are implemented at present")
      }
    }

    X <- predictrms(object, ..., type = "x")
    rnam <- rownames(X)
    n <- nrow(X)

    if (pppo > 0) {
      Z <- predictrms(object, ..., type = "x", second = TRUE)
      nz <- nrow(Z)
      if (n != nz) stop("program logic error 4")
      if (type == "x" && zcppo) {
        ly <- length(ycut)
        if (nz == 1 && ly > 1) {
          X <- X[rep(1, ly), , drop = FALSE]
          Z <- Z[rep(1, ly), , drop = FALSE]
        } else if (ly %nin% c(1, nz)) {
          stop("ycut must be of length 1 or the number of requested predictions")
        }
        nz <- nrow(Z)
        ycut <- rep(ycut, length = nz)
        for (i in 1:nz) Z[i, ] <- Z[i, ] * cppo(ycut[i])
      }
      if (type == "x") {
        return(cbind(X, Z))
      }
    }

    ns <- object$non.slopes
    tauinfo <- object$tauInfo

    if (ns == 1 && length(fun) && funint) {
      stop("specifying fun= with funint=TRUE makes no sense with a binary response")
    }

    draws <- object$draws
    ndraws <- nrow(draws)
    p <- ncol(draws)
    cn <- colnames(draws)
    ints <- draws[, 1:ns, drop = FALSE]
    betanam <- setdiff(cn, c(cn[1:ns], tauinfo$name))
    betas <- draws[, betanam, drop = FALSE]
    if (pppo > 0) {
      taunam <- tauinfo$name
      taus <- draws[, taunam, drop = FALSE]
    }

    # Claude Sonnet 5 2026-12-22          1 line
    # pMedian: Hodges-Lehmann pseudomedian, computed efficiently by
    # Hmisc::pMedian -- highly robust to outlying draws, almost as
    # efficient as the mean.
    postsum <- switch(posterior.summary,
      mean = mean,
      median = median,
      pMedian = Hmisc::pMedian,
      all = function(z) z
    )

    if (type == "lp") {
      ## If linear predictor is requested, only one intercept applies and
      ## if the HPD interval is not requested, don't need to keep draws after
      ## getting posterior summaries of parameters
      ## Note that fun= that is not a function of all the intercepts can be
      ## simply applied to linear predictor at reference intercept
      if (length(ycut) %nin% c(1, n)) {
        stop("ycut must be of length 1 or the number of requested predictions")
      }
      ycut <- rep(ycut, length = n)

      draws1int <- draws[, c(kint, (ns + 1):p), drop = FALSE]

      if (posterior.summary != "all" &&
        (!length(fun) || !funint) & !cint) {
        if (pppo > 0) {
          for (i in 1:n) Z[i, ] <- Z[i, ] * cppo(ycut[i])
          X <- cbind(X, Z)
        }
        cof <- apply(draws1int, 2, postsum)
        lp <- matxv(X, cof)
        if (length(fun)) lp <- fun(lp)
        return(lp)
      }

      ## Compute lp and for all posterior draws to create an ndraws x n matrix
      if (!length(fun) || !funint) {
        if (pppo > 0) {
          for (i in 1:n) Z[i, ] <- Z[i, ] * cppo(ycut[i])
          X <- cbind(X, Z)
        }
        lp <- t(matxv(X, draws1int, bmat = TRUE))
        if (length(fun)) lp <- fun(lp)
        if (posterior.summary == "all") {
          return(lp)
        }
        lpsum <- apply(lp, 2, postsum)
        if (!cint) {
          return(lpsum)
        }

        ## When not 'all' the no-cint case was handled above.  Compute HPD
        ## intervals for each prediction
        hpd <- apply(lp, 2, HPDint, prob = cint)
        return(list(linear.predictors = lpsum, lower = hpd[1, ], upper = hpd[2, ]))
      }

      ## What's left is a complex linear predictor request, i.e., for
      ## a function that must use all the intercepts from each draw

      xb <- t(matxv(X, cbind(ints[, iref], betas), bmat = TRUE))
      ztau <- if (pppo > 0) t(matxv(Z, taus, bmat = TRUE))
      r <- matrix(NA, nrow = ndraws, ncol = n)
      for (i in 1:ndraws) {
        r[i, ] <- fun(xb[i, ], lptau = ztau[i, ], intercepts = ints[i, ], codes = codes)
      }
      if (posterior.summary == "all") {
        return(r)
      }
      rsum <- apply(r, 2, postsum)
      if (!cint) {
        return(rsum)
      }
      hpd <- apply(r, 2, HPDint, prob = cint)
      r <- list(linear.predictors = rsum, lower = hpd[1, ], upper = hpd[2, ])
      return(r)
    }

    ## What's left is type=fitted, fitted.ind

    ## Get cumulative probability function used
    link <- object$link
    cumprob <- eval(rms::probabilityFamilies[[link]][1])
    # Handle binary logistic model
    if (ns == 1) {
      return(cumprob(sweep(betas %*% t(X), 1, ints[, 1], "+")))
    }

    cnam <- cn[1:ns]
    # First intercept corresponds to second distinct Y value
    if (pppo > 0) cppos <- cppo(ylevels[-1])

    ynam <- paste(object$yname, "=", ylevels, sep = "")
    PP <- array(NA,
      dim = c(ndraws, n, ns),
      dimnames = list(NULL, rnam, cnam)
    )
    PPeq <- array(NA,
      dim = c(ndraws, n, ns + 1),
      dimnames = list(NULL, rnam, ynam)
    )

    for (i in 1:ndraws) {
      inti <- ints[i, ] # alphas for ith draw
      betai <- betas[i, , drop = FALSE]
      xb <- X %*% t(betai) # n x 1
      if (pppo > 0) {
        taui <- taus[i, , drop = FALSE]
        zt <- Z %*% t(taui) # n x 1
      }
      for (j in 1:n) {
        ep <- inti + xb[j] # 1 x ns
        if (pppo > 0) ep <- ep + cppos * zt[j]
        ep <- cumprob(ep)
        PP[i, j, ] <- ep
        # Claude Sonnet 5 2026-11-21
        # type='mean' also needs the category (not just cumulative)
        # probabilities, exactly like 'fitted.ind' -- confirmed this
        # was the actual cause of type='mean' crashing ("attempt to set
        # an attribute on NULL") on a plain, non-borm, non-yde ordinal
        # blrm() fit: 'mean' is listed in this function's own type=
        # choices but had no case in the switch() below at all.
        if (type %in% c("fitted.ind", "mean")) PPeq[i, j, ] <- c(1., ep) - c(ep, 0.)
      }
    }

    # Claude Sonnet 5 2026-11-21          entire block
    # type='mean': per-draw mean is PPeq[i, j, ] %*% ylevels (the same
    # weighted-category-probability-sum identity Mean.lrm()/predict.orm()
    # use), then summarized across draws exactly like the type='lp'
    # block above (posterior.summary mean/median/all, HPD via cint) --
    # returns here rather than falling through to the fitted/fitted.ind-
    # specific data-frame-shaping code below, which doesn't apply.
    if (type == "mean") {
      yl <- if (codes) 1 : length(ylevels) else as.numeric(ylevels)
      if (any(is.na(yl)))
        stop('values of response levels must be numeric when codes=FALSE')
      yl <- meanTmax(yl, tmax)   # Claude Opus 5.5 2026-12-20
      Rm <- matrix(NA_real_, ndraws, n, dimnames = list(NULL, rnam))
      for (i in 1 : ndraws) Rm[i, ] <- PPeq[i, , ] %*% yl
      if (posterior.summary == "all") return(Rm)
      rsum <- apply(Rm, 2, postsum)
      if (!cint) return(rsum)
      hpd <- apply(Rm, 2, HPDint, prob = cint)
      return(list(mean = rsum, lower = hpd[1, ], upper = hpd[2, ]))
    }

    if (posterior.summary == "all") {
      return(switch(type,
        fitted     = PP,
        fitted.ind = PPeq
      ))
    }

    h <- function(x) {
      s <- postsum(x)
      ci <- HPDint(x, cint)
      r <- c(s, ci)
      names(r)[1] <- posterior.summary
      r
    }

    ## Function to summarize a 3-d array and transform the results
    ## to a data frame with variables x (row names of predictions), y level,
    ## mean/median, Lower, Upper
    ## Input is ndraws x # predicton requests x # y categories (less 1 if cum.p.)

    s3 <- function(x) {
      yl <- if (type == "fitted") cnam else ynam
      d <- expand.grid(
        y = yl, x = rnam, stat = NA, Lower = NA, Upper = NA,
        stringsAsFactors = FALSE
      )
      for (i in 1:nrow(d)) {
        u <- h(x[, d$x[i], d$y[i]])
        d$stat[i] <- u[1]
        d$Lower[i] <- u["Lower"]
        d$Upper[i] <- u["Upper"]
      }
      names(d)[3] <- upFirst(posterior.summary)
      d
    }

    ## Similar for a 2-d array
    # s2 <- function(x) {
    #  d <- expand.grid(x = rnam, stat=NA, Lower=NA, Upper=NA,
    #                   stringsAsFactors=FALSE)
    #  for(i in 1 : nrow(d)) {
    #    u <- h(x[, d$x[i]])
    #    d$stat[i]  <- u[1]
    #    d$Lower[i] <- u['Lower']
    #    d$Upper[i] <- u['Upper']
    #  }
    #  names(d)[2] <- Hmisc::upFirst(posterior.summary)
    #  d
    # }

    r <- switch(type,
      fitted = structure(s3(PP), draws = PP),
      fitted.ind = structure(s3(PPeq), draws = PPeq)
    )

    class(r) <- c("predict.blrm", class(r))
    r
  }

##' Print Predictions for [blrm()]
##'
##' Prints the summary portion of the results of `predict.blrm`
##' @param x result from `predict.blrm`
##' @param digits number of digits to round numeric results
##' @param ... ignored
##' @author Frank Harrell
##' @export
print.predict.blrm <- function(x, digits = 3, ...) {
  numvar <- sapply(x, is.numeric)
  numvar <- names(numvar)[numvar]
  for (j in numvar) x[, j] <- round(x[, j], digits)
  print.data.frame(x)
}


##' Function Generator for Mean Y for [blrm()]
##'
##' Creates a function to turn a posterior summarized linear predictor lp (e.g. using posterior mean of intercepts and slopes) computed at the reference intercept into e.g. an estimate of mean Y using the posterior mean of all the intercept.  `lptau` must be provided when call the created function if the model is a partial proportional odds model.
##' @param object a [blrm()] fit
##' @param codes if `TRUE`, use the integer codes \eqn{1,2,\ldots,k} for the \eqn{k}-level response in computing the predicted mean response.
##' @param posterior.summary defaults to posterior mean; may also specify `"median"` or (as of 2026-12-22) `"pMedian"` for the Hodges-Lehmann pseudomedian -- the median of all pairwise averages of the posterior draws, computed efficiently by [Hmisc::pMedian()] rather than by forming all pairs -- which is highly robust to outlying draws while being almost as efficient as the mean.  Must be consistent with the summary used when creating `lp`.
##' @param tmax values of Y above `tmax` are set to `tmax` in computing the mean, giving for example restricted mean survival time for censored Y.  May also be given to the created function.
##' @param ... ignored
##' @return an R function
##' @author Frank Harrell
##' @method Mean blrm
##' @export
Mean.blrm <- function(object, codes = FALSE,
                      posterior.summary = c("mean", "median", "pMedian"), tmax = NULL, ...) {
  posterior.summary <- match.arg(posterior.summary)
  ns <- Hmisc::num.intercepts(object)
  if (ns < 2) {
    stop("using this function only makes sense for >2 ordered response categories")
  }

  ## Get cumulative probability function used
  link <- object$link
  cumprob <- eval(probabilityFamilies[[link]][1])

  cof <- coef(object, stat = posterior.summary)
  intercepts <- cof[1:ns]

  f <- function(lp = numeric(0), lptau = numeric(0),
                intercepts = numeric(0), ylevels = numeric(0), codes = FALSE,
                interceptRef = integer(0), cppo = NULL, cumprob = cumprob,
                tmax = NULL) {
    ns <- length(intercepts)
    ## assume lp is computed at the reference intercept
    ## subtract the reference intercept so can use all intercepts
    lp <- lp - intercepts[interceptRef]
    xb <- sapply(intercepts, "+", lp) # n x ns matrix; adds all ints to lp

    if (length(lptau)) {
      cppos <- cppo(ylevels[-1]) # first intercept corresponds to 2nd Y
      for (j in 1:ns) {
        xb[, j] <- xb[, j] + cppos[j] * lptau
      }
    }

    if (codes) {
      ylevels <- 1:length(ylevels)
    } else {
      ylevels <- as.numeric(ylevels)
      if (any(is.na(ylevels))) {
        stop("values of response levels must be numeric when codes=FALSE")
      }
    }

    ylevels <- meanTmax(ylevels, tmax)   # Claude Opus 5.5 2026-12-20
    P <- matrix(cumprob(xb), ncol = ns)
    P <- cbind(1, P) - cbind(P, 0)
    m <- drop(P %*% ylevels)
    names(m) <- names(lp)
    m
  }

  ir <- object$interceptRef
  if (!length(ir)) ir <- 1
  formals(f) <- list(
    lp = numeric(0), lptau = numeric(0), intercepts = intercepts,
    ylevels = object$ylevels, codes = codes,
    interceptRef = ir, cppo = object$cppo,
    cumprob = cumprob, tmax = tmax
  )
  f
}

##' Response Values for a Restricted Mean
##'
##' Internal helper for the `type='mean'` code of [predict.blrm()],
##' [predict.borm()], and the functions created by [Mean.blrm()] and
##' [Mean.borm()]: sets response values above `tmax` to `tmax`, giving a
##' restricted mean such as restricted mean survival time.  Parallels
##' `rms`'s own internal `ordMeanValues()`.
##' @param values numeric response values (or codes), in increasing order
##' @param tmax restriction value or `NULL` (no restriction)
##' @return `values`, possibly truncated
##' @author Frank Harrell
##' @noRd
meanTmax <- function(values, tmax) {
  if (!length(tmax)) return(values)
  if (length(tmax) != 1 || !is.numeric(tmax))
    stop("tmax must be a single number")
  if (tmax > max(values))
    stop("tmax=", tmax, " > maximum observed Y=", format(max(values)))
  values[values > tmax] <- tmax
  values
}

##' Interpolated Quantiles for Many Ordinal Distributions at Once
##'
##' Internal helper for [Quantile.blrm()] and `bormYdeInvertP()`, giving the
##' same estimates as the default method of [rms::Quantile.orm()].  Position
##' `pos` of a distribution is element `pos` of `c(1, P, 0)`, where `P` is
##' Prob(Y >= y) for all levels of y after the first.
##' @param tp target exceedance probability (scalar)
##' @param values the `k` values of Y
##' @param k number of levels of Y
##' @param prob function of a vector of positions, one per distribution,
##'   returning their probabilities
##' @param nabove for each distribution, the number of positions with
##'   probability above `tp`
##' @param mono `TRUE`, or a logical vector flagging non-increasing `P`
##' @param curve function of `i` returning `c(P, 0)` for distribution `i`
##' @param P matrix whose rows are `c(1, P, 0)`, needed only if any `mono`
##'   is `FALSE`
##' @return vector of quantiles
##' @author Frank Harrell
##' @noRd
# Claude Sonnet 5.6 High 2026-12-28          45 lines
ordQuantileInterp <- function(tp, values, k, prob, nabove, mono, curve, P = NULL) {
  m   <- length(nabove)
  p1  <- prob(rep(2, m))
  pns <- prob(rep(k, m))
  ## Y value paired with position pos
  node <- function(pos) {
    w <- (prob(pos) - p1) / (pns - p1)
    w[pos == 1] <- 0
    w[pos == k + 1] <- 1
    (1 - w) * values[pmax(pos - 1, 1)] + w * values[pmin(pos, k)]
  }
  i1 <- pmin(pmax(nabove, 1), k)
  i2 <- i1 + 1
  ## Non-monotonic P: approx() sorts the points, so it interpolates between
  ## the smallest probability above tp and the largest one not above it
  bad <- if (isTRUE(all(mono))) integer(0) else which(!mono)
  if (length(bad)) {
    Q  <- P[bad, , drop = FALSE]
    up <- -Q
    up[Q <= tp] <- -Inf
    i1[bad] <- max.col(up, ties.method = "first")
    dn <- Q
    dn[Q > tp] <- -Inf
    i2[bad] <- max.col(dn, ties.method = "first")
  }
  x1 <- prob(i1)
  x2 <- prob(i2)
  y2 <- node(i2)
  z  <- y2 + (node(i1) - y2) * ((tp - x2) / (x1 - x2))
  ## Distributions with tied or non-monotonic probabilities: use approx() as
  ## rms does
  untied <- (i1 == 1 | prob(pmax(i1 - 1, 1)) != x1) &
    (i2 == k + 1 | prob(pmin(i2 + 1, k + 1)) != x2)
  if (length(bad)) {
    untied[bad] <- rowSums(Q == x1[bad]) == 1 & rowSums(Q == x2[bad]) == 1 &
      pns[bad] != p1[bad]
  }
  simple <- x1 > tp & x2 <= tp & untied & !is.na(z)
  for (i in which(!simple)) {
    cp <- curve(i)
    ws <- c(0, (cp[-k] - cp[1]) / (cp[k - 1] - cp[1]), 1)
    yi <- (1 - ws) * c(values[1], values) + ws * c(values, values[k])
    z[i] <- approx(c(1, cp), yi, xout = tp, rule = 2)$y
  }
  z
}

##' Function Generator for Quantiles of Y for [blrm()]
##'
##' Creates a function to turn a posterior summarized linear predictor lp (e.g. using posterior mean of intercepts and slopes) computed at the reference intercept into e.g. an estimate of a quantile of Y using the posterior mean of all the intercepts.  `lptau` must be provided when call the created function if the model is a partial proportional odds model.  The created function has an argument `method`, with the same meaning as in [rms::Quantile.orm()]: `"interpolated"` (the default) or `"discrete"` (the smallest Y value whose cumulative probability is at least `q`).
##' @param object a [blrm()] fit
##' @param codes if `TRUE`, use the integer codes \eqn{1,2,\ldots,k} for the \eqn{k}-level response in computing the quantile
##' @param posterior.summary defaults to posterior mean; may also specify `"median"` or (as of 2026-12-22) `"pMedian"` for the Hodges-Lehmann pseudomedian -- the median of all pairwise averages of the posterior draws, computed efficiently by [Hmisc::pMedian()] rather than by forming all pairs -- which is highly robust to outlying draws while being almost as efficient as the mean.  Must be consistent with the summary used when creating `lp`.
##' @param ... ignored
##' @return an R function
##' @author Frank Harrell
##' @method Quantile blrm
##' @export
Quantile.blrm <- function(object, codes = FALSE,
                          posterior.summary = c("mean", "median", "pMedian"), ...) {
  posterior.summary <- match.arg(posterior.summary)
  ns <- Hmisc::num.intercepts(object)
  if (ns < 2) {
    stop("using this function only makes sense for >2 ordered response categories")
  }

  ## Get cumulative probability function used
  link <- object$link
  pfam <- rms::probabilityFamilies[[link]]
  cumprob <- eval(pfam[1])
  inverse <- eval(pfam[2])

  cof <- coef(object, stat = posterior.summary)
  intercepts <- cof[1:ns]

  # Claude Sonnet 5.6 High 2026-12-28          109 lines
  f <- function(q = .5, lp = numeric(0), lptau = numeric(0),
                intercepts = numeric(0), ylevels = numeric(0), codes = FALSE,
                interceptRef = integer(0), cppo = NULL,
                cumprob = NULL, inverse = NULL,
                method = c("interpolated", "discrete")) {
    method <- match.arg(method)
    n  <- length(lp)
    ns <- length(intercepts)
    ppo <- length(lptau) > 0
    if (ppo) {
      if (length(lptau) != n) stop("lp and lptau must have the same length")
      ## cppo is a function of Y, so evaluate it before codes are substituted
      yv <- suppressWarnings(as.numeric(ylevels))
      cppos <- cppo(if (any(is.na(yv))) ylevels[-1] else yv[-1])
    }
    if (codes) {
      values <- seq_along(ylevels)
    } else {
      values <- as.numeric(ylevels)
      if (any(is.na(values))) {
        stop("values of response levels must be numeric when codes=FALSE")
      }
    }

    ## Same estimators as rms::Quantile.orm.  Observations are processed
    ## together because this function is called once per posterior draw by
    ## predict() and Predict().  Under proportional odds the probabilities
    ## are monotonic in the intercepts, so only the few surrounding the
    ## quantile are computed.  Otherwise all of them are, in blocks to
    ## limit memory
    lp <- lp - intercepts[interceptRef]
    k  <- ns + 1
    tp <- cumprob(inverse(1 - q))
    quant <- matrix(NA_real_, n, length(q))
    lookup <- !ppo && isFALSE(is.unsorted(-intercepts)) &&
      isTRUE(all(q >= 0 & q <= 1))
    block <- if (lookup) max(1, n) else max(1, floor(1e6 / k))
    for (rows in split(seq_len(n), ceiling(seq_len(n) / block))) {
      m  <- length(rows)
      if (lookup) {
        rows <- rows[!is.na(lp[rows])]
        m    <- length(rows)
        if (!m) next
        x  <- unname(lp[rows])
        a1 <- unname(intercepts)
        ## Value in position pos of c(1, Prob(Y >= y) for y after first, 0)
        prob <- function(pos) {
          p <- as.numeric(pos == 1)
          i <- pos > 1 & pos <= k
          p[i] <- cumprob(a1[pos[i] - 1] + x[i])
          p
        }
        ## Number of intercepts whose probability satisfies above(), where
        ## above(p) is p > target apart from rounding
        count <- function(target, above) {
          h <- findInterval(x - inverse(target), -a1, left.open = TRUE)
          repeat {
            i <- which(h > 0)
            i <- i[!above(cumprob(a1[h[i]] + x[i]))]
            if (!length(i)) break
            h[i] <- h[i] - 1L
          }
          repeat {
            i <- which(h < ns)
            i <- i[above(cumprob(a1[h[i] + 1L] + x[i]))]
            if (!length(i)) break
            h[i] <- h[i] + 1L
          }
          h
        }
      } else {
        lb <- matrix(intercepts, m, ns, byrow = TRUE) + unname(lp[rows])
        if (ppo) lb <- lb + outer(unname(lptau[rows]), unname(cppos))
        good <- !is.na(rowSums(lb))
        rows <- rows[good]
        lb   <- lb[good, , drop = FALSE]
        m    <- length(rows)
        if (!m) next
        ## Prob(Y >= y) for all k levels of y, followed by 0
        P <- cbind(1, matrix(cumprob(lb), m), 0)
        prob <- function(pos) P[cbind(seq_len(m), pos)]
      }
      if (method == "discrete") {
        for (j in seq_along(q)) {
          quant[rows, j] <- if (lookup) {
            values[count(1 - q[j], function(p) 1 - p < q[j]) + 1L]
          } else {
            cdf <- 1 - P[, -1, drop = FALSE]
            values[max.col(cdf >= q[j], ties.method = "first")]
          }
        }
        next
      }
      mono <- if (lookup) TRUE else
        rowSums(P[, -1, drop = FALSE] > P[, -(k + 1), drop = FALSE]) == 0
      curve <- if (lookup) function(i) c(cumprob(a1 + x[i]), 0)
               else function(i) P[i, -1]
      for (j in seq_along(q)) {
        nabove <- if (lookup) (1 > tp[j]) + count(tp[j], function(p) p > tp[j])
                  else rowSums(P > tp[j])
        quant[rows, j] <- ordQuantileInterp(tp[j], values, k, prob, nabove,
                                            mono, curve, if (!lookup) P)
      }
    }
    if (length(q) == 1) return(setNames(quant[, 1], names(lp)))
    if (n == 1) return(quant[1, ])
    rownames(quant) <- names(lp)
    quant
  }
  ir <- object$interceptRef
  if (!length(ir)) ir <- 1
  formals(f) <- list(
    q = .5, lp = numeric(0), lptau = numeric(0),
    intercepts = intercepts,
    ylevels = object$ylevels, codes = codes,
    interceptRef = ir,
    cppo = object$cppo, cumprob = cumprob, inverse = inverse, method = c("interpolated", "discrete")
  )
  f
}

##' Function Generator for Exceedance Probabilities for [blrm()]
##'
##' For a [blrm()] object generates a function for computing the	estimates of the function Prob(Y>=y) given one or more values of the linear predictor using the reference (median) intercept.  This function can optionally be evaluated at only a set of user-specified	`y` values, otherwise a right-step function is returned.  There is a plot method for plotting the step functions, and if more than one linear predictor was evaluated multiple step functions are drawn. `ExProb` is especially useful for `nomogram()`.  The linear predictor argument is a posterior summarized linear predictor lp (e.g. using posterior mean of intercepts and slopes) computed at the reference intercept.  `lptau` must be provided when call the created function if the model is a partial proportional odds model.
##' @param object a [blrm()] fit
##' @param posterior.summary defaults to posterior mean; may also specify `"median"` or (as of 2026-12-22) `"pMedian"` for the Hodges-Lehmann pseudomedian -- the median of all pairwise averages of the posterior draws, computed efficiently by [Hmisc::pMedian()] rather than by forming all pairs -- which is highly robust to outlying draws while being almost as efficient as the mean.  Must be consistent with the summary used when creating `lp`.
##' @param ... ignored
##' @return an R function
##' @author Frank Harrell
##' @method ExProb blrm
##' @export
ExProb.blrm <- function(object,
                        posterior.summary = c("mean", "median", "pMedian"), ...) {
  posterior.summary <- match.arg(posterior.summary)
  ns <- num.intercepts(object)
  if (ns < 2) {
    stop("using this function only makes sense for >2 ordered response categories")
  }

  ## Get cumulative probability function used
  link <- object$link
  pfam <- rms::probabilityFamilies[[link]]
  cumprob <- eval(pfam[1])

  ylevels <- object$ylevels
  cof <- coef(object, stat = posterior.summary)
  intercepts <- cof[1:ns]

  f <- function(lp = numeric(0), lptau = numeric(0),
                y = NULL, intercepts = numeric(0),
                ylevels = numeric(0),
                interceptRef = integer(0), cppo = NULL,
                cumprob = NULL, yname = NULL, codes = NULL) {
    lp <- lp - intercepts[interceptRef]

    n <- length(lp)
    yeval <- if (length(y)) y else ylevels
    prob <- matrix(NA, nrow = n, ncol = length(yeval))
    if (length(yeval) > 1) colnames(prob) <- paste0("Prob(Y>=", yeval, ")")
    yisnum <- all.is.numeric(ylevels)
    if (length(lptau)) cppos <- cppo(ylevels[-1])

    for (i in 1:n) {
      xb <- intercepts + lp[i]
      if (length(lptau)) xb <- xb + cppos * lptau[i]
      cp <- c(1., cumprob(xb)) # was if(! length(y))...
      if (yisnum) {
        cp[yeval <= min(ylevels)] <- 1.
        cp[yeval > max(ylevels)] <- 0.
      }
      if (length(y)) {
        cp <- if (yisnum) {
          approx(ylevels, cp, xout = yeval, f = 1, method = "constant")$y
        } else {
          cp[match(yeval, ylevels)]
        }
      }
      prob[i, ] <- cp
    }
    res <- if (length(yeval) == 1) {
      drop(prob)
    } else {
      list(y = ylevels, prob = prob, yname = yname)
    }
    structure(res, class = "ExProb")
  }
  formals(f) <- list(
    lp = numeric(0), lptau = numeric(0),
    y = NULL, intercepts = intercepts,
    ylevels = ylevels,
    interceptRef = object$interceptRef,
    cppo = object$cppo, cumprob = cumprob, yname = object$yname,
    codes = numeric(0)
  ) # codes not used for ExProb
  f
}

##' Fetch Partial Proportional Odds Parameters
##'
##' Fetches matrix of posterior draws for partial proportional odds parameters (taus) for a given intercept.  Can also form a matrix containing both regular parameters and taus, or for just non-taus.  For the constrained partial proportional odds model the function returns the appropriate `cppo` function value multiplied by tau (tau being a vector in this case and not a matrix).  For a yde-fitted [borm()] object (which has no `cppo`/`pppo`/`tauInfo` fields at all), delegates to the internal `bormTauFetch()`, the analogous computation for `borm()`'s own `yde`/`ytrans`/tau mechanism.
##' @param fit an object created by [blrm()] or [borm()]
##' @param intercept integer specifying which intercept to fetch
##' @param what specifies the result to return
##' @return matrix with number of raws equal to the numnber of original draws
##' @author Frank Harrell
##' @export
tauFetch <- function(fit, intercept, what = c("tau", "nontau", "both")) {
  what <- match.arg(what)
  # Claude Sonnet 5 2026-11-27          2 lines
  # Generalized to also handle a yde-fitted borm() object -- see
  # bormTauFetch()'s own doc comment for why this needs a separate
  # (not shared) computation rather than a tweak to the code below.
  if(inherits(fit, "borm") && length(fit$qyde) && fit$qyde > 0)
    return(bormTauFetch(fit, intercept, what))
  f <- fit[c("tauInfo", "draws", "non.slopes", "cppo", "ylevels")]
  info <- f$tauInfo
  draws <- f$draws
  nd <- nrow(draws)
  cn <- colnames(draws)
  int <- intercept
  nints <- f$non.slopes
  if (int > nints) stop("intercept is too large")
  ## Keep only the intercept of interest
  cn <- c(cn[int], cn[-(1:nints)])
  nontau <- setdiff(cn, info$name)
  cppo <- f$cppo
  if (length(cppo)) { # constrained PPO model
    taunames <- info$name
    if (what != "nontau") {
      ## First intercept is for 2nd ordered distinct Y value
      ## cppo argument is on original y scale
      cppoint <- cppo(f$ylevels[int + 1])
      draws[, taunames] <- cppoint * draws[, taunames, drop = FALSE]
    }
    draws[, switch(what,
      tau = taunames,
      nontau = nontau,
      both = c(nontau, taunames)
    ),
    drop = FALSE
    ]
  } else {
    taunames <- if (int > 1) subset(info, intercept == int)$name
    ## Partial proportional odds parameters start with the 2nd intercept
    ## for the unconstrained PPO model
    ## taunames is absent if intercept=1 and unconstrained PPO
    ## Use # taus for intercept=2 in this case
    switch(what,
      tau = if (!length(taunames)) {
        matrix(0, nrow = nd, ncol = sum(info$intercept == 2))
      } else {
        draws[, taunames, drop = FALSE]
      },
      nontau = draws[, nontau, drop = FALSE],
      both = if (!length(taunames)) {
        cbind(draws[, nontau, drop = FALSE], 0)
      } else {
        draws[, c(nontau, taunames), drop = FALSE]
      }
    )
  }
}
