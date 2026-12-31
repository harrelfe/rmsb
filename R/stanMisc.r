
##' Design Matrices and Priors for a Linear Contrast Specification
##'
##' Internal helper shared by [blrm()] and [borm()] implementing the `pcontrast`/`npcontrast` mechanism: builds the design matrices for a list of user-specified predictor settings via [rms::Xcontrast()], evaluates the requested contrast expression(s) on them, QR-transforms the result into the scale the Stan code actually samples on, and assembles the corresponding Gaussian prior mean/SD vectors.
##'
##' Claude Sonnet 5 2026-11-19          entire function
##'
##' Extracted from a closure that used to live inside [blrm()] itself (capturing `ylev`/`pppo` from its enclosing scope) so that [borm()] can call the identical logic -- per this package's own standing lesson that a helper needed in more than one file must be a top-level function, not one defined inside another function's body. `ylev`/`pppo`/`clas` are passed explicitly here in place of that closure capture; behavior is otherwise unchanged. The two `d$C <- `-style side effects the original additionally performed on its caller's `d` (the Stan data list) were dropped as redundant: every caller already applies the identical assignment itself from this function's own return value.
##' @param fo a partially-built fit object (plain `list`, not yet classed) carrying enough of `Design`/`terms`/`assign`/`sformula` for [rms::Xcontrast()] to compute design matrices from
##' @param X the model design matrix contrasts are computed against (`X` for `pcontrast`, `Z` for `npcontrast`)
##' @param wqr the QR decomposition object for `X`, from [selectedQr()]
##' @param pc the user-supplied `pcontrast` or `npcontrast` list. For `npcontrast` (`main=FALSE`) on a model with a `cppo`, `pc` may include `ycut`: a single Y value applied to every named setting, or a named vector/list giving a separate Y value per named setting, used to automatically weight each setting's Z-row by `cppo(ycut)` before the contrast expression is evaluated. `ycut` is a no-op for `pcontrast` (`main=TRUE`).
##' @param main `TRUE` when building `pcontrast` (contributes to `pppo`-adjusted placeholder sizing), `FALSE` for `npcontrast`
##' @param ylev vector of distinct ordered Y values/levels
##' @param pppo number of partial-PO predictors (0 if the model has none, e.g. always for `borm()` for now)
##' @param clas class vector to assign to `fo` so [rms::Xcontrast()]/`predictrms()` dispatch correctly for the calling function's own model type
##' @return a list with `cn` (number of contrasts), `Contrast` (on the original parameter scale), `C` (QR-transformed, ready for Stan), `cmus`, `csds`
##' @author Frank Harrell
##' @noRd
docon <- function(fo, X, wqr, pc, main, ylev, pppo, clas) {
  nint <- length(ylev) - 1
  fo$coefficients <- rep(0., nint + ncol(X))
  fo$tau <- rep(0., pppo)
  fo$draws <- 1L # trick predictrms into bayes=TRUE
  fo$param <- rbind(
    mean   = rep(0., nint + ncol(X) + pppo * main),
    median = rep(0., nint + ncol(X) + pppo * main)
  )
  class(fo) <- clas
  # Claude Sonnet 5 2026-11-22          4 lines
  # fo is a stub (just enough fields for Xcontrast()'s internal
  # predict(fit, d, type='x') call to work), not a complete fit --
  # but it still inherits qyde from the real fit object if yde is
  # active, and predict.borm() dispatches on qyde>0 to its own
  # yde-aware bormPredictYde(), which assumes a COMPLETE fit object
  # (object$draws, object$zDesign, etc.) and fails on a stub
  # (confirmed directly: Xcontrast's internal predict() call error'd
  # inside bormPredictYde when docon() was used for a yde-active
  # borm() fit's own plain pcontrast). Forcing qyde=0 here makes
  # predict.borm() correctly treat this stub as the plain case and
  # delegate straight to predict.blrm(), exactly like pppo/cppo are
  # implicitly relied on to already be 0/NULL on fo for the same
  # reason -- harmless no-op for blrm's own fo, which has no $qyde.
  fo$qyde <- 0L
  weights <- pc$weights
  if (!length(weights)) weights <- "equal"
  expand <- pc$expand
  if (!length(expand)) expand <- TRUE
  cmus <- pc$mu
  csds <- pc$sd
  con <- pc$contrast
  if (!length(con)) stop("must include contrast in pcontrast")
  if (!is.expression(con)) stop("contrast must be expression()")
  ycut <- pc$ycut
  pc[c("weights", "expand", "mu", "sd", "contrast", "ycut")] <- NULL
  cnam <- names(pc)
  if (!length(cnam) || any(cnam == "")) {
    stop("predictor setting lists in pcontrast must be named")
  }

  # Claude Sonnet 5 2026-11-19          12 lines
  # ycut was documented (and accepted without error) for npcontrast as
  # the Y-cutoff(s) at which the Z*tau contrast rows are evaluated, but
  # was silently discarded here, so cppo()'s scaling always had to be
  # applied by hand by the user (per npcontrast's own doc text). Fixed
  # by applying it automatically to each named Z-row, for npcontrast
  # (main=FALSE) models that have a cppo. A single ycut applies to
  # every named setting; a NAMED ycut (one value per pc setting name)
  # lets different settings use different Y cutoffs within the same
  # contrast specification. Left a no-op for pcontrast (main=TRUE): the
  # Stan pcontrast prior multiplies C against beta alone, so a
  # cppo-weighted X row would not match beta's dimension. Backward
  # compatible: only activates when ycut is explicitly supplied, which
  # previously did nothing at all.
  cppofun <- fo$cppo
  useycut <- !main && length(ycut) > 0 && length(cppofun) > 0
  if (useycut && length(names(ycut)) && !all(cnam %in% names(ycut))) {
    stop("named ycut must give a value for every named setting in pc")
  }

  ## Compute design matrices to be used in contrasts
  XC <- Map(
    function(x, nm) {
      xc <- do.call(
        Xcontrast, # Xcontrast is in rms
        list(fo,
          a = x, weights = weights,
          expand = expand, Zmatrix = FALSE
        )
      )
      if (useycut) {
        yc <- if (length(names(ycut))) ycut[[nm]] else ycut[1]
        xc <- xc * cppofun(yc)
      }
      xc
    },
    pc, cnam
  )

  ## Over expressions in contrasts evaluate them in XC
  Contrast <- do.call(rbind, lapply(con, eval, XC))
  cn <- nrow(Contrast)
  if (!length(cmus)) cmus <- 0.
  if (!length(csds)) csds <- 100.
  if (length(cmus) == 1) cmus <- rep(cmus, length = cn)
  if (length(csds) == 1) csds <- rep(csds, length = cn)
  if (length(cmus) != cn || length(csds) != cn) {
    stop(
      "mismatch between number of contrasts (", cn,
      "), length of mu (", length(cmus),
      ") and length of sd (", length(csds), ")"
    )
  }
  Contrastt <- Contrast %*% wqr$Rinv # QR-transformed contrasts
  list(
    cn = cn, Contrast = Contrast, C = as.array(Contrastt),
    cmus = as.array(cmus), csds = as.array(csds)
  )
}

##' Print Stan Diagnostics
##'
##' Retrieves the effect samples sizes and Rhats computed after a fitting function ran `rstan`, and prepares it for printing.  If the fit was created by `stackImpute`, the diagnostics for all imputations are printed (separately).
##' @param object an object created by an `rms` package Bayesian fitting function such as [blrm()] or [stackMI()]
##' @return matrix suitable for printing
##' @examples
##' \dontrun{
##'   f <- blrm(...)
##'   stanDx(f)
##' }
##' @author Frank Harrell
##' @export
stanDx <- function(object) {
  draws    <- object$draws
  n.impute <- object$n.impute
  if(! length(n.impute)) n.impute <- 1
  d <- object$diagnostics
  if(n.impute == 1 && (length(names(d)) == 1 && names(d) == 'pars')) {
    warning('Diagnostics failed trying to summarize', d$pars)
    return(invisible())
  }
  if(n.impute > 1) cat('Diagnostics for each of', n.impute, 'imputations\n\n')
	cat('Iterations:', object$iter, 'on each of', object$chains, 'chains, with',
			nrow(draws) / n.impute, 'posterior distribution samples saved\n\n')
	cat('For each parameter, n_eff is a crude measure of effective sample size',
			'and Rhat is the potential scale reduction factor on split chains',
			'(at convergence, Rhat=1)\n', sep='\n')

g <- switch(object$backend,
            rstan = function(d, imp) {
              d[, 'n_eff']  <- round(d[, 'n_eff'])
              d[, 'Rhat']   <- round(d[, 'Rhat'], 3)
              nams          <- colnames(cbind(draws, object$omega))
              rownames(d)   <- if(n.impute == 1) nams else paste0(paste0('Imputation ', imp, ': '), nams)
              d
            },
            # Claude Opus 5.5 High 2026-12-12          1 line
            # stanliDiagnostics() stores the same structure as cmdstan
            stanli = ,
            cmdstan = function(d, imp) {
              if(n.impute > 1) cat('\nImputation', imp, '\n\n')
              cat(d$message, sep='\n')
              ds <- d$diagnostic_summary
              if(any(ds$num_divergent > 0)) cat('Divergent samples:', ds$num_divergent, '\n')
              if(any(ds$num_max_treedepth > 0)) cat('Samples exceeding maximum tree dept:', ds$num_max_treedepth, '\n')
              cat('\nEBFMI:', round(ds$ebfmi, 3), '\n\n')
              w <- as.data.frame(d$summary[, c('variable', 'rhat', 'ess_bulk', 'ess_tail')])
              print(with(w, data.frame(Parameter=variable, Rhat=round(rhat, 3),
                                      'ESS bulk'=round(ess_bulk), 'ESS tail'=round(ess_tail),
                                      check.names=FALSE)))
              invisible()
            } )

  if(n.impute == 1) return(g(d))

  if(object$backend == 'rstan') {
    D <- NULL
    for(i in 1 : n.impute) {
      dx <- d[[i]]
      D <- rbind(D, g(dx, i))
    }
    return(D)
  }
  for(i in 1 : n.impute) g(d[[i]], i)
  invisible()
}

##' Get Stan Output
##'
##' Extracts the object created by [rstan::sampling()] so that standard Stan diagnostics can be run from it.  For `backend='cmdstan'` this is a `cmdstanr` `CmdStanMCMC` object and for `backend='stanli'` a `stanli_fit` object.  To compute leave-one-out cross-validation use `loo(stanGet(fit), cores=1)` for `rstan` and `stanli` fits and `stanGet(fit)$loo(cores=1)` for `cmdstan` fits (the `loo` generic has no method for `CmdStanMCMC` objects).  `cores=1` avoids `loo()`'s forking of the R session, which can fail in some environments (see the `cores_loo` argument to [blrm()]).
##' @param object an objected created by an `rms` package Bayesian fitting function
##' @return the object created by [rstan::sampling()], `cmdstanr`, or `stanli`
##' @examples
##' \dontrun{
##'   f <- blrm(...)
##'   s <- stanGet(f)
##' }
##' @author Frank Harrell
##' @export
stanGet <- function(object) object$rstan

# Claude Opus 5.5 High 2026-12-12          entire block
# Internal helpers for backend='stanli' (top level so any fitter can use them).

## Translate a fitter's sampling.args and inits into stanli::sample_model()
## arguments.  rstan/cmdstanr names are mapped to stanli's.  With no seed,
## stanli (>= 0.36.0) draws one from R's random stream, so set.seed()
## makes fits reproducible (Claude Opus 5.5 High 2026-12-17).  inits follow
## cmdstanr's conventions: 'random' (stanli's default radius 2), a number
## (the radius; 0 starts every parameter at 0 on the unconstrained scale), a
## named list (used for every chain), a list of per-chain lists, or a
## function, called once per chain with chain_id when it takes an argument.
## Parameters left out of a list start at random, as in rstan.
stanliSampleArgs <- function(model, inits, sampling.args, chains) {
  a <- sampling.args
  if (length(a$control)) a <- c(a[names(a) != "control"], a$control)
  map <- c(adapt_delta = "delta", max_treedepth = "max_depth",
           stepsize = "step_size", cores = "parallel_chains")
  i <- names(a) %in% names(map)
  names(a)[i] <- map[names(a)[i]]
  if (is.character(inits)) {
    if (all(inits == "0")) a$init_radius <- 0
    else if (!all(inits == "random")) stop("inits must be 'random', '0', a number, a list, or a function")
  } else if (is.numeric(inits) && length(inits) == 1L) {
    a$init_radius <- inits
  } else {
    il <- if (is.function(inits)) {
      lapply(seq_len(chains), function(i)
        if (length(formals(inits))) inits(chain_id = i) else inits())
    } else if (length(names(inits))) rep(list(inits), chains) else inits
    if (length(il) != chains) stop("inits must have one list per chain")
    a$init <- do.call(rbind, lapply(il, function(v)
      stanli::unconstrain(model, v, partial = TRUE, ignore_unknown = TRUE)))
  }
  a
}

# Claude Opus 5.5 High 2026-12-17          13 lines
## Arguments for stanli::optimize_model() (jacobian = FALSE, its default):
## the start comes from inito exactly as stanliSampleArgs() handles inits,
## for one chain.  Of the arguments a fitter passes to rstan::optimizing()
## through ..., only iter and seed have stanli counterparts; others are
## ignored with a warning.
stanliOptArgs <- function(model, inito, dots) {
  a <- stanliSampleArgs(model, inito, list(), 1L)
  if (length(a[["init"]])) a[["init"]] <- a[["init"]][1, ]  # [[ ]]: $ partially matches init_radius
  ok <- names(dots) %in% c("iter", "seed")
  if (any(!ok)) warning("ignored for backend='stanli' optimization: ",
                        paste(names(dots)[!ok], collapse = ", "))
  c(a, dots[ok])
}

## Diagnostics for a stanli NUTS fit, stored with the same structure as the
## cmdstan backend's (message, diagnostic_summary, summary) so that stanDx()
## prints both alike.  E-BFMI uses cmdstanr's formula.
stanliDiagnostics <- function(g, vsum) {
  energy <- matrix(g$sampler[, , "energy__"], nrow = dim(g$sampler)[1])
  list(
    message = utils::capture.output(stanli::stanli_diagnose(g)),
    diagnostic_summary = list(
      num_divergent     = g$report$n_divergent,
      num_max_treedepth = g$report$n_max_treedepth,
      ebfmi = apply(energy, 2, function(x) (sum(diff(x)^2) / length(x)) / stats::var(x))),
    # Claude Sonnet 5 2026-12-26          1 line
    # stanli::as_draws_array no longer exists as of stanli >= 0.44.1 (see
    # borm.r's draws <- switch(backend, ...) block); use the posterior::
    # generic, which dispatches to it via S3.
    summary = as.data.frame(posterior::summarise_draws(
      posterior::subset_draws(posterior::as_draws_array(g), variable = vsum)))
  )
}

##' Extract Bayesian Summary of Coefficients
##'
##' Computes either the posterior mean (default), posterior median, posterior pseudomedian, or posterior mode of the parameters in an `rms` Bayesian regression model. The pseudomedian (`stat='pMedian'`) is the median of all pairwise averages of the posterior draws (the Hodges-Lehmann estimator), computed efficiently by [Hmisc::pMedian()] rather than by actually forming all pairs; it is highly robust to outliers in the posterior draws while being almost as efficient as the posterior mean.
##' @param object an object created by an `rms` package Bayesian fitting function
##' @param stat name of measure of posterior distribution central tendency to compute
##' @param ... ignored
##' @return a vector of intercepts and regression coefficients
##' @examples
##' \dontrun{
##'   f <- blrm(...)
##'   coef(f, stat='mode')
##' }
##' @author Frank Harrell
##' @export
coef.rmsb <- function(object, stat=c('mean', 'median', 'pMedian', 'mode'), ...) {
	stat <- match.arg(stat)
	# pmode <- function(x) {
	# 	dens <- density(x)
	# 	dens$x[which.max(dens$y)[1]]
	# }
  getParamCoef(object, stat)
}

##' Variance-Covariance Matrix
##'
##' Computes the variance-covariance matrix from the posterior draws by compute the sample covariance matrix of the draws
##' @param object an object produced by an `rms` package Bayesian fitting function
##' @param regcoef.only set to `FALSE` to also include non-regression coefficients such as shape/scale parameters
##' @param intercepts set to `'all'` to include all intercepts (the default), `'none'` to exclude them all, or a vector of integers to get selected intercepts
##' @param ... ignored
##' @return matrix
##' @examples
##' \dontrun{
##'   f <- blrm(...)
##'   v <- vcov(f)
##' }
##' @seealso [rms::vcov.rms()]
##' @author Frank Harrell
##' @export
vcov.rmsb <- function(object, regcoef.only=TRUE,
                      intercepts='all', ...) {

  ## Later will have to handle non-coefficient parameters

  if(length(intercepts) == 1 && is.character(intercepts) &&
     intercepts %nin% c('all', 'none'))
    stop('if character, intercepts must be "all" or "none"')

  draws <- object$draws

  if(! length(intercepts) ||
     (length(intercepts) == 1) && intercepts == 'all')
    return(var(draws))

  ns <- num.intercepts(object)
  p  <- ncol(draws)
  nx <- p - ns
  if(intercepts == 'none') intercepts <- integer(0)
  i <- if(nx == 0) intercepts else c(intercepts, (ns + 1) : p)
  var(draws[, i, drop=FALSE])
}

##' Basic Print for Bayesian Parameter Summary
##'
##' For a Bayesian regression fit prints the posterior mean, median, SE, highest posterior density interval, and symmetry coefficient from the posterior draws.  For a given parameter, the symmetry measure is computed using the `distSym` function.
##' @param x an object created by an `rms` Bayesian fitting function
##' @param prob HPD interval coverage probability (default is 0.95)
##' @param dec amount of rounding (digits to the right of the decimal)
##' @param intercepts set to `FALSE` to not print intercepts
##' @param pr set to `FALSE` to return an unrounded matrix and not print
##' @param ... ignored
##' @return matrix (rounded if `pr=TRUE`)
##' @examples
##' \dontrun{
##'   f <- blrm(...)
##'   print.rmsb(f)
##' }
##' @author Frank Harrell
##' @method print rmsb
##' @export
print.rmsb <- function(x, prob=0.95, dec=4, intercepts=TRUE, pr=TRUE, ...) {
  nrp   <- num.intercepts(x)
	s     <- x$draws
  param <- t(x$param)
  if (!intercepts && nrp > 0) {
    s <- s[, -(1:nrp), drop = FALSE]
    param <- param[-(1:nrp), , drop = FALSE]
  }
  rn <- rownames(param)  # read before any drop=TRUE can lose it
  means <- param[, 'mean']
  colnames(param) <- Hmisc::upFirst(colnames(param))

	se  <- sqrt(diag(var(s)))
	hpd <- apply(s, 2, HPDint, prob=prob)
  P   <- apply(s, 2, function(u) mean(u > 0))
	sym <- apply(s, 2, distSym)
	w <- cbind(param, SE=se, Lower=hpd[1,], Upper=hpd[2,], P, Symmetry=sym)
  rownames(w) <- rn
  if(! pr) return(w)
	cat(nrow(s), 'draws from the posterior distribution\n\n')
	round(w, dec)
}


##' Plot Posterior Densities and Summaries
##'
##' For an `rms` Bayesian fit object, plots posterior densities for selected parameters along with posterior mode, mean, median, and highest posterior density interval.  If the fit was produced by `stackMI` the density represents the distribution after stacking the posterior draws over imputations, and the per-imputation density is also drawn as pale curves.  If exactly two parameters are being plotted and `bivar=TRUE`, hightest bivariate posterior density contrours are plotted instead, for a variety of `prob` values including the one specified, using
##' @param x an `rms` Bayesian fit object
##' @param which names of parameters to plot, defaulting to all non-intercepts. Can instead be a vector of integers.
##' @param nrow number of rows of plots
##' @param ncol number of columns of plots
##' @param prob probability for HPD interval
##' @param bivar set to `TRUE` to plot bivariate density contours instead of univariate results (ignored if the number of parameters plotted is not exactly two)
##' @param bivarmethod passed as `method` argument to `pdensityContour`
##' @param ... passed to `pdensityContour`
##' @return `ggplot2` object
##' @author Frank Harrell
##' @export
plot.rmsb <- function(x, which=NULL, nrow=NULL, ncol=NULL, prob=0.95,
                      bivar=FALSE, bivarmethod=c('ellipse', 'kernel'), ...) {

  bivarmethod <- match.arg(bivarmethod)

  nrp      <- Hmisc::num.intercepts(x)
  draws    <- x$draws

  n.impute <- x$n.impute
  if(! length(n.impute)) n.impute <- 1

  omega <- x$omega
  est   <- x$param
  if(length(omega)) {
    draws <- cbind(draws, omega)
    # Claude Sonnet 5 2026-12-22          1 line
    # x$param can now have a pMedian row (see blrm/borm); g() must supply
    # every stat that appears in rownames(est) or the reindex below fails
    g <- function(x) c(mode=NA, mean=mean(x), median=median(x),
                        pMedian=Hmisc::pMedian(x))
    osummary <- apply(omega, 2, g)
    osummary <- osummary[rownames(est),, drop=FALSE]
    est      <- cbind(est, osummary)
    }
  nd    <- nrow(draws)
  nam   <- colnames(draws)
  if(! length(which)) which <- if(nrp == 0) nam else nam[-(1 : nrp)]
  if(! is.character(which)) which <- nam[which]
  draws <- draws[, which, drop=FALSE]

  if(length(which) == 2 && bivar) {
    g    <- pdensityContour(draws[, 1], draws[, 2], prob=prob, pl=TRUE,
                            method=bivarmethod, ...)
    cn   <- colnames(draws)
    g    <- g + xlab(cn[1]) +  ylab(cn[2])
    return(g)
    }

  hpd   <- apply(draws, 2, HPDint, prob=prob)

  draws  <- as.vector(draws)
  param  <- factor(rep(which, each=nd), which)
  imputation <- rep(rep(1 : n.impute, each = nd / n.impute), length(which))
  imputation <- paste('Imputation', imputation)

  est    <- est[, which, drop=FALSE]
  est    <- rbind(est, hpd)
  ne     <- nrow(est)
  stat   <- rownames(est)
  stat   <- ifelse(stat %in% c('Lower', 'Upper'),
                   paste(prob, 'HPDI'), stat)
  est    <- as.vector(est)
  eparam <- factor(rep(which, each=ne), which)
  stat   <- rep(stat, length(which))

  sz <- if(n.impute > 1) 0.2 else 1.4
  d  <- data.frame(param, draws,
                   imputation = if(n.impute > 1) imputation else 'Density',
                   sz         = sz)
  if(n.impute > 1) {
    d2 <- d
    d2$imputation <- 'Stacked'
    d2$sz <- 1.4
    d <- rbind(d, d2)
    implev <- c('Stacked', paste('Imputation', 1:n.impute))
    d$imputation <- factor(d$imputation, implev, implev)  # ignored ??
  }

  de <- data.frame(param=eparam, est, stat)
  # Claude Sonnet 5.6 High 2026-12-31          1 line
  # geom_density() draws a line; ggplot2 3.4.0 deprecated the `size`
  # aesthetic for line geoms in favor of `linewidth`
  g <- ggplot(d, aes(x=draws, color=imputation, linewidth=I(sz))) +
         geom_density() +
         geom_vline(data=de, aes(xintercept=est, color=stat, alpha=I(0.4))) +
         facet_wrap(~ param, scales='free', nrow=nrow, ncol=ncol) +
         guides(color=guide_legend(title='')) +
         xlab('') + ylab('')
  g
}

##' Diagnostic Trace Plots
##'
##' For an `rms` Bayesian fit object, uses by default the stored posterior draws to check convergence properties of posterior sampling.  If instead `rstan=TRUE`, calls the `rstan` `traceplot` function on the `rstan` object inside the `rmsb` object, to check properties of posterior sampling.  For `backend='cmdstan'` fits, `rstan=TRUE` instead plots the draws kept in the `cmdstanr` object, one line per chain, as `rstan::traceplot` does (that function does not accept `cmdstanr` objects); `which` then uses `cmdstan` parameter names such as `beta[1]`.  If `rstan=TRUE` and the `rstan` object has been removed and `previous=TRUE`, attempts to find an already existing plot created by a previous run of the `knitr` chunk, assuming it was the `plotno` numbered plot of the chunk.
##' @param x an `rms` Bayesian fit object
##' @param which names of parameters to plot, defaulting to all non-intercepts.  When `rstan=FALSE` these are the friendly `rms` names, otherwise they are the `rstan` parameter names.  If the model fit was run through `stackMI` for multiple imputation, the number of traces is multiplied by the number of imputations.  Set to `'ALL'` to plot all parameters.
##' @param rstan set to `TRUE` to use [rstan::traceplot()] on a (presumed) stored `rstan` object in `x`, otherwise only real iterations are plotted and parameter values are shown as points instead of lines, with chains separated
##' @param previous see details
##' @param plotno see details
##' @param rev set to `TRUE` to reverse direction for faceting chains
##' @param stripsize specifies size of chain facet label text, default is 8
##' @param ... passed to [rstan::traceplot()]
##' @return `ggplot2` object if `rstan` object was in `x`
##' @author Frank Harrell
##' @export
stanDxplot <- function(x, which=NULL, rstan=FALSE, previous=TRUE,
                       plotno=1, rev=FALSE, stripsize=8, ...) {
  if(! rstan) {
    draws <- x$draws
    if(length(which) == 1 && which == 'ALL') which <- colnames(draws)
    if(! length(which)) {
      nrp <- x$non.slopes
      which <- if(nrp > 0) colnames(draws)[-(1 : nrp)] else colnames(draws)
    }
    draws   <- cbind(draws, x$omega)
    draws   <- draws[, which, drop=FALSE]
    n.impute <- x$n.impute
    if(! length(n.impute)) n.impute <- 1
    nchains <- x$chains * n.impute
    ndraws  <- nrow(draws)
    chain   <- rep(rep(1 : nchains, each = ndraws / nchains), length(which))
    chain   <- paste('Chain', chain)
    draws   <- as.vector(draws)
    param   <- rep(which, each=ndraws)
    iter    <- rep(rep(1 : (ndraws / nchains), nchains), length(which))
    d       <- data.frame(chain, iter, param, draws)
    g <- ggplot(d, aes(x=iter, y=draws)) +
      geom_point(size=I(0.03), alpha=I(0.3)) +
      xlab('Post Burn-in Iteration') + ylab('Parameter Value') +
      theme(strip.text = element_text(size = stripsize))

    if(rev)  g <- g + facet_grid(chain ~ param, scales='free')
    else     g <- g + facet_grid(param ~ chain, scales='free_y')
    return(g)
    }

  if(! length(which)) which <- x$betas
  s <- x$rstan
  # Claude Opus 5.5 High 2026-12-12          1 line
  if(inherits(s, 'stanli_fit')) s <- stanli::as_stanfit(s)   # rstan-compatible, no compile
  # Claude Opus 5.5 2026-12-18          entire block
  # backend='cmdstan': stanGet() is a cmdstanr CmdStanMCMC object, which
  # rstan::traceplot() does not accept, and rstan::read_stan_csv() cannot
  # parse current CmdStan CSV files (which are also temporary).  The draws
  # kept in the object (still available after saveRDS/readRDS) are
  # plotted instead, one line per chain as for rstan::traceplot().
  if(inherits(s, 'CmdStanFit')) {
    a  <- unclass(s$draws(variables=which, format='draws_array'))  # iter x chain x var
    dn <- dimnames(a)
    ni <- dim(a)[1]; nch <- dim(a)[2]; nv <- dim(a)[3]
    d  <- data.frame(iter  = rep(seq_len(ni), times=nch * nv),
                     chain = factor(rep(rep(seq_len(nch), each=ni), times=nv)),
                     param = factor(rep(dn[[3]], each=ni * nch), levels=dn[[3]]),
                     value = as.vector(a))
    return(ggplot(d, aes(x=.data$iter, y=.data$value, color=.data$chain)) +
             geom_line(linewidth=0.3) +
             facet_wrap(~ .data$param, scales='free_y') +
             labs(x='Post Burn-in Iteration', y='Parameter Value', color='Chain') +
             theme(strip.text = element_text(size = stripsize)))
  }
  if(length(s)) return(rstan::traceplot(s, pars=which, ...))

  if(! previous)
    stop('fit did not have rstan information and you specified previous=FALSE')
  ## Assume that the plot was generated in a previous run before
  get   <- knitr::opts_current$get
  path  <- get('fig.path')
  cname <- get('label')
  dev   <- get('dev')
  if(! length(cname))
    stop('with no rstan component in fit and previous=TRUE you must call stanDxplot inside a knitr Rmarkdown chunk')
  file <- paste0(path, cname, '-', plotno, '.', dev)
  if(! file.exists(file))
    stop(paste('with no rstan component in fit, file', file, 'must exist when previous=TRUE'))
  knitr::include_graphics(file)
  }


##' Function Generator for Posterior Probabilities of Assertions
##'
##' From a Bayesian fit object such as that from [blrm()] generates an R function for evaluating the probability that an assertion is true.  The probability, within simulation error, is the proportion of times the assertion is true over the posterior draws.  If the assertion does not evaluate to a logical or 0/1 quantity, it is taken as a continuous derived parameter and the vector of draws for that parameter is returned and can be passed to the `PostF` plot method.  `PostF` can also be used on objects created by `contrast.rms`
##' @param fit a Bayesian fit or `contrast.rms` object
##' @param name specifies whether assertions will refer to shortened parameter names (the default) or original names.  Shorted names are of the form `a1, ..., ak` where `k` is the number of intercepts in the model, and `b1, ..., bp` where `p` is the number of non-intercepts.  When using original names that are not legal R variable names, you must enclose them in backticks.  For `contrast` objects, `name` is ignored and you must use contrast names.  The `cnames` argument to `contrast.rms` is handy for assigning your own names.
##' @param pr set to `TRUE` to have a table of short names and original names printed when `name='short'`.  For `contrasts` the contrast names are printed if `pr=TRUE`.
##' @return an R function
##' @examples
##' \dontrun{
##'   f <- blrm(y ~ age + sex)
##'   P <- PostF(f)
##'   P(b2 > 0)     # Model is a1 + b1*age + b2*(sex == 'male')
##'   P(b1 < 0 & b2 > 0)   # Post prob of a compound assertion
##'   # To compute probabilities using original parameter names:
##'   P <- PostF(f, name='orig')
##'   P(age < 0)    # Post prob of negative age effect
##'   P(`sex=male` > 0)
##'   f <- blrm(y ~ sex + pol(age, 2))
##'   P <- PostF(f)
##'   # Compute and plot posterior density of the vertex of the
##'   # quadratic age effect
##'   plot(P(-b2 / (2 * b3)))
##'
##'   # The following would be useful in age and sex interacted
##'   k <- contrast(f, list(age=c(30, 50), sex='male'),
##'                    list(age=c(30, 50), sex='female'),
##'                 cnames=c('age 30 M-F', 'age 50 M-F'))
##'   P <- PostF(k)
##'   P(`age 30 M-F` > 0 & `age 50 M-F` > 0)
##' ##' }
##' @author Frank Harrell
##' @export
PostF <- function(fit, name=c('short', 'orig'), pr=FALSE) {
  name       <- match.arg(name)
  alphas     <- fit$alphas
  betas      <- fit$betas
  draws      <- fit$draws
  # See if fit is really an object created by contrast.rms
  iscon      <- length(fit$cdraws) > 0
  if(iscon) draws <- fit$cdraws
  if(iscon && pr) cat('Contrast names:', paste(colnames(draws), collapse=', '),
                      '\n')

  orig.names <- colnames(draws)
  if(! iscon && (name == 'short')) {
    nrp <- num.intercepts(fit)
    rp  <- length(orig.names) - nrp
    nam <- c(if(nrp > 0) paste0('a', 1 : nrp),
             paste0('b', 1 : rp))
    if(pr) {
      w <- cbind('Original Name' = orig.names,
                 'Short Name'    = nam)
      rownames(w) <- rep('', nrow(w))
      print(w, quote=FALSE)
      }
    colnames(draws) <- nam
    }
  f <- function(assert, label, draws) {
    if(! length(label)) label <- as.character(sys.call()[2])
    w <- eval(substitute(assert), draws)
    if(length(unique(w)) < 3) return(mean(w))
    structure(w, class='PostF', label=label)
    }

  # Convert draws to data frame so eval() will work
  formals(f) <- list(assert=NULL, label=NULL, draws=as.data.frame(draws))
  f
}

##' Plot Posterior Density of `PostF`
##'
##' Computes highest posterior density and posterior mean and median as vertical lines, and plots these on the density function.  You can transform the posterior draws while plotting.
##' @param x result of running a function created by `PostF`
##' @param ... other results created by such functions
##' @param cint interval probability
##' @param label x-axis label if not the expression originally evaluated.  When more than one result is plotted, `label` is a vector of character strings, one for each result.
##' @param type when plotting more than one result specifies whether to make one plot distinguishing results by line type, or whether to make separate panels
##' @param ltitle used of `type='linetype'` to specify name of legend for the line types
##' @return `ggplot2` object
##' @author Frank Harrell
##' @export
plot.PostF <- function(x, ..., cint=0.95, label=NULL,
                       type=c('linetype', 'facet'), ltitle='') {
  clab  <- paste(cint, 'HPD\nInterval')
  type  <- match.arg(type)
  d <- list(...)
  if(! length(d)) {
    if(! length(label)) label <- attr(x, 'label')
    x     <- as.vector(x)
    hpd   <- HPDint(x, cint)
    de    <- data.frame(est=c(mean(x), median(x), hpd),
                        stat=c('Mean', 'Median', rep(clab, 2)))
    g <- ggplot(mapping=aes(x=x)) + geom_density() +
      geom_vline(data=de, aes(xintercept=est, color=stat, alpha=I(0.4))) +
      guides(color=guide_legend(title='')) +
      xlab(label) + ylab('')
    return(g)
  }

  d <- c(list(x), d)
  if(! length(label)) label <- sapply(d, function(x) attr(x, 'label'))
  if(length(label) != length(d)) stop('label has incorrect length')
  parm <- rep(label, sapply(d, length))
  X    <- unlist(d)
  de   <- NULL
  for(i in 1 : length(d)) {
    x   <- as.vector(d[[i]])
    hpd <- HPDint(x, cint)
    w   <- data.frame(est=c(mean(x), median(x), hpd),
                      stat=c('Mean', 'Median', rep(clab, 2)),
                      parm=label[i])
    de  <- rbind(de, w)
  }
  switch(type,
         linetype = {
           ggplot(mapping=aes(x=X, linetype=parm)) + geom_density() +
             geom_vline(data=de, aes(xintercept=est, color=stat, alpha=I(0.4),
                                     linetype=parm)) +
             guides(color=guide_legend(title=''),
                    linetype=guide_legend(title=ltitle)) +
             xlab('') + ylab('')
         },
         facet = {
           w <- data.frame(X, parm)
           ggplot(w, mapping=aes(x=X)) + geom_density() + facet_wrap(~ parm) +
             geom_vline(data=de, aes(xintercept=est, color=stat, alpha=I(0.4))) +
             guides(color=guide_legend(title='')) +
             xlab('') + ylab('')
           })
}


##' Get a Bayesian Parameter Vector Summary
##'
##' Retrieves posterior mean, median, pseudomedian, or mode (if available). The pseudomedian (`posterior.summary='pMedian'`) is the median of all pairwise averages of the posterior draws (the Hodges-Lehmann estimator), computed efficiently by [Hmisc::pMedian()] rather than by actually forming all pairs; it is highly robust to outliers in the posterior draws while being almost as efficient as the posterior mean.
##' @param fit a Bayesian model fit from `rmsb`
##' @param posterior.summary which summary statistic (Bayesian point estimate) to fetch
##' @param what specifies which coefficients to include.  Default is all.  Specify `what="betas"` to include only intercepts and betas if the model has partial proportional odds ([blrm()]'s `pppo`) or Y-dependent predictor effects ([borm()]'s `yde`/`ytrans`) parameters (i.e., exclude the tau parameters).  Specify `what="taus"` to include only the tau parameters.
##' @return vector of regression coefficients
##' @author Frank Harrell
##' @md
##' @export
getParamCoef <- function(fit, posterior.summary=c('mean', 'median', 'pMedian', 'mode'),
                         what=c('both', 'betas', 'taus')) {
  posterior.summary <- match.arg(posterior.summary)
  what              <- match.arg(what)
  param <- fit$param
  if(what == 'both') i <- TRUE
  else {
    # Claude Sonnet 5 2026-11-27          entire block
    # Generalized to also handle a yde-fitted borm() object, whose
    # non-PO/Y-dependent-effect parameter count is qyde*myde (tau's
    # flattened dimensions), not blrm()'s own pppo field -- borm() has
    # no pppo at all. myde is never stored on a borm() fit (matches
    # rms::orm()'s own convention of always recomputing it), so it is
    # rebuilt here the same way bormPredictYde()/bormStats() already
    # do: evaluate ytrans (already a function on a file= cache hit,
    # otherwise deparsed text) on yunique, wrapping a plain-vector
    # result into a one-column matrix. Confirmed directly that
    # fit$param's own columns follow the same [intercepts, betas, taus]
    # layout for both model types (both are built the identical way,
    # rbind(mean=colMeans(draws), ...), from draws <- cbind(alphas,
    # betas, taus)), so the existing p-ntau/ntau+1 arithmetic below
    # needed no change once ntau itself is computed correctly for
    # either type.
    ntau <- if(inherits(fit, 'borm') && length(fit$qyde) && fit$qyde > 0) {
      ytrans <- bormYtrans(fit)
      ytransmat <- ytrans(fit$yunique)
      # Claude Opus 5.5 2026-12-13          1 line
      oldClass(ytransmat) <- NULL   # e.g. pol()'s class 'rms' keeps [ from dropping dims
      if(! is.matrix(ytransmat)) ytransmat <- matrix(ytransmat, ncol=1)
      fit$qyde * ncol(ytransmat)
    } else {
      pppo <- fit$pppo
      if(! length(pppo)) 0 else pppo
    }
    if(ntau == 0 && what == 'taus')
      stop('taus requested but this model has no tau (partial proportional ',
           'odds / Y-dependent-effect) parameters')
    p <- ncol(param)
    i <- switch(what,
                betas = 1 : (p - ntau),
                taus  = (p - ntau + 1) : p)
    }
  # Claude Sonnet 5 2026-12-22          2 lines
  # Generalized from a 'mode'-only check so the identical guard also
  # covers 'pMedian' on a fit made with an older rmsb version (mode is
  # conditionally absent depending on method=; pMedian is unconditionally
  # computed going forward but absent on any pre-existing fit object).
  if(posterior.summary %nin% c('mean', 'median') && posterior.summary %nin% rownames(param))
    stop('posterior ', posterior.summary, ' not included in model fit',
         if(posterior.summary == 'pMedian') ' (fit made with an older rmsb version -- refit to get it)' else '')
  # Claude Sonnet 5 2026-11-27
  # drop=FALSE + a separate names() assignment, not the bare
  # param[posterior.summary, i] this used to end with: a plain single-
  # row/single-column matrix subscript silently drops names in base R
  # once BOTH dimensions collapse to length 1 (confirmed directly:
  # m["mean","b"] has no name, m["mean",c("b","c")] does) -- a borm()
  # fit with a single yde predictor and a single-column ytrans
  # (qyde=myde=1, the common case) has exactly one tau parameter, so
  # what='taus' silently lost its name there; this is a general,
  # pre-existing R indexing gotcha, not specific to borm, but this
  # generalization is what exposed it.
  r  <- param[posterior.summary, i, drop=FALSE]
  cn <- colnames(r)
  r  <- as.vector(r)
  names(r) <- cn
  r
}


##' Compare Bayesian Model Fits
##'
##' Uses [loo::loo_model_weights()] to compare a series of models such as those created with [blrm()]
##' @param ... a series of model fits
##' @param method see [loo::loo_model_weights()]
##' @param r_eff_list see [loo::loo_model_weights()]
##' @return a [loo::loo_model_weights()] object
##' @author Frank Harrell
##' @export
compareBmods <- function(..., method='stacking', r_eff_list=NULL) {
  fits <- list(...)
  lo   <- lapply(fits, function(x) x$loo)
  loo::loo_model_weights(lo, method=method, r_eff_list=r_eff_list)
  }

##' Highest Posterior Density Interval
##'
##' Adapts code from [coda::HPDinterval()] to compute a highest posterior density interval from posterior samples for a single parameter.  Quoting from the `coda` help file, for each parameter the interval is constructed from the empirical cdf of the sample as the shortest interval  for  which  the  difference  in  the  ecdf  values  of  the  endpoints  is  the  nominal  probability.  Assuming that the distribution is not severely multimodal, this is the HPD interval.
##' @param x a vector of posterior draws
##' @param prob desired probability coverage
##' @return a 2-vector with elements `Lower` and `Upper`
##' @author Douglas Bates and Frank Harrell
##' @export
HPDint <- function(x, prob = 0.95) {
  x     <- sort(x)    # also drops NAs
  if(! length(x)) return(c(Lower = NA_real_, Upper = NA_real_))
  nsamp <- length(x)
  gap   <- max(1, min(nsamp - 1, round(nsamp * prob)))
  init  <- 1:(nsamp - gap)
  inds  <- which.min(x[init + gap] - x[init])
  c(Lower =  x[inds], Upper = x[inds + gap])
}

##' Distribution Symmetry Measure
##'
##' From a sample from a distribution computes a symmetry measure.  By default it is the gap between the mean and the 0.95 quantile divided by the gap between the 0.05 quantile and the mean.
##' @param x a numeric vector representing a sample from a continuous distribution
##' @param prob quantile interval coverage
##' @param na.rm set to `TRUE` to remove `NA`s before proceeding.
##' @return a scalar with a value of 1.0 indicating symmetry
##' @author Frank Harrell
##' @export
distSym <- function(x, prob=0.9, na.rm=FALSE) {
  if(na.rm) x <- x[! is.na(x)]
  a <- (1. - prob) / 2.
  w <- quantile(x, probs=c(a / 2., 1. - a / 2.))
  xbar <- mean(x)
  (w[2] - xbar) / (xbar - w[1])
}

##' Bivariate Posterior Contour
##'
##' Computes coordinates of a highest density contour containing a given probability volume given a sample from a continuous bivariate distribution, and optionally plots.  The default method assumes an elliptical shape, but one can optionally use a kernel density estimator.
##' Code adapted from `embbook::HPDregionplot`.  See <https://www.sumsar.net/blog/2014/11/how-to-summarize-a-2d-posterior-using-a-highest-density-ellipse/>.
##' @param x a numeric vector
##' @param y a numeric vector the same length of x
##' @param prob main probability coverage (the only one for `method='ellipse'`)
##' @param otherprob vector of other probability coverages for `method='kernel'`
##' @param method defaults to `'ellipse'`, can be set to `'kernel'`
##' @param h vector of bandwidths for x and y.  See [MASS::kde2d()].
##' @param n number of grid points in each direction, defaulting to normal reference bandwidth (see `bandwidth.nrd`).
##' @param pl set to `TRUE` to plot contours
##' @return a 2-column matrix with x and y coordinates unless `pl=TRUE` in which case a `ggplot2` graphic is returned
##' @author Ben Bolker and Frank Harrell
##' @export
pdensityContour <-
  function(x, y, method=c('ellipse', 'kernel'),
           prob=0.95, otherprob=c(0.01, 0.1, 0.25, 0.5, 0.75, 0.9),
           h=c(1.3 * MASS::bandwidth.nrd(x),
               1.3 * MASS::bandwidth.nrd(y)),
           n=70, pl=FALSE) {

method <- match.arg(method)

rho    <- cor(x, y, method='spearman')
rholab <- bquote(paste('Spearman ', rho == .(round(rho, 2))))

if(rho > 0.999) {
  r    <- range(x)
  xout <- seq(r[1], r[2], length=150)
  lo   <- lowess(x, y)
  d    <- as.data.frame(approx(lo, xout=xout))
  if(pl) {
    g <- ggplot(d, aes(x=x, y=y)) + geom_line() + labs(caption=rholab)
    return(g)
  }
  return(d)
}

if(method == 'ellipse') {
  xy <- cbind(x, y)
  f <- MASS::cov.mve(xy, quantile.used=round(nrow(xy) * prob))
  points_in_ellipse <- xy[f$best, ]
  boundary <- predict(cluster::ellipsoidhull(points_in_ellipse))
  d <- data.frame(x=boundary[, 1], y=boundary[, 2])
  if(pl) {

    g <- ggplot(d, aes(x=x, y=y)) + geom_path() + labs(caption=rholab)
    return(g)
  }
  return(d)
}

  prob <- unique(sort(c(prob, otherprob)))

  f <- MASS::kde2d(x, y, n=n, h=h)
  x <- f$x
  y <- f$y
  z <- f$z

  dx <- diff(x[1:2])
  dy <- diff(y[1:2])
  sz <- sort(z)
  c1 <- cumsum(sz) * dx * dy
  ## trying to find level containing prob of volume ...
  levels <- sapply(prob, function(p) approx(c1, sz, xout = 1. - p, rule=2)$y)
  X <- Y <- Prob <- NULL
  for(i in 1 : length(prob)) {
    w <- contourLines(x, y, z, levels=levels[i])
    X <- c(X, w[[1]]$x)
    Y <- c(Y, w[[1]]$y)
    Prob <- c(Prob, rep(prob[i], length(w[[1]]$x)))
  }
    d <- data.frame(x=X, y=Y, Probability = factor(Prob))
  if(pl)
    ggplot(d, aes(x=x, y=y, col=Probability)) + geom_path() +
      scale_color_brewer(direction = -1) + labs(caption=rholab)
  else d
  }
utils::globalVariables('Probability')     # why in the world needed?

##' QR Decomposition Preserving Selected Columns
##'
##' Runs a matrix through the QR decomposition and returns the transformed matrix and the forward and inverse transforming matrices `R, Rinv`.  If columns of the input matrix `X` are centered the QR transformed matrix will be orthogonal.  This is helpful in understanding the transformation and in scaling prior distributions on the transformed scale.  `not` can be specified to keep selected columns as-is.  `cornerQr` leaves the last column of `X` alone (possibly after centering).  When `not` is specified, the square transforming matrices have appropriate identity submatrices inserted so that recreation of original `X` is automatic.
##' @param X a numeric matrix
##' @param not an integer vector specifying which columns of `X` are to be kept with their original values
##' @param corner set to `FALSE` to not treat the last column specially.  You may not specify both `not` and `corner`.
##' @param center set to `FALSE` to not center columns of `X` first
##' @return list with elements `X, R, Rinv, xbar` where `xbar` is the vector of means (vector of zeros if `center=FALSE`)
##' @examples
##'   x <- 1 : 10
##'   X <- cbind(x, x^2)
##'   w <- selectedQr(X)
##'   w
##'   with(w, X %*% R)  # = scale(X, center=TRUE, scale=FALSE)
##'   Xqr <- w$X
##'   plot(X[, 1], Xqr[, 1])
##'   plot(X[, 1], Xqr[, 2])
##'   cov(X)
##'   cov(Xqr)
##'   X <- cbind(x, x^3, x^4, x^2)
##'   w <- selectedQr(X, not=2:3)
##'   with(w, X %*% R)
##' @author Ben Goodrich and Frank Harrell
##' @export
selectedQr <- function(X, not=NULL, corner=FALSE, center=TRUE) {
  if(center) {
    X    <- scale(X, center=TRUE, scale=FALSE)
    xbar <- as.vector(attr(X, 'scaled:center'))
  } else xbar <- rep(0., ncol(X))

  if(length(not)) {
    if(corner) stop('may not specify both not and corner=TRUE')
    p <- ncol(X)
    # Handle the case where no variables are orthogonalized
    if(length(not) == p)
      return(list(X=X, R=diag(p), Rinv=diag(p), xbar=xbar))
    Xo <- X
    X  <- Xo[, -not, drop=FALSE]
    }
  p     <- ncol(X)
  QR    <- qr(X)
  Q     <- qr.Q(QR)
  R     <- qr.R(QR)
  sgns  <- sign(diag(R))
  X     <- sweep(Q, MARGIN = 2, STATS = sgns, FUN = `*`)
  R_ast <- sweep(R, MARGIN = 1, STATS = sgns, FUN = `*`)
  cornr <- if(corner) R_ast[p, p] else 1.
  R_ast_inverse <- backsolve(R_ast, diag(p))
  X <- X * cornr
  R_ast <- R_ast / cornr
  R_ast_inverse <- R_ast_inverse * cornr

  if(length(not)) {
    Xo[, -not]       <- X
    R <- Rinv        <- diag(p + length(not))
    R[-not,    -not] <- R_ast
    Rinv[-not, -not] <- R_ast_inverse
    return(list(X=Xo, R=R, Rinv=Rinv, xbar=xbar))
    }
  list(X = X, R = R_ast, Rinv = R_ast_inverse, xbar=xbar)
}


utils::globalVariables('est')    # why is this possibly needed?
