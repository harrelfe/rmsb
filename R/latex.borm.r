##' Typeset a borm Fit in Mathematical Notation
##'
##' Renders the model fitted by [borm()] in LaTeX, html or Typst
##' notation (according to `options(prType=)`) using the `latex` method
##' for [rms::orm()] fits,
##' after replacing the posterior draws with point estimates of all the
##' parameters: intercepts, regression coefficients, and, for a fit with
##' Y-dependent effects (`yde`/`ytrans`), the `tau` parameters.  The point
##' estimates are the posterior means, medians, pseudomedians or modes as
##' chosen by `posterior.summary`, the same way `summary()` does for an
##' `rmsb` fit.  The pseudomedian (`posterior.summary='pMedian'`) is the
##' Hodges-Lehmann estimator -- the median of all pairwise averages of the
##' posterior draws, computed efficiently by [Hmisc::pMedian()] rather
##' than by forming all pairs -- which is highly robust to outlying draws
##' while being almost as efficient as the mean.
##' For a fit with random intercepts the random-intercept SD (or, with
##' `mix_re`, `sigma1` and `sigma2`) is summarized the same way, except
##' that the posterior median is used for it when
##' `posterior.summary='mode'`.
##' @param object a fit from [borm()]
##' @param posterior.summary `'mean'` (the default), `'median'`,
##'   `'pMedian'` or `'mode'`.  `'mode'` is available only when the fit was run with
##'   the posterior mode computed (see [borm()]).
##' @param ... other arguments passed to [rms::latex.orm()], such as
##'   `file`, `digits`, `intercepts`, `tau`, `gtex` and `ytrans_table`
##' @return the result of [rms::latex.orm()]
##' @seealso [rms::latex.orm()], [coef.rmsb()], [borm()]
##' @examples
##' \dontrun{
##'   f <- borm(y ~ rcs(x, 4), ~ x, ytrans=function(y) y)
##'   latex(f)
##'   latex(f, posterior.summary='median', file='')
##' }
##' @author Frank Harrell
##' @method latex borm
##' @export
latex.borm <- function(object, posterior.summary=c('mean', 'median', 'pMedian', 'mode'),
                       ...) {
  # Claude Opus 5.5 2026-12-13          entire function
  posterior.summary <- match.arg(posterior.summary)
  f <- object
  # Point estimates of intercepts, betas and taus, in the same order
  # orm() uses: intercepts, betas, then tau column by column of ytrans
  f$coefficients <- coef(object, stat=posterior.summary)

  qyde <- f$qyde
  if(length(qyde) && qyde > 0) {
    # orm() stores ytrans(yunique) as ytransmat; borm() does not
    ytrans    <- bormYtrans(object)
    ytransmat <- ytrans(f$yunique)
    oldClass(ytransmat) <- NULL
    if(! is.matrix(ytransmat)) ytransmat <- matrix(ytransmat, ncol=1)
    f$ytrans    <- ytrans
    f$ytransmat <- ytransmat
    if(identical(object$call$ytrans, 'all')) f$ytrans.type <- 'all'
  }

  # Random intercepts: latex.orm uses sigma (or sigma1, sigma2 for mix_re)
  ci <- f$clusterInfo
  if(length(ci) && length(f$omega)) {
    om  <- f$omega
    # Claude Sonnet 5 2026-12-22          1 line
    # pMedian: Hodges-Lehmann pseudomedian via Hmisc::pMedian; 'mode'
    # still falls back to the ordinary median for this quantity, unchanged.
    sfn <- if(posterior.summary == 'mean') mean else
      if(posterior.summary == 'pMedian') Hmisc::pMedian else median
    if('sigma1' %in% colnames(om)) {
      f$sigma1 <- sfn(om[, 'sigma1'])
      f$sigma2 <- sfn(om[, 'sigma2'])
    }
    else f$sigma <- sfn(om[, 'sigmag'])
  }

  # Dispatches to rms's registered latex.orm method
  class(f) <- c('orm', 'rms')
  latex(f, ...)
}
