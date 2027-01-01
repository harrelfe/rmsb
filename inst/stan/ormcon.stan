// For the future rmsb::borm() (Bayesian analog of rms::orm()): general-
// link-family ordinal regression with a Dirichlet prior on the
// intercepts (as in lrmconppo.stan) and the precomputed ia/ia2/sgn
// intercept-subscripting method from rms::ormIdx() (see lrmconppo.stan
// for the full rationale: it removes all censoring-type conditionals
// from the Stan code). This file generalizes that approach three ways:
//
// Claude Sonnet 5 2026-11-17          entire file
//
// 1. All 5 cumulative-probability link families rms::orm() supports
//    (logistic, probit, loglog, cloglog, cauchit) are implemented,
//    encoded as integer link = 1..5 in data. link is fixed for an
//    entire fit (one borm() call always uses one family), so checking
//    it inside the per-observation (1:N) loop would re-evaluate the
//    same branch N times for nothing. Instead there is one
//    pw_log_lik_<family> function per family, each with an identical
//    loop that never branches on link at all, and a single dispatcher
//    function that branches on link exactly once (per log_prob
//    evaluation, not per observation) to pick which of the 5 to call.
// 2. pw_log_lik takes the linear predictor lp = X*beta (computed once,
//    vectorized, in transformed parameters) instead of X and beta
//    directly. X*beta as a single matrix-vector product is computed
//    far more efficiently by Stan's autodiff than the N separate
//    row_vector dot products a per-observation X[n]*beta would need
//    (one small autodiff expression per observation vs. one large,
//    well-vectorized one) -- the same reasoning as point 1, applied to
//    a different loop-invariant-structure cost.
//
// Claude Sonnet 5 2026-11-21          entire paragraph
// yde (borm()'s `yde`/`ytrans` arguments): Z (CENTERED, QR-
// orthogonalized in R, like X) is the yde design matrix, q its number
// of columns; ytransmat is ytrans(ylev) -- one row per Y LEVEL (k
// rows, auto-centered/scaled in R), m columns. tau (a q x m parameter
// matrix) combines them: ZT = Z*tau (computed once, vectorized, in
// transformed parameters -- MUST be inside Stan, not R, since it
// combines a parameter with data, same reasoning as lp = X*beta
// above), then ydeterm1/ydeterm2 gather the Y-LEVEL-specific row of
// ytransmat for each observation's ia/ia2 alpha index (a +1 shift from
// alpha-index to Y-level-index, exactly like blrm's
// pposcore[ia+1]/pposcore[ia2+1]) and dot it against that
// observation's ZT row (rows_dot_product, confirmed to compile and
// give numerically correct results via a standalone test harness
// before relying on it here). m=1 with Z containing a single yde
// predictor and ytrans a single score function reduces exactly to
// blrm's own cppo/pposcore mechanism (tau becomes a q x 1 matrix, i.e.
// a vector, multiplying a single Y-level-indexed scalar). q=0 and m=0
// together (yde absent) make Z, ytransmat, and tau all zero-sized;
// confirmed via a standalone test harness that this compiles and gives
// an identically-zero contribution, not an error -- borm() always
// supplies q=0, m=0 when yde is not given. ydeterm1/ydeterm2 are added
// into e1/e2_raw inside each pw_log_lik_* function BEFORE the existing
// has2/sign-selection dummy-pair substitution (see below), so the
// 0 .* non-finite = NaN protection already built for those hazards
// covers the new term for free -- no separate protection needed.
// 3. rms::orm.rfit()'s dual-sigma mix_re extension to the random
//    intercept -- gamma_ij = [sigma1*(1-mre_ij) + sigma2*mre_ij] * v_i,
//    sigma1 constrained positive, sigma2 free -- is implemented
//    alongside the ordinary single-sigma cluster/gamma mechanism blrm
//    already uses (reused here via the same gamma_raw/cluster
//    machinery), selected by the use_mre data flag. mre is fixed, user-
//    supplied data, exactly as in orm.fit's own mre argument -- never
//    estimated. As in points 1-2, the per-observation random-effect
//    contribution (gamma_eta) is computed once, vectorized, in
//    transformed parameters -- via vector[Nc] gamma_raw gathered by
//    cluster into a vector[N], a single elementwise multiply -- so
//    pw_log_lik's own loops branch on neither link nor use_mre.
//
// The only genuinely per-observation conditions left in the inner
// loops are ia2[n] > 0 (two-component vs. one-component likelihood)
// and the sign of sgn[n] -- both are data-dependent per observation
// (censoring legitimately differs row to row) and cannot be hoisted.
//
// Claude Sonnet 5 2026-11-17          entire paragraph
// logistic, loglog, and cloglog don't even need that per-observation
// loop: their log-CDF/CCDF forms above are built entirely from Stan's
// elementwise-vectorized math functions (log_inv_logit, log1m_exp,
// exp, log_inv_logit_diff) rather than its summing distribution
// functions (_lcdf/_lccdf sum a vector argument to a single real, by
// Stan convention -- confirmed directly: std_normal_lcdf(vector)
// compiles only as a scalar return). So for those three families
// pw_log_lik_* is a handful of vector expressions with no loop and no
// per-observation branch at all, selecting between the one- and two-
// component formula via a 0/1 indicator vector (has2) and arithmetic
// blending instead -- Stan has no elementwise ternary on a vector
// condition (confirmed directly: stanc rejects it, requiring a scalar
// int). The intercept index (ia2_safe) is NOT enough by itself to
// make the unused branch safe: the VALUES fed to the two-component
// formula on an unused (has2 == 0) row must themselves be a FIXED
// dummy pair, not one derived from the real e1 (even one that merely
// satisfies e1 > e2) -- see pw_log_lik_logistic's own comment, which
// has the full account of why (0 .* non-finite = NaN in IEEE
// arithmetic, and a value derived from e1 can turn out non-finite in
// more than one way, including ways that are not at all extreme for
// a fast-saturating family like cloglog). loglog/cloglog have a
// second, distinct instance of the same hazard, in their own
// CDF-vs-CCDF selection by sgn rather than in has2 -- see
// pw_log_lik_loglog's own comment for that one.
// probit and cauchit are NOT vectorized this way: their
// numerically-stable forms are std_normal_lcdf/cauchy_lcdf, which
// only exist in the summing form, so there is no accuracy-preserving
// way to get a per-element vector from them directly; the available
// elementwise alternative (log(Phi(x)) / log(0.5+atan(x)/pi)) would
// reintroduce the same kind of tail cancellation std_normal_lcdf/
// cauchy_lcdf exist to avoid, unmeasured here, so they keep the
// scalar per-observation loop instead of trading accuracy for speed.
//
// No ppo/cppo Stan code is included: borm's yde (above) plays that
// role instead. pcontrast is supported (C/cmus/csds below, identical
// mechanism to blrm's own); tau's optional default prior is a single
// scalar-SD normal(0, tausd) on every entry, used only when tauprior == 1.
// With tauprior == 0 (R: tausd=Inf, the default, or npcontrast given)
// there is no default prior on tau, as for blrm's own constrained-PPO
// tau, and npcontrast is the only source of priors on tau.

functions {
  // ---- per-family stable log CDF / log complementary CDF ----
  // Reuses Stan's own built-in, already log-scale-stable CDF functions
  // wherever one exists. logistic, probit, and cauchit are symmetric
  // about 0 (1-F(x) = F(-x)), so no separate complementary-CDF
  // function is needed for them -- log CCDF is just log CDF of -x.
  // loglog and cloglog are NOT symmetric (they are reflections of EACH
  // OTHER, not of themselves: 1-F_loglog(x) = F_cloglog(-x)), so their
  // complementary forms are written out explicitly; both of these, and
  // both of their ordinary CDFs, are exact closed forms (one exp()
  // each, or one log1m_exp() of an already-negative argument), so no
  // cancellation is possible in any of the four.
  //
  // Claude Sonnet 5 2026-11-18          entire comment
  // A third, more severe hazard, found auditing this file and
  // confirmed directly with a minimal reproduction: unlike
  // log_inv_logit/std_normal_lcdf/cauchy_lcdf (Stan built-ins, which
  // never call exp() on an argument large enough to overflow -- the
  // same design std_normal_lcdf/cauchy_lcdf use for probit/cauchit's
  // OWN tail stability), loglog/cloglog's exact closed forms call
  // exp() directly and unconditionally. exp()'s argument overflows
  // (becomes +Inf, not NaN) past about 709.78 in double precision; the
  // FORWARD value this produces is still a correct, finite-looking
  // result after log1m_exp() or the unary minus (confirmed directly:
  // logCDF_cloglog(1000) correctly evaluates to 0, logCCDF_cloglog(1000)
  // correctly evaluates to -Inf, neither one a crash on its own). But
  // Stan's REVERSE-MODE AUTODIFF through that overflowed exp() node is
  // not merely inaccurate here -- it SEGFAULTS: confirmed directly with
  // a 4-line standalone model (just `target += -exp(400*beta)`,
  // optimizing() from beta=400) reproducibly crashing with a bus error/
  // segfault, a fatal, uncatchable OS signal exactly like the
  // Matrix::solve native crash documented in CLAUDE.md's rms lessons,
  // and confirmed the identical minimal model does NOT crash once the
  // argument to exp() is capped below the overflow threshold. The same
  // reproduction confirmed the mirror-image hazard in logCDF_loglog's
  // own exp(-x) call. Fixed by capping the argument actually passed to
  // exp() at 700 (comfortably below the ~709.78 overflow point, with
  // no effect on any non-pathological input: a log-probability that
  // has already saturated to -1e300-or-beyond-magnitude is
  // indistinguishable from true -Inf for any purpose Stan or borm make
  // of it) -- NOT by changing what these functions are mathematically
  // intended to compute, only by keeping the one risky intermediate
  // operation inside exp()'s safe range, the same principle Stan's own
  // log1p_exp/log1m_exp already apply to avoid this exact failure mode.
  real logCDF_logistic (real x) { return log_inv_logit(x); }
  real logCCDF_logistic(real x) { return log_inv_logit(-x); }
  real logCDF_probit   (real x) { return std_normal_lcdf(x); }
  real logCCDF_probit  (real x) { return std_normal_lcdf(-x); }
  real logCDF_cauchit  (real x) { return cauchy_lcdf(x | 0, 1); }
  real logCCDF_cauchit (real x) { return cauchy_lcdf(-x | 0, 1); }
  real logCDF_loglog   (real x) { return -exp(fmin(-x, 700.)); }
  real logCCDF_loglog  (real x) { return log1m_exp(-exp(fmin(-x, 700.))); }
  real logCDF_cloglog  (real x) { return log1m_exp(-exp(fmin(x, 700.))); }
  real logCCDF_cloglog (real x) { return -exp(fmin(x, 700.)); }
  // Claude Sonnet 5 2026-11-17          4 lines
  // Vector overloads (same formulas, built entirely from elementwise-
  // vectorized primitives) so pw_log_lik_loglog/cloglog below can be
  // fully vectorized -- see the file header note on why this isn't
  // done for probit/cauchit.
  vector logCDF_loglog   (vector x) { return -exp(fmin(-x, 700.)); }
  vector logCCDF_loglog  (vector x) { return log1m_exp(-exp(fmin(-x, 700.))); }
  vector logCDF_cloglog  (vector x) { return log1m_exp(-exp(fmin(x, 700.))); }
  vector logCCDF_cloglog (vector x) { return -exp(fmin(x, 700.)); }

  // Claude Sonnet 5.6 High 2026-12-28          22 lines
  // log F, log(1 - F) and log density of each link: 1=logistic 2=probit 3=loglog 4=cloglog 5=cauchit
  real logF_link(int link, real x) {
    if (link == 1) return logCDF_logistic(x);
    if (link == 2) return logCDF_probit(x);
    if (link == 3) return logCDF_loglog(x);
    if (link == 4) return logCDF_cloglog(x);
    return logCDF_cauchit(x);
  }
  real logS_link(int link, real x) {
    if (link == 1) return logCCDF_logistic(x);
    if (link == 2) return logCCDF_probit(x);
    if (link == 3) return logCCDF_loglog(x);
    if (link == 4) return logCCDF_cloglog(x);
    return logCCDF_cauchit(x);
  }
  real logdens_link(int link, real x) {
    if (link == 1) return log_inv_logit(x) + log_inv_logit(-x);
    if (link == 2) return std_normal_lpdf(x);
    if (link == 3) return -x - exp(-x);
    if (link == 4) return x - exp(x);
    return cauchy_lpdf(x | 0, 1);
  }

  // Claude Sonnet 5 2026-11-16          6 lines
  // Per-family inverse CDF (quantile function), each exactly inverting
  // the CDF the matching pw_log_lik_* branch above actually uses, so
  // that CDF_family(invCDF_family(p)) == p identically. Needed below to
  // turn the Dirichlet-prior simplex pi into alpha correctly for every
  // link -- fixing a bug where alpha was always built with logit(),
  // correct only for link == 1 (logistic); every other family's
  // Dirichlet-on-pi prior was silently a prior on a different, composed
  // quantity (Phi(logit(p)) etc.), not on the baseline category
  // probabilities it was documented to be.
  real invCDF_logistic(real p) { return logit(p); }
  real invCDF_probit  (real p) { return inv_Phi(p); }
  real invCDF_cauchit (real p) { return tan(pi() * (p - 0.5)); }
  real invCDF_loglog  (real p) { return -log(-log(p)); }
  real invCDF_cloglog (real p) { return log(-log1m(p)); }

  // ---- logistic/loglog/cloglog: fully vectorized, no loop at all ----
  // e is the same quantity (lp + random-effect contribution) for both
  // the p1 and p2 components of one observation; the yde contribution
  // (ydeterm1/ydeterm2) and the intercept are the only parts that
  // differ between them. ia2_safe is ia2 with every 0
  // (meaning "no second component") clamped to a dummy valid index
  // (1) so alpha[ia2_safe] never goes out of bounds; has2 (1 where
  // ia2 > 0, 0 otherwise) then selects, by elementwise arithmetic
  // blending, between the two-component and one-component result --
  // both are computed for every observation (cheap, pure vector ops)
  // and the unwanted one is multiplied away, rather than branching.
  // Both ia2_safe and has2 are precomputed once in transformed data,
  // not here, since this function runs once per log_prob evaluation.
  //
  // Claude Sonnet 5 2026-11-18          entire comment
  // A THIRD distinct instance of the 0 .* non-finite = NaN hazard,
  // found auditing this file -- and the most practically dangerous of
  // the three, since it is triggered by perfectly ordinary eta values,
  // not an artificial stress test. An earlier version of this fix
  // clamped only e2's VALUE, to e1 - 1, to satisfy log_inv_logit_diff/
  // log_diff_exp's x > y domain requirement on unused (has2 == 0)
  // rows. That is necessary but not sufficient: for a sufficiently
  // large real e1 -- "sufficiently large" meaning as little as ~8-9
  // for cloglog specifically, because its CDF saturates to 1 doubly-
  // exponentially fast, not an extreme or pathological value -- both
  // F(e1) and F(e1 - 1) round to the SAME value in double precision,
  // making log_diff_exp(e1, e1-1) legitimately -Inf even though
  // e1 > e1-1 is satisfied; has2 == 0 still multiplies that -Inf by 0,
  // giving NaN again. Confirmed directly: bisecting a realistic
  // (non-stress-test) cloglog fit found log_lik going to NaN at
  // max(X*beta) between 7.1 (fine) and 8.9 (NaN), far below any
  // overflow threshold, tracked to exactly this mechanism via
  // constrain_pars() on the specific offending row. Fixed by feeding a
  // FIXED, always-finite dummy pair (0, -1) to the two-component
  // formula on unused rows -- not derived from the real e1 at all, so
  // it cannot saturate regardless of how large or small e1 is -- verified
  // via a standalone reproduction before reapplying here, and reusing
  // the identical dummy-input principle already used for the sign-
  // selection fix just below (feed something that provably cannot be
  // non-finite to the branch that will be multiplied by zero, rather
  // than trying to bound how extreme the real data can make it).
  // Claude Sonnet 5 2026-11-21          3 lines
  // ydeterm1/ydeterm2 (the yde Y-dependent contribution at the ia/ia2
  // alpha indices respectively) are added into e1/e2_raw BEFORE the
  // has2 dummy-pair substitution below, so they inherit that
  // substitution's existing NaN-safety for free on unused rows -- no
  // separate protection needed for the new term.
  vector pw_log_lik_logistic(vector alpha, vector lp, vector ydeterm1, vector ydeterm2, vector gamma_eta,
                             array[] int ia, array[] int ia2_safe, vector has2, vector sgn) {
    vector[num_elements(lp)] e  = lp + gamma_eta;
    vector[num_elements(lp)] e1 = alpha[ia] + e + ydeterm1;
    vector[num_elements(lp)] e2_raw = alpha[ia2_safe] + e + ydeterm2;
    vector[num_elements(lp)] e1_two = has2 .* e1     + (1 - has2) .* 0.;
    vector[num_elements(lp)] e2_two = has2 .* e2_raw + (1 - has2) .* (-1.);
    return has2 .* log_inv_logit_diff(e1_two, e2_two) + (1 - has2) .* log_inv_logit(sgn .* e1);
  }

  vector pw_log_lik_probit(vector alpha, vector lp, vector ydeterm1, vector ydeterm2, vector gamma_eta,
                           array[] int ia, array[] int ia2, vector sgn) {
    int N = num_elements(lp);
    vector[N] out;
    for (n in 1:N) {
      real e  = lp[n] + gamma_eta[n];
      real e1 = alpha[ia[n]] + e + ydeterm1[n];
      if (ia2[n] > 0) out[n] = log_diff_exp(logCDF_probit(e1), logCDF_probit(alpha[ia2[n]] + e + ydeterm2[n]));
      else            out[n] = sgn[n] > 0 ? logCDF_probit(e1) : logCCDF_probit(e1);
    }
    return out;
  }

  // Claude Sonnet 5 2026-11-18          entire comment
  // A second distinct instance of the 0 .* non-finite = NaN hazard,
  // in the sign (CDF-vs-CCDF) selection rather than the has2
  // selection: logCDF_loglog(x) = -exp(-x) and logCCDF_loglog(x) are
  // BOTH evaluated at the same e1 below, then blended via
  // indF/(1-indF); if the unused one is non-finite, 0 .* it is NaN.
  // Confirmed directly: indF=0 (CCDF wanted, itself finite ~0) with
  // e1 = -800 gave NaN before this fix, from the discarded
  // logCDF_loglog(-800) = -Inf term. Fixed the same way as has2 below:
  // feed a safe dummy (0) -- verified finite for both logCDF_loglog
  // and logCCDF_loglog at x=0 -- to whichever of CDF/CCDF is NOT
  // selected by indF, instead of the real (possibly extreme) e1.
  // cloglog has the mirror-image hazard on logCCDF_cloglog(x) =
  // -exp(x) (overflows for large positive x instead), fixed
  // identically; x=0 is finite for it too.
  vector pw_log_lik_loglog(vector alpha, vector lp, vector ydeterm1, vector ydeterm2, vector gamma_eta,
                           array[] int ia, array[] int ia2_safe, vector has2, vector sgn) {
    vector[num_elements(lp)] e  = lp + gamma_eta;
    vector[num_elements(lp)] e1 = alpha[ia] + e + ydeterm1;
    // See the comment above pw_log_lik_logistic for why a FIXED dummy
    // pair (not one derived from e1) is needed here, not just an
    // ordering fix: logCDF_loglog saturates to the same double-
    // precision value at both e1 and e1-1 once e1 is only moderately
    // negative, which would make log_diff_exp(e1, e1-1) legitimately
    // -Inf on an unused row despite e1 > e1-1 holding.
    vector[num_elements(lp)] e2_raw = alpha[ia2_safe] + e + ydeterm2;
    vector[num_elements(lp)] e1_two = has2 .* e1     + (1 - has2) .* 0.;
    vector[num_elements(lp)] e2_two = has2 .* e2_raw + (1 - has2) .* (-1.);
    // sgn > 0 selects logCDF vs. logCCDF elementwise; sgn is +-1, so
    // (1+sgn)/2 is a 0/1 indicator without needing a comparison.
    vector[num_elements(lp)] indF    = (1 + sgn) / 2;
    vector[num_elements(lp)] e1_cdf  = indF .* e1;        // 0 (safe) when CCDF is wanted instead
    vector[num_elements(lp)] e1_ccdf = (1 - indF) .* e1;  // 0 (safe) when CDF is wanted instead
    return has2 .* log_diff_exp(logCDF_loglog(e1_two), logCDF_loglog(e2_two))
         + (1 - has2) .* (indF .* logCDF_loglog(e1_cdf) + (1 - indF) .* logCCDF_loglog(e1_ccdf));
  }

  vector pw_log_lik_cloglog(vector alpha, vector lp, vector ydeterm1, vector ydeterm2, vector gamma_eta,
                            array[] int ia, array[] int ia2_safe, vector has2, vector sgn) {
    vector[num_elements(lp)] e  = lp + gamma_eta;
    vector[num_elements(lp)] e1 = alpha[ia] + e + ydeterm1;
    vector[num_elements(lp)] e2_raw = alpha[ia2_safe] + e + ydeterm2;
    vector[num_elements(lp)] e1_two = has2 .* e1     + (1 - has2) .* 0.;
    vector[num_elements(lp)] e2_two = has2 .* e2_raw + (1 - has2) .* (-1.);
    vector[num_elements(lp)] indF    = (1 + sgn) / 2;
    vector[num_elements(lp)] e1_cdf  = indF .* e1;
    vector[num_elements(lp)] e1_ccdf = (1 - indF) .* e1;
    return has2 .* log_diff_exp(logCDF_cloglog(e1_two), logCDF_cloglog(e2_two))
         + (1 - has2) .* (indF .* logCDF_cloglog(e1_cdf) + (1 - indF) .* logCCDF_cloglog(e1_ccdf));
  }

  vector pw_log_lik_cauchit(vector alpha, vector lp, vector ydeterm1, vector ydeterm2, vector gamma_eta,
                            array[] int ia, array[] int ia2, vector sgn) {
    int N = num_elements(lp);
    vector[N] out;
    for (n in 1:N) {
      real e  = lp[n] + gamma_eta[n];
      real e1 = alpha[ia[n]] + e + ydeterm1[n];
      if (ia2[n] > 0) out[n] = log_diff_exp(logCDF_cauchit(e1), logCDF_cauchit(alpha[ia2[n]] + e + ydeterm2[n]));
      else            out[n] = sgn[n] > 0 ? logCDF_cauchit(e1) : logCCDF_cauchit(e1);
    }
    return out;
  }

  // The only place that branches on link -- once per log_prob
  // evaluation, not once per observation. ia2 is the raw subscript
  // (needed by the scalar-loop probit/cauchit branches); ia2_safe/
  // has2 are the precomputed vectorized-selection pair (see transformed
  // data) needed by the vectorized logistic/loglog/cloglog branches.
  vector pw_log_lik(int link, vector alpha, vector lp, vector ydeterm1, vector ydeterm2, vector gamma_eta,
                    array[] int ia, array[] int ia2, array[] int ia2_safe, vector has2,
                    vector sgn) {
    if      (link == 1) return pw_log_lik_logistic(alpha, lp, ydeterm1, ydeterm2, gamma_eta, ia, ia2_safe, has2, sgn);
    else if (link == 2) return pw_log_lik_probit   (alpha, lp, ydeterm1, ydeterm2, gamma_eta, ia, ia2, sgn);
    else if (link == 3) return pw_log_lik_loglog   (alpha, lp, ydeterm1, ydeterm2, gamma_eta, ia, ia2_safe, has2, sgn);
    else if (link == 4) return pw_log_lik_cloglog  (alpha, lp, ydeterm1, ydeterm2, gamma_eta, ia, ia2_safe, has2, sgn);
    else                 return pw_log_lik_cauchit  (alpha, lp, ydeterm1, ydeterm2, gamma_eta, ia, ia2, sgn);
  }
}

data {
  int<lower = 1> N;                 // number of observations
  int<lower = 1> p;                 // number of predictors
  int<lower = 2> k;                 // number of outcome categories
  int<lower = 1, upper = 5> link;   // 1=logistic 2=probit 3=loglog 4=cloglog 5=cauchit
  // Claude Sonnet 5 2026-11-19          2 lines
  // X is CENTERED *and* QR-orthogonalized by R (rmsb's selectedQr(),
  // the same mechanism blrm() uses) before being passed here -- this
  // Stan code has no knowledge of either transformation; it simply
  // fits beta on whatever scale X already arrives in. beta is back-
  // transformed to the original covariate scale afterward, in R, via
  // the stored QR R-matrix (see borm()'s own documentation for the
  // exact mechanism, shared verbatim with blrm()).
  matrix[N, p] X;                   // matrix of CENTERED, QR-orthogonalized predictors (done in R)

  // Claude Sonnet 5 2026-11-21          6 lines
  // yde: Z is the yde design matrix (CENTERED, QR-orthogonalized in R,
  // exactly like X), q its number of columns (0 when yde is absent).
  // ytransmat is ytrans(ylev) -- one row per Y LEVEL (k rows, matching
  // ylev's own length and alpha-index-to-Y-level convention exactly,
  // as blrm's pposcore does), m columns (0 when yde is absent),
  // auto-centered/scaled in R. tausd is the prior SD of every entry of
  // tau * taumat (taumat is data, from R), i.e. normal(0, tausd) per element.
  int<lower = 0> q;                  // number of yde predictors (0 = yde absent)
  int<lower = 0> m;                  // number of ytrans columns (0 = yde absent)
  matrix[N, q] Z;                    // yde design matrix (CENTERED, QR-orthogonalized in R)
  matrix[k, m] ytransmat;            // ytrans(ylev), auto-centered/scaled in R; k rows
  real<lower = 0> tausd;             // prior SD of tau * taumat, elementwise normal(0, tausd)
  // Claude Sonnet 5.5 High 2027-01-01          2 lines
  matrix[m, m] taumat;               // tau * taumat is tau on a scale-free basis (Z and g(y) whitened in R)
  // Claude Sonnet 5.5 High 2026-12-25          1 line
  int<lower = 0, upper = 1> tauprior; // 1: normal(0, tausd) on every tau entry; 0: no default prior on tau
  // Precomputed via rms::ormIdx() in R; see lrmconppo.stan.
  array[N] int<lower = 1, upper = k - 1> ia;  // intercept index for p1
  array[N] int<lower = 0, upper = k - 1> ia2; // intercept index for p2 (0 = none)
  vector[N] sgn;                              // +1 if p1 is F(), -1 if 1-F()

  real<lower = 0> conc;              // Dirichlet concentration parameter for intercepts

  // Claude Sonnet 5 2026-11-19          2 lines
  // pcontrast: Gaussian priors on user-specified contrasts of beta, in
  // QR-transformed contrast space -- same mechanism as blrm's C/cmus/csds.
  int<lower = 0> cn;                 // number of contrasts needing priors
  matrix[cn, p] C;                   // contrasts (already QR-transformed)
  vector[cn] cmus;
  vector[cn] csds;

  // Claude Sonnet 5 2026-11-22          6 lines
  // npcontrast: Gaussian priors on contrasts spanning BOTH beta and
  // tau (combined, since beta and tau are separate parameter blocks
  // and a quantity like "the effect of a predictor at a given Y
  // value" necessarily mixes both) -- C2's p+q*m columns multiply
  // append_row(beta, to_vector(tau)); already QR-transformed (each
  // named setting's row individually, in R, before any contrast
  // arithmetic -- see bormDoconYde()'s own documentation for why a
  // single whole-matrix transform at the end, as pcontrast's C above
  // uses, does not work here).
  // Claude Sonnet 5.6 High 2026-12-28          5 lines
  int<lower = 0, upper = 1> mono;     // 1: force Prob(Y>=y) to be non-increasing in y
  int<lower = 0> nv;                  // number of yde covariate settings constrained
  matrix[nv, q] Zv;                   // those settings, on the same scale as Z
  vector<lower = 0>[mono ? k - 2 : 0] gap0;  // typical intercept spacing (helps initial values)
  int<lower = 0, upper = 1> ujac;     // 1 when sampling, 0 when optimizing
  // Claude Sonnet 5.6 High 2026-12-29          1 line
  int<lower = 0, upper = 1> infoprior;  // 1: information prior for alpha, 0: Dirichlet

  int<lower = 0> cn2;
  matrix[cn2, p + q * m] C2;
  vector[cn2] cmus2;
  vector[cn2] csds2;

  int<lower = 0> Nc;                  // number of clusters (0 = no clustering)
  array[Nc == 0 ? 0 : N] int<lower = 1, upper = Nc> cluster;
  // Claude Sonnet 5 2026-11-17          2 lines
  // mix_re: rms::orm.rfit()'s dual-sigma random-intercept extension.
  int<lower = 0, upper = 1> use_mre;  // 1 = dual-sigma mix_re model (requires Nc > 0)
  vector[Nc == 0 || use_mre == 0 ? 0 : N] mre;  // fixed per-observation mix_re weight

  int<lower = 1, upper = 2> psigma;  // 1=t(4, rsdmean[1], rsdsd[1]), 2=exponential
  array[Nc == 0 ? 0 : 1] real<lower = 0> rsdmean;
  // Claude Sonnet 5 2026-11-17          2 lines
  // rsdsd is needed whenever psigma==1 (sigmag's or sigma1's half-t
  // prior), and ALSO whenever use_mre==1 (sigma2's prior below reuses
  // it as a scale regardless of psigma) -- flagged for review.
  array[Nc == 0 || (psigma == 2 && use_mre == 0) ? 0 : 1] real<lower = 0> rsdsd;
}

transformed data {
  // Claude Sonnet 5 2026-11-17          entire block
  // One-time (not per log_prob evaluation) setup for the vectorized
  // logistic/loglog/cloglog branches of pw_log_lik: ia2_safe is ia2
  // with 0 ("no second component") clamped to 1 so alpha[ia2_safe]
  // is always a valid index, and has2 is the corresponding 0/1
  // indicator used to blend the one- and two-component results. A
  // loop here costs nothing -- transformed data runs once per chain,
  // not once per gradient evaluation like transformed parameters.
  array[N] int ia2_safe;
  vector[N] has2;
  for (n in 1:N) {
    ia2_safe[n] = max(ia2[n], 1);
    has2[n] = ia2[n] > 0 ? 1 : 0;
  }
  // Claude Sonnet 5 2026-11-21          6 lines
  // yde: ia/ia2_safe index alpha (1..k-1, Y-levels 2..k), but
  // ytransmat has k rows (Y-levels 1..k, matching ylev, row 1 unused,
  // exactly as blrm's pposcore[ia+1]/pposcore[ia2+1] convention
  // requires a +1 shift from alpha-index to Y-level-index). Stan has
  // no elementwise "+1" on an int array without a loop, so this shift
  // is precomputed once here, not per gradient evaluation, matching
  // ia2_safe/has2's own treatment just above.
  array[N] int ia_p1;
  array[N] int ia2_safe_p1;
  for (n in 1:N) {
    ia_p1[n] = ia[n] + 1;
    ia2_safe_p1[n] = ia2_safe[n] + 1;
  }
}

parameters {
  vector[p] beta;                    // coefficients on X
  // Claude Sonnet 5.6 High 2026-12-28          3 lines
  array[mono ? 0 : 1] simplex[k] pi;  // category probabilities at X = 0 and Z = 0 (when not mono)
  array[mono] real a_mid;             // mono: the middle intercept
  vector[mono ? k - 2 : 0] u;         // mono: free part of each intercept gap
  vector[Nc] gamma_raw;                // unscaled per-cluster random effects
  // Exactly one of sigmag or (sigma1, sigma2) is actually used, chosen
  // by use_mre; the other is declared with 0 elements (same idiom
  // blrm's Stan code already uses for sigmag itself when Nc == 0).
  array[Nc == 0 || use_mre == 1 ? 0 : 1] real<lower = 0> sigmag;    // single-sigma SD
  array[Nc == 0 || use_mre == 0 ? 0 : 1] real<lower = 0> sigma1;    // mix_re SD at mre = 0
  array[Nc == 0 || use_mre == 0 ? 0 : 1] real sigma2;               // mix_re SD at mre = 1 (sign free)
  matrix[q, m] tau;                   // yde coefficients; zero-sized when q==0 or m==0
}

transformed parameters {
  vector[k - 1] alpha;
  vector[N] lp = X * beta;            // one vectorized matrix-vector product, not N dot products
  // Claude Sonnet 5 2026-11-19          4 lines
  // gamma: the per-cluster random intercept blrm.r's draws-extraction
  // code expects (it looks for a parameter literally named "gamma",
  // matching blrm's own Stan files' identical convention). For the
  // single-sigma case this is the SCALED intercept sigmag*gamma_raw,
  // exactly as blrm's own `gamma = sigmag[1]*gamma_raw` does. For
  // mix_re there is no single per-cluster scale (the weight varies by
  // observation via mre), so gamma is left as gamma_raw itself -- the
  // STANDARDIZED v_i -- matching rms::orm.rfit()'s own reporting
  // convention exactly (it reports the unscaled v_i, not a scaled
  // quantity, whenever mre is active; see its own ormrfit() return
  // value and agqStep()'s header comment).
  vector[Nc] gamma = gamma_raw;
  vector[N] gamma_eta;                 // precomputed per-observation random-effect contribution
  vector[N] log_lik;
  // Claude Sonnet 5 2026-11-21          4 lines
  // yde: ZT = Z*tau computed once, vectorized (all-zero/empty when
  // q==0 or m==0, confirmed safe -- see ormcon.stan's own test
  // harness). ydeterm1/ydeterm2 are the per-observation Y-dependent
  // contributions at alpha indices ia/ia2 respectively -- this MUST be
  // computed inside Stan (not precomputed in R), since it combines a
  // parameter (tau, via ZT) with data (ytransmat); the superseded flat
  // lp2 placeholder could be data precisely because it never combined
  // with a parameter at all.
  matrix[N, m] ZT = Z * tau;
  vector[N] ydeterm1 = rows_dot_product(ZT, ytransmat[ia_p1]);
  vector[N] ydeterm2 = rows_dot_product(ZT, ytransmat[ia2_safe_p1]);

  // Claude Sonnet 5.6 High 2026-12-28          2 lines
  if (mono == 0) {
  // Claude Opus 5.5 High 2026-12-21          6 lines
  // cumtail[j] = sum(pi[j:k]), for every j at once, in O(k) total
  // instead of the O(k^2) a fresh sum(pi[j:k]) per j (k-1 of them, each
  // itself O(k-j)) cost before this change -- the dominant cost in the
  // whole log_prob/gradient evaluation for borm()'s own large-k use
  // case, confirmed directly by benchmarking elapsed time vs. k holding
  // N fixed (~k^1.7 scaling) and vs. N holding k fixed (linear), before
  // this fix. reverse(cumulative_sum(reverse(pi))) is the standard
  // Stan idiom for a reverse (tail) cumulative sum, built from two
  // reverse() calls and one cumulative_sum(), each O(k) -- verified
  // directly against the naive per-j sum(pi[j:k]) on a random simplex
  // under stanli: max absolute difference 8.9e-16 (floating-point
  // summation-order noise, far below the 1e-10 clamp below, which
  // already exists for exactly this kind of noise -- see its own
  // comment, unchanged).
    vector[k] cumtail = reverse(cumulative_sum(reverse(pi[1])));
  // Claude Sonnet 5 2026-11-16          12 lines
  // Dispatch on link, not hardcoded logit() -- see invCDF_* comment
  // above. logit() is only the correct inverse CDF when link == 1.
  // cp is clamped away from exactly 0/1 before any invCDF_* call:
  // cumtail[j] (== sum(pi[j:k])) is mathematically in (0,1) (pi is a
  // simplex), but summing up to k-1 of its entries in floating point
  // can round to a value microscopically outside that interval --
  // confirmed directly (a real borm(family='probit') fit, reported by
  // Frank): cp came out as -4.76837e-16, which inv_Phi's own domain
  // check rejects with "Probability variable is ... but must be in the
  // interval [0, 1]", forcing Stan to reject that proposal. logit()
  // never surfaced this because it has no such check, not because the
  // underlying rounding didn't happen. 1e-10 is comfortably above that
  // rounding noise and comfortably below any tail probability borm
  // actually needs to resolve (down to ~1e-9 in the fits examined so
  // far).
  for (j in 2:k) {
    real cp = fmin(fmax(cumtail[j], 1e-10), 1 - 1e-10); // predictors are CENTERED
    if      (link == 1) alpha[j - 1] = invCDF_logistic(cp);
    else if (link == 2) alpha[j - 1] = invCDF_probit(cp);
    else if (link == 3) alpha[j - 1] = invCDF_loglog(cp);
    else if (link == 4) alpha[j - 1] = invCDF_cloglog(cp);
    else                 alpha[j - 1] = invCDF_cauchit(cp);
  }
  // Claude Sonnet 5.6 High 2026-12-28          12 lines
  } else {
    // Prob(Y>=y) is non-increasing at a setting z when
    // alpha[j] - alpha[j+1] >= z' tau (g(y[j+2]) - g(y[j+1])) for all j
    int mid = k %/% 2;
    matrix[nv, m] ZvT = Zv * tau;
    vector[k - 2] gap;
    for (j in 1:(k - 2))
      gap[j] = fmax(max(ZvT * (ytransmat[j + 2] - ytransmat[j + 1])'), 0) + gap0[j] * exp(u[j]);
    alpha[mid] = a_mid[1];
    for (i in 1:(mid - 1)) alpha[mid - i] = alpha[mid - i + 1] + gap[mid - i];
    for (j in (mid + 1):(k - 1)) alpha[j] = alpha[j - 1] - gap[j - 1];
  }

  if (Nc == 0) {
    gamma_eta = rep_vector(0, N);
  } else if (use_mre == 0) {
    gamma = sigmag[1] * gamma_raw;
    gamma_eta = gamma[cluster];
  } else {
    gamma_eta = (sigma1[1] * (1 - mre) + sigma2[1] * mre) .* gamma_raw[cluster];
  }

  log_lik = pw_log_lik(link, alpha, lp, ydeterm1, ydeterm2, gamma_eta, ia, ia2, ia2_safe, has2, sgn);
}

model {
  if (Nc > 0) {
    gamma_raw ~ std_normal();  // implies gamma ~ normal(0, sigma) per cluster
    if (use_mre == 0) {
      if (psigma == 1) sigmag ~ student_t(4, rsdmean[1], rsdsd[1]);
      else             sigmag ~ exponential(1. / rsdmean[1]);
    } else {
      if (psigma == 1) sigma1 ~ student_t(4, rsdmean[1], rsdsd[1]);
      else             sigma1 ~ exponential(1. / rsdmean[1]);
      // Claude Sonnet 5 2026-11-17          1 line
      // sigma2's sign is free, so the half-t/exponential duality above
      // (for a positive-constrained SD) doesn't apply to it. A plain
      // normal(0, rsdsd) is a reasonable default, not something
      // rms::orm.rfit() specifies (it's an MLE, with no prior at all);
      // flagged for Frank's review rather than treated as settled.
      sigma2 ~ normal(0, rsdsd[1]);
    }
  }
  target += log_lik;
  // Claude Sonnet 5.6 High 2026-12-28          15 lines
  // Claude Sonnet 5.6 High 2026-12-29          32 lines
  if (infoprior == 1) {
    // aprior='information': the prior density of alpha is the square root of
    // det J, J = sum over observations of the outer product of the
    // observation's score for alpha.  An observation involves at most two
    // adjacent intercepts, so J is tridiagonal.  It is positive definite for
    // every link.  Omitted when optimizing, so that modes are MLEs
    if (ujac == 1) {
      vector[k - 1] D = rep_vector(0, k - 1);     // diagonal of J
      vector[k - 1] O = rep_vector(0, k - 1);     // O[j] is J[j, j+1]
      for (n in 1:N) {
        real e = lp[n] + gamma_eta[n];
        real r1 = exp(logdens_link(link, alpha[ia[n]] + e + ydeterm1[n]) - log_lik[n]);
        D[ia[n]] += square(r1);
        if (ia2[n] > 0) {
          real r2 = exp(logdens_link(link, alpha[ia2[n]] + e + ydeterm2[n]) - log_lik[n]);
          D[ia2[n]] += square(r2);
          O[ia[n]]  -= r1 * r2;
        }
      }
      // log determinant of a tridiagonal matrix from its LDL' pivots
      real piv = D[1];
      target += 0.5 * log(piv);
      for (j in 2:(k - 1)) {
        piv = D[j] - square(O[j - 1]) / piv;
        target += 0.5 * log(piv);
      }
      // change of variables from alpha to the sampled parameters
      if (mono == 1) target += sum(u);
      else for (j in 1:(k - 1)) target += -logdens_link(link, alpha[j]);
    }
  }
  else if (mono == 0) target += dirichlet_lpdf(pi[1] | rep_vector(conc, k));
  else {
    // the same Dirichlet prior on the implied cell probabilities
    real lp_pi = logS_link(link, alpha[1]) + logF_link(link, alpha[k - 1]);
    for (j in 2:(k - 1))
      lp_pi += alpha[j] > 0 ?
        log_diff_exp(logS_link(link, alpha[j]), logS_link(link, alpha[j - 1])) :
        log_diff_exp(logF_link(link, alpha[j - 1]), logF_link(link, alpha[j]));
    target += (conc - 1) * lp_pi;
    // log Jacobian of (a_mid, u) -> pi
    if (ujac == 1) {
      for (j in 1:(k - 1)) target += logdens_link(link, alpha[j]);
      target += sum(u);
    }
  }
  if (cn > 0) target += normal_lpdf(C * beta | cmus, csds);
  if (cn2 > 0) target += normal_lpdf(C2 * append_row(beta, to_vector(tau)) | cmus2, csds2);
  // Claude Sonnet 5 2026-11-21          1 line
  // yde: default prior, a single scalar SD normal(0, tausd) on every
  // tau entry, per Frank's explicit instruction (unlike blrm's own
  // constrained-PPO tau, which has no default prior at all and relies
  // solely on npcontrast). A no-op when q==0 or m==0 (to_vector of a
  // zero-sized matrix has zero elements).
  // Claude Sonnet 5.5 High 2026-12-25          1 line
  // The default prior is applied only when tauprior == 1; R sets it to 0
  // for tausd=Inf (the default) and whenever npcontrast is given.
  // Claude Sonnet 5.5 High 2027-01-01          2 lines
  // The prior is on tau * taumat (R whitens Z and g(y) and sets the scale); taumat is data.
  if (tauprior == 1 && q > 0 && m > 0) target += normal_lpdf(to_vector(tau * taumat) | 0, tausd);
}
