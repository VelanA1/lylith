"""Small-data statistical inference methods for the E2 engine.

Three advanced methods, each with a conventional baseline to compare against:

1. Bayesian regression for log fulfillment cost (independent normal coefficient prior,
   inverse-gamma noise prior; exact given the noise level, 1-D grid over it).
   Baseline: ordinary least squares with the classical t prediction interval.
2. Bayesian censored-data inference (Weibull) for fulfillment duration, where orders
   still in transit at the data cutoff are right-censored.
   Baselines: mean and t interval over completed orders only (censored rows dropped),
   and the censored Weibull maximum-likelihood fit used as a plug-in.
3. Partial pooling (hierarchical beta-binomial) for customer response rates by segment.
   Baselines: no pooling (raw per-segment proportion) and complete pooling (one
   global proportion).

Every fit returns a small object with `sample(...)` (Monte Carlo predictive draws)
and, where available in closed form, `logpdf(...)`. Monte Carlo predictive sampling
lives in prediction.py; here each model only knows how to draw from itself.

All randomness flows through an explicit numpy Generator so results are reproducible.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import optimize, special, stats

# ---------------------------------------------------------------------------
# 1. Cost: Bayesian regression vs OLS
# ---------------------------------------------------------------------------


@dataclass
class RegressionPrior:
    """Independent priors: beta ~ N(m0, diag(coef_sd^2)) and s2 ~ InvGamma(a0, b0).

    Deliberately semi-conjugate rather than the textbook Normal-Inverse-Gamma, whose
    coefficient prior is scaled by s2. With a coefficient prior broader than the truth
    (the normal case), NIG's posterior shape grows by n/2 although p degrees of freedom
    went into the coefficients, so it understates the noise: 90% intervals covered 85%
    in that setting, versus 88% for this prior and 90% for OLS. In the vague limit this
    prior reproduces the OLS t interval exactly (test_engine checks both properties).
    """

    m0: np.ndarray
    coef_sd: np.ndarray
    sigma_guess: float = 0.35  # prior mean of the residual sd on the log scale
    a0: float = 3.0  # inverse-gamma shape: about 6 pseudo-observations' worth of noise info
    b0_override: float | None = None  # set to near 0 with a0 near 0 for the 1/s2 reference prior

    @property
    def b0(self) -> float:
        if self.b0_override is not None:
            return self.b0_override
        # E[s2] = b0 / (a0 - 1) = sigma_guess^2
        return (self.a0 - 1.0) * self.sigma_guess**2


@dataclass
class StudentTPredictive:
    """Location-scale Student t predictive distribution (one per query row)."""

    df: float
    loc: np.ndarray
    scale: np.ndarray
    log_scale_target: bool = True  # True: the t lives on log(y)

    def sample(self, rng: np.random.Generator, size: int) -> np.ndarray:
        z = stats.t.rvs(self.df, size=(size, len(self.loc)), random_state=rng)
        draws = self.loc + self.scale * z
        return np.exp(draws) if self.log_scale_target else draws

    def logpdf(self, y: np.ndarray) -> np.ndarray:
        y = np.asarray(y, float)
        if self.log_scale_target:
            ly = np.log(y)
            # change of variables: p(y) = p(log y) / y
            return stats.t.logpdf(ly, self.df, self.loc, self.scale) - ly
        return stats.t.logpdf(y, self.df, self.loc, self.scale)

    def quantile(self, q) -> np.ndarray:
        qs = stats.t.ppf(np.asarray(q, float)[:, None], self.df, self.loc, self.scale)
        return np.exp(qs) if self.log_scale_target else qs


@dataclass
class NormalMixturePredictive:
    """Mixture of normals over the noise-variance grid; one column per query row."""

    weights: np.ndarray  # (G,)
    loc: np.ndarray  # (G, m)
    scale: np.ndarray  # (G, m)
    log_scale_target: bool = True

    def sample(self, rng: np.random.Generator, size: int) -> np.ndarray:
        g = rng.choice(len(self.weights), size=size, p=self.weights)
        draws = self.loc[g] + self.scale[g] * rng.standard_normal((size, self.loc.shape[1]))
        return np.exp(draws) if self.log_scale_target else draws

    def logpdf(self, y: np.ndarray) -> np.ndarray:
        y = np.asarray(y, float)
        z = np.log(y) if self.log_scale_target else y
        lp = special.logsumexp(stats.norm.logpdf(z[None, :], self.loc, self.scale), axis=0,
                               b=self.weights[:, None])
        return lp - z if self.log_scale_target else lp

    def _cdf(self, z: np.ndarray) -> np.ndarray:  # z: (k, m)
        u = (z[:, None, :] - self.loc[None]) / self.scale[None]
        return np.einsum("g,kgm->km", self.weights, special.ndtr(u))

    def quantile(self, q) -> np.ndarray:
        """Vectorised bisection on the mixture CDF (60 halvings: exact to float precision)."""
        q = np.asarray(q, float)[:, None]
        lo = np.broadcast_to((self.loc - 12 * self.scale).min(0), (len(q), self.loc.shape[1])).copy()
        hi = np.broadcast_to((self.loc + 12 * self.scale).max(0), lo.shape).copy()
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            below = self._cdf(mid) < q
            lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
        qs = 0.5 * (lo + hi)
        return np.exp(qs) if self.log_scale_target else qs


@dataclass
class BayesLinearFit:
    """Posterior on a grid of noise variances; coefficients are exactly Gaussian given s2."""

    s2: np.ndarray  # (G,)
    weights: np.ndarray  # (G,)
    means: np.ndarray  # (G, p)
    covs: np.ndarray  # (G, p, p)
    prior: RegressionPrior
    n: int

    def predictive(self, X: np.ndarray) -> NormalMixturePredictive:
        X = np.atleast_2d(np.asarray(X, float))
        loc = self.means @ X.T
        var = self.s2[:, None] + np.einsum("ij,gjk,ik->gi", X, self.covs, X)
        return NormalMixturePredictive(self.weights, loc, np.sqrt(var))

    def coef_mean(self) -> np.ndarray:
        return self.weights @ self.means

    def coef_cov(self) -> np.ndarray:
        m = self.coef_mean()
        second = np.einsum("g,gij->ij", self.weights,
                           self.covs + np.einsum("gi,gj->gij", self.means, self.means))
        return second - np.outer(m, m)

    def noise_var_mean(self) -> float:
        return float(self.weights @ self.s2)

    def prior_dominance(self) -> float:
        """Largest posterior/prior variance ratio across coefficients.

        Near 1 means the data have barely moved that coefficient: its prediction is
        mostly prior, not evidence. Near 0 means the data dominate.
        """
        return float(np.max(np.diag(self.coef_cov()) / np.asarray(self.prior.coef_sd, float) ** 2))


def _gaussian_given_s2(XtX, Xty, yy, n, S0inv, m0, logdet_S0, s2):
    """Exact Gaussian posterior of beta and log p(y | s2), for each s2 on the grid."""
    prec = S0inv[None] + XtX[None] / s2[:, None, None]
    covs = np.linalg.inv(prec)
    rhs = (S0inv @ m0)[None] + Xty[None] / s2[:, None]
    means = np.einsum("gij,gj->gi", covs, rhs)
    _, logdet_cov = np.linalg.slogdet(covs)
    loglik = (-0.5 * n * np.log(2 * np.pi * s2) - 0.5 * logdet_S0 + 0.5 * logdet_cov
              - 0.5 * (yy / s2 + m0 @ S0inv @ m0 - np.einsum("gi,gi->g", means, rhs)))
    return means, covs, loglik


def fit_bayes_linear(X: np.ndarray, y: np.ndarray, prior: RegressionPrior,
                     coarse: int = 300, fine: int = 200) -> BayesLinearFit:
    """Posterior for log cost. Integrates s2 on a two-stage grid over log s2; given s2
    the update is closed form, so the only approximation is the 1-D quadrature."""
    X = np.asarray(X, float).reshape(-1, len(prior.m0))
    y = np.asarray(y, float)
    m0 = np.asarray(prior.m0, float)
    S0 = np.asarray(prior.coef_sd, float) ** 2
    S0inv, logdet_S0 = np.diag(1.0 / S0), float(np.sum(np.log(S0)))
    suff = (X.T @ X, X.T @ y, float(y @ y), len(y), S0inv, m0, logdet_S0)
    a0, b0 = prior.a0, prior.b0

    def logpost(ls2):
        means, covs, ll = _gaussian_given_s2(*suff, np.exp(ls2))
        # inverse-gamma prior on s2, plus the Jacobian of the log s2 grid
        return means, covs, ll + stats.invgamma.logpdf(np.exp(ls2), a0, scale=b0) + ls2

    spread = float(np.var(y)) if len(y) > 1 else 0.0
    g = np.linspace(np.log(b0) - 14.0, np.log(max(100.0 * b0, 10.0 * spread)), coarse)
    lp = logpost(g)[2]
    keep = np.where(lp > lp.max() - 30.0)[0]
    step = g[1] - g[0]
    g = np.linspace(g[keep.min()] - step, g[keep.max()] + step, fine)
    means, covs, lp = logpost(g)
    w = np.exp(lp - lp.max())
    w /= w.sum()
    return BayesLinearFit(np.exp(g), w, means, covs, prior, len(y))


@dataclass
class OLSFit:
    beta: np.ndarray
    XtX_inv: np.ndarray
    s2: float
    dof: int

    def predictive(self, X: np.ndarray) -> StudentTPredictive:
        X = np.atleast_2d(X)
        lev = np.einsum("ij,jk,ik->i", X, self.XtX_inv, X)
        return StudentTPredictive(float(self.dof), X @ self.beta, np.sqrt(self.s2 * (1.0 + lev)))


def fit_ols(X: np.ndarray, y: np.ndarray) -> OLSFit | None:
    """Classical OLS on log cost. Returns None when it is not estimable (n <= p)."""
    X = np.atleast_2d(np.asarray(X, float))
    y = np.asarray(y, float)
    n, p = X.shape
    if n <= p or np.linalg.matrix_rank(X) < p:
        return None
    XtX_inv = np.linalg.inv(X.T @ X)
    beta = XtX_inv @ X.T @ y
    resid = y - X @ beta
    return OLSFit(beta, XtX_inv, float(resid @ resid / (n - p)), n - p)


# ---------------------------------------------------------------------------
# 2. Duration: Bayesian censored Weibull vs complete-case baseline
# ---------------------------------------------------------------------------


@dataclass
class WeibullPrior:
    """Independent normal priors on log shape and log scale (days)."""

    log_shape_mean: float = float(np.log(1.8))
    log_shape_sd: float = 0.5
    log_scale_mean: float = float(np.log(5.0))
    log_scale_sd: float = 0.7


def weibull_censored_loglik(t, event, log_k, log_lam):
    """Log-likelihood of right-censored Weibull data, vectorised over parameter arrays.

    event=1: density f(t) = (k/lam)(t/lam)^(k-1) exp(-(t/lam)^k)
    event=0: survival S(t) = exp(-(t/lam)^k)  (the order was still open at t)
    """
    t = np.asarray(t, float)
    event = np.asarray(event, bool)
    log_k = np.asarray(log_k, float)[..., None]
    log_lam = np.asarray(log_lam, float)[..., None]
    k = np.exp(log_k)
    log_ratio = np.log(t) - log_lam
    cum_hazard = np.exp(k * log_ratio)
    log_haz = log_k - log_lam + (k - 1.0) * log_ratio
    return np.sum(np.where(event, log_haz, 0.0) - cum_hazard, axis=-1)


@dataclass
class WeibullPosterior:
    """Grid posterior over (log shape, log scale), with cell-jittered sampling."""

    log_k: np.ndarray  # flattened grid points
    log_lam: np.ndarray
    weights: np.ndarray
    cell: tuple[float, float]
    prior: WeibullPrior
    n: int
    events: int

    def sample_params(self, rng: np.random.Generator, size: int):
        idx = rng.choice(len(self.weights), size=size, p=self.weights)
        lk = self.log_k[idx] + rng.uniform(-0.5, 0.5, size) * self.cell[0]
        ll = self.log_lam[idx] + rng.uniform(-0.5, 0.5, size) * self.cell[1]
        return np.exp(lk), np.exp(ll)

    def sample(self, rng: np.random.Generator, size: int) -> np.ndarray:
        k, lam = self.sample_params(rng, size)
        return lam * rng.weibull(k)

    def logpdf(self, y, rng: np.random.Generator, n_params: int = 1000) -> np.ndarray:
        """Posterior predictive log density, Monte Carlo averaged over parameter draws."""
        y = np.asarray(y, float)
        k, lam = self.sample_params(rng, n_params)
        lp = stats.weibull_min.logpdf(y[None, :], k[:, None], scale=lam[:, None])
        return special.logsumexp(lp, axis=0) - np.log(n_params)

    def posterior_sd(self) -> tuple[float, float]:
        w = self.weights
        sds = []
        for v in (self.log_k, self.log_lam):
            m = w @ v
            sds.append(float(np.sqrt(w @ (v - m) ** 2)))
        return sds[0], sds[1]

    def prior_dominance(self) -> float:
        sd_k, sd_lam = self.posterior_sd()
        return max(sd_k / self.prior.log_shape_sd, sd_lam / self.prior.log_scale_sd) ** 2


def _log_post_weibull(t, event, prior, LK, LL):
    lp = weibull_censored_loglik(t, event, LK, LL)
    lp += stats.norm.logpdf(LK, prior.log_shape_mean, prior.log_shape_sd)
    lp += stats.norm.logpdf(LL, prior.log_scale_mean, prior.log_scale_sd)
    return lp


def fit_weibull_censored(t, event, prior: WeibullPrior | None = None,
                         coarse: int = 80, fine: int = 120) -> WeibullPosterior:
    """Two-stage grid posterior: a wide coarse grid locates the mass, a fine grid resolves it.

    A grid is exact up to discretisation for two parameters and has no convergence
    diagnostics to babysit, which suits an engine that must run unattended on 5 rows.
    """
    prior = prior or WeibullPrior()
    t = np.asarray(t, float)
    event = np.asarray(event, bool)
    if len(t) == 0 or np.any(t <= 0):
        raise ValueError("durations must be positive and non-empty")
    # Coarse grid spans +-5 prior sd, widened to cover the observed time range.
    lk_lo = prior.log_shape_mean - 5 * prior.log_shape_sd
    lk_hi = prior.log_shape_mean + 5 * prior.log_shape_sd
    ll_lo = min(prior.log_scale_mean - 5 * prior.log_scale_sd, np.log(t.min()) - 2)
    ll_hi = max(prior.log_scale_mean + 5 * prior.log_scale_sd, np.log(t.max()) + 3)
    gk, gl = np.linspace(lk_lo, lk_hi, coarse), np.linspace(ll_lo, ll_hi, coarse)
    LK, LL = np.meshgrid(gk, gl, indexing="ij")
    lp = _log_post_weibull(t, event, prior, LK, LL)
    mass = lp > lp.max() - 25.0  # everything within e^-25 of the mode
    ik, il = np.where(mass)
    dk, dl = gk[1] - gk[0], gl[1] - gl[0]
    fk = np.linspace(gk[ik.min()] - dk, gk[ik.max()] + dk, fine)
    fl = np.linspace(gl[il.min()] - dl, gl[il.max()] + dl, fine)
    LK, LL = np.meshgrid(fk, fl, indexing="ij")
    lp = _log_post_weibull(t, event, prior, LK, LL)
    w = np.exp(lp - lp.max()).ravel()
    w /= w.sum()
    return WeibullPosterior(LK.ravel(), LL.ravel(), w, (fk[1] - fk[0], fl[1] - fl[0]),
                            prior, len(t), int(event.sum()))


@dataclass
class WeibullMLE:
    """Conventional censored-data fit: maximum likelihood point estimate, plugged in.

    Handles censoring correctly but ignores parameter uncertainty, which is exactly the
    gap the Bayesian posterior fills. Kept so the benchmark can separate the value of
    "handling censoring" from the value of "being Bayesian".
    """

    shape: float
    scale: float

    def sample(self, rng: np.random.Generator, size: int) -> np.ndarray:
        return self.scale * rng.weibull(self.shape, size)

    def logpdf(self, y) -> np.ndarray:
        return stats.weibull_min.logpdf(np.asarray(y, float), self.shape, scale=self.scale)

    def quantile(self, q) -> np.ndarray:
        return stats.weibull_min.ppf(np.asarray(q, float), self.shape, scale=self.scale)


def fit_weibull_mle(t, event) -> WeibullMLE | None:
    """Censored Weibull MLE. None when it does not exist or runs off to a boundary
    (no completed deliveries, or all event times identical)."""
    t = np.asarray(t, float)
    event = np.asarray(event, bool)
    if event.sum() < 1:
        return None
    def nll(th):
        # The simplex can wander to absurd shapes on tiny samples; score those +inf
        # instead of letting exp() overflow.
        if abs(th[0]) > 6 or abs(th[1]) > 20:
            return np.inf
        with np.errstate(over="ignore", invalid="ignore"):
            v = -float(weibull_censored_loglik(t, event, th[0], th[1]))
        return v if np.isfinite(v) else np.inf

    res = optimize.minimize(nll, x0=[0.0, float(np.log(t.mean()))], method="Nelder-Mead",
                            options={"xatol": 1e-6, "fatol": 1e-8, "maxiter": 2000})
    k, lam = np.exp(res.x)
    if not (res.success and np.isfinite(res.fun) and 0.05 < k < 50 and lam < 1e3 * t.max()):
        return None
    return WeibullMLE(float(k), float(lam))


@dataclass
class CompleteCaseNormal:
    """Conventional baseline: drop censored orders, fit a normal, use the t interval."""

    mean: float
    sd: float
    n_used: int

    @property
    def predictive(self) -> StudentTPredictive:
        scale = self.sd * np.sqrt(1.0 + 1.0 / self.n_used)
        return StudentTPredictive(float(self.n_used - 1), np.array([self.mean]),
                                  np.array([scale]), log_scale_target=False)


def fit_complete_case(t, event) -> CompleteCaseNormal | None:
    done = np.asarray(t, float)[np.asarray(event, bool)]
    if len(done) < 2:
        return None
    return CompleteCaseNormal(float(done.mean()), float(done.std(ddof=1)), len(done))


# ---------------------------------------------------------------------------
# 3. Customer response: hierarchical beta-binomial partial pooling vs baselines
# ---------------------------------------------------------------------------


@dataclass
class PoolingPrior:
    """Hyperprior: mean response mu ~ Beta(mu_a, mu_b); log concentration ~ N(m, s).

    Concentration kappa = a + b of the segment-level Beta. Large kappa means segments
    are alike (strong pooling); small kappa means they differ (weak pooling).
    """

    mu_a: float = 1.0
    mu_b: float = 1.0
    log_kappa_mean: float = float(np.log(15.0))
    log_kappa_sd: float = 1.0


@dataclass
class PoolingPosterior:
    mu: np.ndarray  # flattened hyper grid
    kappa: np.ndarray
    weights: np.ndarray
    successes: np.ndarray
    trials: np.ndarray
    segments: list = field(default_factory=list)

    def _ab(self, j: int | None):
        a = self.mu * self.kappa
        b = (1.0 - self.mu) * self.kappa
        if j is None:  # a new, unseen segment
            return a, b
        return a + self.successes[j], b + self.trials[j] - self.successes[j]

    def mean(self, j: int | None) -> float:
        a, b = self._ab(j)
        return float(self.weights @ (a / (a + b)))

    def sample_rate(self, j: int | None, rng: np.random.Generator, size: int) -> np.ndarray:
        idx = rng.choice(len(self.weights), size=size, p=self.weights)
        a, b = self._ab(j)
        return rng.beta(a[idx], b[idx])

    def shrinkage(self, j: int) -> float:
        """Weight on the pooled mean, kappa / (kappa + n_j), averaged over the posterior."""
        return float(self.weights @ (self.kappa / (self.kappa + self.trials[j])))


def fit_partial_pooling(successes, trials, prior: PoolingPrior | None = None,
                        segments=None, grid: int = 100) -> PoolingPosterior:
    """Exact grid posterior over (mu, log kappa); segment rates integrate analytically."""
    prior = prior or PoolingPrior()
    y = np.asarray(successes, float)
    n = np.asarray(trials, float)
    if np.any(y < 0) or np.any(y > n):
        raise ValueError("need 0 <= successes <= trials")
    gm = np.linspace(0.5 / grid, 1 - 0.5 / grid, grid)
    glk = np.linspace(prior.log_kappa_mean - 4 * prior.log_kappa_sd,
                      prior.log_kappa_mean + 4 * prior.log_kappa_sd, grid)
    MU, LK = np.meshgrid(gm, glk, indexing="ij")
    K = np.exp(LK)
    a, b = (MU * K)[..., None], ((1 - MU) * K)[..., None]
    # Beta-binomial marginal likelihood (binomial coefficients are constant, dropped).
    loglik = np.sum(special.betaln(a + y, b + n - y) - special.betaln(a, b), axis=-1)
    lp = (loglik + stats.beta.logpdf(MU, prior.mu_a, prior.mu_b)
          + stats.norm.logpdf(LK, prior.log_kappa_mean, prior.log_kappa_sd))
    w = np.exp(lp - lp.max()).ravel()
    w /= w.sum()
    return PoolingPosterior(MU.ravel(), K.ravel(), w, y, n, list(segments or range(len(y))))


def no_pooling_rates(successes, trials, clip: float = 0.01) -> np.ndarray:
    """Raw per-segment proportions; a segment with no data falls back to the global rate.

    Clipped into [clip, 1-clip] so a 0/3 or 3/3 segment does not score infinite log loss.
    The clip is generous to the baseline: without it the baseline loses by default.
    """
    y = np.asarray(successes, float)
    n = np.asarray(trials, float)
    glob = y.sum() / n.sum() if n.sum() > 0 else 0.5
    rate = np.where(n > 0, y / np.maximum(n, 1), glob)
    return np.clip(rate, clip, 1 - clip)


def wald_interval(successes, trials, z: float = 1.6449):
    """Conventional Wald interval for each segment (90% by default)."""
    y = np.asarray(successes, float)
    n = np.asarray(trials, float)
    p = np.where(n > 0, y / np.maximum(n, 1), np.nan)
    half = z * np.sqrt(p * (1 - p) / np.maximum(n, 1))
    return np.clip(p - half, 0, 1), np.clip(p + half, 0, 1)


def complete_pooling_rate(successes, trials, clip: float = 0.01) -> float:
    n = float(np.sum(trials))
    rate = float(np.sum(successes)) / n if n > 0 else 0.5
    return float(np.clip(rate, clip, 1 - clip))
