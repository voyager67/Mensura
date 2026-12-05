# MENSURA Statistical Methodology & Specification

MENSURA implements established measurement-theoretic and mixed-effects statistical methods without claiming methodological novelty.

## 1. Canonical Observational Hierarchy
Every evaluation record is indexed as $y_{s,i,t,r,j}$:
- $s$: named evaluated system (fixed effect)
- $i$: benchmark item (random)
- $t$: prompt/template rendering (random)
- $r$: stochastic generation replicate nested within $(s, i, t)$ and shared across all judges scoring that generated output
- $j$: judge or scoring configuration (random)

For continuous outcomes:
$$y_{sitrj} = \mu + \alpha_s + b_i + c_t + d_j + (ab)_{si} + (ac)_{st} + (ad)_{sj} + (bc)_{it} + (bd)_{ij} + (cd)_{tj} + (abc)_{sit} + (abd)_{sij} + (acd)_{stj} + (bcd)_{itj} + (abcd)_{sitj} + u_{sitr} + e_{sitrj}$$
with $u_{sitr} \sim \mathcal{N}(0, \sigma^2_{\text{run}})$ and $e_{sitrj} \sim \mathcal{N}(0, \sigma^2_e)$.

## 2. Exact Identifiability Gate (M3)
Let $P = I - X(X^\top X)^+ X^\top$ be the orthogonal projector onto the REML residual subspace. A set of candidate variance components $\{K_k = Z_k Z_k^\top\}$ is locally identifiable if and only if $\{P K_k P\}$ are linearly independent. MENSURA computes the exact Frobenius Gram matrix $G_{ab} = \operatorname{tr}(P K_a P K_b) = \| (P Z_a)^\top (P Z_b) \|_F^2$, flags zero-energy and collinear components, and blocks them from estimation.

## 3. Estimation Backends (M4)
- **Balanced MoM (`balanced_mom`)**: Uses exact orthogonal Kronecker projections on the 5D balanced tensor and solves $E[\text{MS}] = A \sigma^2$ where $A_{km} = \operatorname{tr}(Q_k Z_m Z_m^\top)/\text{df}_k$ and $Q_e = P_{\text{fixed}}^\perp - \sum_{k\neq e} Q_k$. Unbalanced designs are strictly rejected.
- **Crossed REML (`crossed_reml`)**: Optimizes the exact profiled REML log-likelihood (Patterson & Thompson 1971) with analytical gradients for balanced or unbalanced continuous designs.
- **Binary GLMM (`binary_glmm_laplace`, `EXPERIMENTAL`)**: Logit-link Laplace approximation separating latent logit-scale variance components from marginal probability-scale means computed via 21-point Gauss-Hermite quadrature. Never adds $\pi^2/3$ as an outcome-scale residual variance.
- **Ordinal CLMM (`UNAVAILABLE`)**: Explicitly unsupported in v0.1.0; ordinal variance/MDE calls are blocked with `FeatureUnavailableError`.

## 4. Paired Comparisons, Power, MDE & `P_correct_sign` (M5)
Paired contrast variance over the 9 system-specific/nested/residual components:
$$\operatorname{Var}(\hat{\Delta}) = \sum_f \frac{\sigma^2_{f,s} + \sigma^2_{f,s'} - 2\rho_f \sigma_{f,s}\sigma_{f,s'}}{q_f}$$
MENSURA reports a cross-system correlation sensitivity grid over $\rho$ rather than silently assuming $\rho=0$. Power, exact/approximate MDE, and $P_{\text{correct\_sign}} = \Phi(|\Delta|/\text{SE})$ are reported as distinct quantities.

## 5. Attributed Allocation, PPI & Sequential Monitoring (M6)
- **D-study & integer allocation**: Follows Woodward & Joe (1973), Sanders et al. (1989–1992), and Marcoulides (1993–1995), explicitly diagnosing structural variance floors (e.g., $\sigma^2_{sj}/n_j$).
- **PPI overlap covariance**: Includes exact finite-sample overlap covariance $2\lambda \operatorname{Cov}(\bar{y}_G, \bar{f}_N - \bar{f}_G) = -2\lambda (1/n_G - 1/n_N)\operatorname{Cov}(y, f)$ when gold subset $G \subseteq N$.
- **Sequential CS**: Time-uniform Hoeffding-mixture confidence sequence (Howard et al. 2021) gated by explicit independent-block assumptions.
