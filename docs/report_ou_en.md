# Report draft: the Ornstein–Uhlenbeck process and data (English)

> Draft for the final report. Figures refer to `figures/part1/`; numbers come from `figures/part1/validation_summary.json`.

## X.1 The Ornstein–Uhlenbeck process

Our target distribution is the Ornstein–Uhlenbeck (OU) process, the solution of

$$
dX_t = \theta(\mu - X_t)\,dt + \sigma\,dW_t, \qquad \theta>0,\ \sigma>0,
$$

where $W$ is a standard Brownian motion, $\mu$ the long-run mean, $\theta$ the speed of mean reversion and $\sigma$ the volatility. Applying Itô's formula to $e^{\theta t}X_t$ gives the explicit solution

$$
X_t = \mu + (X_0-\mu)e^{-\theta t} + \sigma\int_0^t e^{-\theta(t-u)}\,dW_u .
$$

The stochastic integral has a deterministic integrand, so it is a centred Gaussian. By the Itô isometry its variance is $\sigma^2\int_0^t e^{-2\theta(t-u)}du = \frac{\sigma^2}{2\theta}(1-e^{-2\theta t})$. For $X_0\sim N(m_0,v_0)$ independent of $W$,

$$
\mathbb{E}[X_t] = \mu + (m_0-\mu)e^{-\theta t},\qquad
\operatorname{Var}[X_t] = v_0 e^{-2\theta t} + \frac{\sigma^2}{2\theta}\left(1-e^{-2\theta t}\right),
$$

$$
\operatorname{Cov}[X_s,X_t] = e^{-\theta|t-s|}\operatorname{Var}[X_{\min(s,t)}].
$$

The OU process has a unique stationary law, $N\!\left(\mu,\ \sigma^2/(2\theta)\right)$. If $X_0$ is drawn from it, the whole process is stationary: every time point has mean $\mu$ and variance $\sigma^2/(2\theta)$, and the autocorrelation function is $\rho(h)=e^{-\theta|h|}$. The parameter $\theta$ therefore sets the memory of the process, with half-life $\ln 2/\theta$.

## X.2 Exact discretisation

On an equidistant grid $t_k=k\Delta$, the explicit solution gives the exact transition

$$
X_{t_{k+1}} = \mu + (X_{t_k}-\mu)e^{-\theta\Delta} + \sigma\sqrt{\frac{1-e^{-2\theta\Delta}}{2\theta}}\;Z_{k+1},\qquad Z_{k+1}\overset{\text{iid}}{\sim}N(0,1).
$$

The sampled OU process is therefore exactly an AR(1), $X_{k+1}=a+bX_k+s\,Z_{k+1}$, with

$$
b=e^{-\theta\Delta},\quad a=\mu(1-b),\quad s^2=\frac{\sigma^2}{2\theta}(1-b^2).
$$

We generate the data with this recursion. The finite-dimensional distributions on the grid are then exactly those of the OU process, with none of the discretisation bias of an Euler–Maruyama scheme. As a check, we simulated with a very coarse step $\Delta=0.5$ from $X_0=1$ to $T=1$ ($\theta=1,\sigma=0.5$). The sample variance matches the exact value $0.108$, whereas the Euler scheme would give $0.156$.

## X.3 Experimental setup

| | main experiment `main` | comparison `slow` |
|---|---|---|
| $(\theta,\mu,\sigma)$ | $(1,\,0,\,0.5)$ | $(0.2,\,0,\,0.5)$ |
| stationary variance $\sigma^2/(2\theta)$ | 0.125 | 0.625 |
| half-life $\ln 2/\theta$ | 0.69 | 3.47 |
| $\rho(1)=e^{-\theta}$ | 0.37 | 0.82 |

Both configurations share the grid $T=1$, $\Delta=0.02$, $L=51$ points. Initial values are drawn from the stationary law, so every path is stationary. For each configuration we generate training, validation and test sets of 10,000, 2,000 and 2,000 paths, with random seeds 0, 1 and 2. The two configurations use the same seeds (common random numbers), so they differ only through their parameters. The data are stored as float32 tensors of shape $(N, L, 1)$; the simulation itself runs in float64.

The slow configuration is the harder case. With $\theta=0.2$ the half-life is more than three times the observation window, so within the window a path shows only weak reversion and looks close to a random walk. A generator has to pick up this faint mean reversion from short windows.

## X.4 Validation of the data

Figures X.1 (`validation_main.png`) and X.2 (`validation_slow.png`) compare empirical statistics of the training set with theory:

- **Mean and variance:** at all 51 time points the empirical mean and variance lie within ±2 Monte Carlo standard errors of theory. The largest $|z|$ values are 1.10 and 1.87 for `main`, and 0.41 and 1.45 for `slow`.
- **Autocorrelation:** the empirical autocorrelation function differs from $e^{-\theta h}$ by at most 0.015 for `main` and 0.004 for `slow`.
- **Marginal law:** the histogram at $t=T$ matches the $N(\mu,\sigma^2/(2\theta))$ density.
- **One-step transition:** the OLS slope of the $(X_k, X_{k+1})$ scatter agrees with $b=e^{-\theta\Delta}$.

Figure X.3 (`compare_main_slow.png`) shows sample paths and autocorrelations of the two configurations side by side.

## X.5 Parametric baseline: AR(1) estimation

Section X.2 shows that on the grid an AR(1) parametrises the OU process exactly, which gives a natural parametric baseline. We pool all consecutive pairs $(X_k,X_{k+1})$ from the training paths ($10{,}000\times 50=500{,}000$ pairs), fit $(\hat a,\hat b,\hat s)$ by OLS, and invert:

$$
\hat\theta=-\frac{\ln\hat b}{\Delta},\qquad \hat\mu=\frac{\hat a}{1-\hat b},\qquad \hat\sigma=\hat s\sqrt{\frac{2\hat\theta}{1-\hat b^2}} .
$$

New paths are then simulated with the fitted parameters, using the same exact scheme and starting from the fitted stationary law.

| config | true $(\theta,\mu,\sigma)$ | estimate $(\hat\theta,\hat\mu,\hat\sigma)$ | sampling s.d. of $\hat\theta$ |
|---|---|---|---|
| main | (1, 0, 0.5) | (0.986, 0.001, 0.499) | 0.015 |
| slow | (0.2, 0, 0.5) | (0.191, 0.004, 0.499) | 0.0066 |

The sampling standard deviations come from repeating the estimation on 200 independent training sets of the same size. Both estimates are within 1.5 standard deviations of the truth. The relative error of $\hat\theta$ is more than twice as large in the slow case (3.3%) as in the main case (1.5%): over a window of length $T=1$, slow mean reversion is intrinsically hard to pin down.

Because this baseline uses the correct model class, it shows what is achievable when the data are known to be OU. It should serve as a reference ceiling for the generator rather than a competitor to beat.
