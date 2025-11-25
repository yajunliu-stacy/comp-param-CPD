import numpy as np
import pandas as pd
from scipy.special import digamma
from scipy import optimize
from statsmodels.tsa.arima_process import ArmaProcess
from typing import Sequence, Tuple, List

class OnlineCompositionalCPD:
    """
    Time-varying Beta regression model with optional exogenous covariates.
    
    This class provides:
        • Transformation utilities (logit, cloglog, identity)
        • Computation of mean process μ_t and linear predictor η_t
        • Score vector and partial-score computations
        • Simulation of Beta time series with exogenous effects
        • Estimation of Wiener covariance matrices
        • Sequential change-point detection procedures

    Attributes:
        function_type (str): Link transformation ('logit', 'cloglog', 'identity').
        c (float): Threshold used to bound probabilities away from {0,1}.
    """

    def __init__(self, function_type: str = "logit", c: float = 0.01):
        """
        Initialize a time-varying Beta regression model.

        Args:
            function_type (str): Transformation type, one of 
                {'logit', 'cloglog', 'identity'}. Determines the link function.
            c (float): Lower/upper truncation bound to avoid numerical issues 
                at 0 and 1 when applying transformations.
        """
        self.function_type = function_type
        self.c = c

    # ============================================================
    # 1. Transformations
    # ============================================================

    def logit_transform(self, X_t: Sequence[float]) -> List[float]:
        """
        Apply thresholding and logit transformation to a vector X_t.

        Args:
            X_t (Sequence[float]): Input probabilities in [0, 1].

        Returns:
            List[float]: logit(x) for truncated values x ∈ [c, 1-c].
        """
        X_t_trans = [min(max(self.c, x), 1 - self.c) for x in X_t]
        return [np.log(x / (1.0 - x)) for x in X_t_trans]

    def cloglog_transform(self, X_t: Sequence[float]) -> List[float]:
        """
        Apply thresholding and complementary log–log transformation to X_t.

        Args:
            X_t (Sequence[float]): Input probabilities.

        Returns:
            List[float]: cloglog(x) = log(-log(1-x)) for truncated x.
        """
        X_t_trans = [min(max(self.c, x), 1 - self.c) for x in X_t]
        return [np.log(-np.log(1.0 - x)) for x in X_t_trans]

    # ============================================================
    # 2. Mean and linear predictor
    # ============================================================

    def compute_mu_eta(self, phi_true: Sequence[float], gamma_true: float,
                       X_t: Sequence[float], W_t: Sequence[float]) -> Tuple[List[float], List[float]]:
        """
        Compute the mean process μ_t and linear predictor η_t.

        Args:
            phi_true (Sequence[float]): AR coefficients, with phi_true[0] as intercept.
            gamma_true (float): Coefficient for exogenous variable W_t.
            X_t (Sequence[float]): Observed series (length m+1).
            W_t (Sequence[float]): Exogenous covariate (length m).

        Returns:
            Tuple[List[float], List[float]]:
                μ_t: Mean probabilities under logistic link.
                η_t: Linear predictor values.
        """
        if self.function_type == "identity":
            hX = list(X_t)
        elif self.function_type == "logit":
            hX = self.logit_transform(X_t)
        elif self.function_type == "cloglog":
            hX = self.cloglog_transform(X_t)
        else:
            raise ValueError(f"Unknown function_type: {self.function_type}")

        p = len(phi_true) - 1
        
        eta_t = list(map(lambda x,y: phi_true[0]+phi_true[1]*x+gamma_true*y,hX[:-1],W_t))

        mu_t = [(1.0 + np.exp(-x)) ** (-1) for x in eta_t]

        return mu_t,eta_t

    # ============================================================
    # 3. Score and partial derivatives
    # ============================================================

    def compute_score_matrix(self, X_t, W_t, phi_true, tau_true, gamma_true):
        """
        Compute the matrix of score contributions G_t for t = 1,...,m.

        Args:
            X_t (array-like): Observed series of length m+1.
            W_t (array-like): Exogenous covariates of length m.
            phi_true (Sequence[float]): AR parameters.
            tau_true (float): Precision parameter of Beta distribution.
            gamma_true (float): Coefficient on exogenous variable.

        Returns:
            np.ndarray: A 4×m matrix of score vectors (or 3×m if gamma_true = 0).
        """
        mu_t, _ = self.compute_mu_eta(phi_true, gamma_true, X_t, W_t)
        X_t_1 = np.array(X_t[1:])
        X_t_0 = np.array(X_t[:-1])
        m = len(X_t) - 1
        W_t_1 = np.array(W_t[:m])

        X_t_1_trans = np.log(X_t_1 / (1.0 - X_t_1))
        mu_t_trans = np.array([digamma(tau_true * mu) - digamma(tau_true * (1 - mu)) for mu in mu_t])
        diff = X_t_1_trans - mu_t_trans
        mu_t_arr = np.array(mu_t)
        f_mu_t = mu_t_arr * (1 - mu_t_arr)

        G_1 = (mu_t_arr * diff 
               + np.log(1 - X_t_1) 
               - np.array([digamma(tau_true * (1 - x)) for x in X_t_1]) 
               + digamma(tau_true))

        G_2 = tau_true * diff * f_mu_t

        if self.function_type == 'logit':
            X_t_0_trans = np.array(self.logit_transform(X_t_0))
        elif self.function_type == 'cloglog':
            X_t_0_trans = np.array(self.cloglog_transform(X_t_0))
        else:
            X_t_0_trans = X_t_0

        G_3 = tau_true * diff * f_mu_t * X_t_0_trans
        G_4 = tau_true * diff * f_mu_t * W_t_1

        G_mat = np.vstack([G_1, G_2, G_3, G_4])
        return G_mat

    def compute_partial_score(self, X_t, W_t, phi_true, tau_true, gamma_true):
        """
        Compute the aggregated partial score vector (first derivatives of log-likelihood).

        Args:
            X_t, W_t: Series and covariates.
            phi_true (Seq[float]): AR coefficients.
            tau_true (float): Precision.
            gamma_true (float): Exogenous coefficient.

        Returns:
            np.ndarray: Partial score vector of length 4.
        """
        mu_t, _ = self.compute_mu_eta(phi_true, gamma_true, X_t, W_t)
        X_t_1 = np.array(X_t[1:])
        X_t_0 = np.array(X_t[:-1])
        m = len(X_t) - 1
        W_t_1 = np.array(W_t[:m])

        X_t_1_trans = np.log(X_t_1 / (1 - X_t_1))
        mu_t_trans = np.array([digamma(tau_true * mu) - digamma(tau_true * (1 - mu)) for mu in mu_t])
        diff = X_t_1_trans - mu_t_trans
        mu_t_arr = np.array(mu_t)
        f_mu_t = mu_t_arr * (1 - mu_t_arr)

        PSV_m_1 = (np.dot(mu_t_arr, diff)
                   + np.sum(np.log(1 - X_t_1))
                   + np.sum([-digamma(tau_true * (1 - mu)) for mu in mu_t])
                   + m * digamma(tau_true))

        PSV_m_2 = tau_true * np.dot(diff, f_mu_t)

        if self.function_type == 'logit':
            X_t_0_trans = np.array(self.logit_transform(X_t_0))
        elif self.function_type == 'cloglog':
            X_t_0_trans = np.array(self.cloglog_transform(X_t_0))
        else:
            X_t_0_trans = X_t_0

        PSV_m_3 = tau_true * np.sum(diff * f_mu_t * X_t_0_trans)
        PSV_m_4 = tau_true * np.sum(diff * f_mu_t * W_t_1)

        return np.array([PSV_m_1, PSV_m_2, PSV_m_3, PSV_m_4])

    def compute_scaled_partial_score(self, X_t, W_t, phi_true, tau_true, gamma_true):
        """
        Compute scaled partial score vector, normalizing all but the first 
        component by 1/tau.

        Args:
            X_t, W_t: Time series and exogenous covariates.
            phi_true, tau_true, gamma_true: Model parameters.

        Returns:
            np.ndarray: Scaled partial score vector.
        """
        PSV_m = self.compute_partial_score(X_t, W_t, phi_true, tau_true, gamma_true)
        PSV_m[1:] /= tau_true
        return PSV_m

    # ============================================================
    # 4. Simulation utilities
    # ============================================================

    def simulate_with_exogenous(self, m, tau_true, phi_true, gamma_true, mu_0, W_t, random_seed):
        """
        Simulate a Beta time series X_t driven by:
            • AR coefficients phi_true
            • Exogenous covariate W_t
            • Precision tau_true

        Args:
            m (int): Sample size.
            tau_true (float): Beta precision.
            phi_true (Seq[float]): AR parameters.
            gamma_true (float): Exogenous coefficient.
            mu_0 (float): Initial mean for Beta draws.
            W_t (array-like): Exogenous series.
            random_seed (int): RNG seed.

        Returns:
            Tuple[List[float], List[float]]:
                (X_t_post, W_t_used) where X_t_post is the simulated series 
                of length m and W_t_used is the aligned exogenous series.
        """
        p = len(phi_true) - 1
        rng = np.random.default_rng(random_seed)
        alpha_0 = mu_0 * tau_true
        beta_0 = (1 - mu_0) * tau_true
        X_t = list(rng.beta(alpha_0, beta_0, size=p))

        for i in range(m + 100):
            X_tsub = X_t[i:i + p]
            if self.function_type == 'logit':
                hX_tsub = self.logit_transform(X_tsub)
            elif self.function_type == 'cloglog':
                hX_tsub = self.cloglog_transform(X_tsub)
            else:
                hX_tsub = X_tsub

            mu_t = (1 + np.exp(-phi_true[0] 
                               - np.inner(phi_true[1:], hX_tsub) 
                               - W_t[i] * gamma_true)) ** -1

            alpha_t = mu_t * tau_true
            beta_t = (1 - mu_t) * tau_true
            X_t.append(rng.beta(alpha_t, beta_t))

        X_t_post = X_t[99:99 + m]
        W_t_used = list(W_t[99:99 + (m - 1)])
        return X_t_post, W_t_used

    def simulate_X_and_W(self, m, tau_true, phi_true, gamma_true, mu_0, ar_coef, ma_coef, random_seed):
        """
        Simulate an ARMA exogenous process W_t and subsequently simulate X_t.

        Args:
            m (int): Desired sample size.
            tau_true (float): Beta precision.
            phi_true (Seq[float]): AR coefficients.
            gamma_true (float): Exogenous coefficient.
            mu_0 (float): Initial mean.
            ar_coef, ma_coef: ARMA parameters for W_t.
            random_seed (int): RNG seed.

        Returns:
            Tuple[List[float], List[float]]:
                Simulated X_t and aligned W_t.
        """
        AR_object = ArmaProcess(np.array(ar_coef), np.array(ma_coef))
        simulated_W = AR_object.generate_sample(nsample=m + 100,
                                                distrvs=np.random.default_rng(random_seed).standard_normal)
        X_t, W_t = self.simulate_with_exogenous(m, tau_true, phi_true, gamma_true, mu_0, simulated_W, random_seed)
        return X_t, W_t

    # ============================================================
    # 5. Optimization
    # ============================================================

    def objective_partial_score(self, par_vector, *args):
        """
        Objective function for parameter estimation.

        Computes the L³ norm of the scaled partial score vector, used for 
        minimum-distance estimation of parameters.

        Args:
            par_vector (array-like): Parameter vector [tau, phi_1, ..., gamma].
            args: (X_t, W_t, optional_function_type, optional_c)

        Returns:
            float: L3 norm of scaled partial score.
        """
        X_t, W_t = args[0], args[1]
        function_type = args[2]
        c = args[3]

        tau_true = par_vector[0]
        phi_true = par_vector[1:-1]
        gamma_true = par_vector[-1]

        old_ft, old_c = self.function_type, self.c
        self.function_type, self.c = function_type, c
        PSV_m = self.compute_scaled_partial_score(X_t, W_t, phi_true, tau_true, gamma_true)
        self.function_type, self.c = old_ft, old_c

        return np.linalg.norm(PSV_m, ord=3)

    # ============================================================
    # 6. Variance and Wiener processes
    # ============================================================

    def estimate_wiener_covariance(self, X_t, W_t, phi_true, tau_true, gamma_true):
        """
        Estimate the covariance matrix of the asymptotic Wiener process.

        Args:
            X_t, W_t: Pre-change data.
            phi_true, tau_true, gamma_true: Estimated parameters.

        Returns:
            np.ndarray: Estimated covariance matrix Σ.
        """
        G_mat = self.compute_score_matrix(X_t, W_t, phi_true, tau_true, gamma_true)
        m = len(X_t) - 1
        GG_est = (G_mat @ G_mat.T) / m

        if gamma_true == 0:  # reduce dimension when no exogenous effect
            GG_est = GG_est[:-1, :-1]
        return GG_est

    def simulate_wiener_process(self, m, N, Sigma1, Sigma2):
        """
        Simulate a multivariate Wiener process approximation used in 
        change-point threshold computation.

        Args:
            m (int): Training sample size.
            N (float): Ratio n/m of post-change sample length.
            Sigma1 (np.ndarray): Covariance for increments.
            Sigma2 (np.ndarray): Covariance for correction term.

        Returns:
            np.ndarray: Simulated cumulative process of shape (l, N*m).
        """
        l = Sigma1.shape[0]
        rng = np.random.default_rng()

        mu_0 = np.zeros(l)
        W2 = rng.multivariate_normal(mu_0, Sigma2, size=1)
        X = [[] for _ in range(l)]

        for _ in range(int(N * m)):
            x = rng.multivariate_normal(mu_0, Sigma1, size=1)
            for k in range(l):
                X[k].append(x[0][k] - 1 / np.sqrt(m) * W2[0][k])

        cumsum_X = np.cumsum(np.array(X), axis=1) / np.sqrt(m)
        return cumsum_X

    def simulate_weighted_wiener(self, gamma_vector, Sigma, A, m, N):
        """
        Generate γ-weighted Wiener processes for multiple γ values.

        Args:
            gamma_vector (list[float]): List of γ tuning parameters.
            Sigma (np.ndarray): Covariance matrix.
            A (np.ndarray): Weight matrix.
            m (int): Training size.
            N (float): Ratio n/m.

        Returns:
            np.ndarray: Array of shape (len(gamma_vector), N*m) with weighted paths.
        """
        wiener = self.simulate_wiener_process(m, N, Sigma, Sigma).T
        l = wiener.shape[0]
        k = len(gamma_vector)
        result = np.zeros((k, l))

        for ig, gamma in enumerate(gamma_vector):
            Xvals = [
                (1 + (i + 1) / m) ** -2 *
                ((i + 1) / (m + 1 + i)) ** (-2 * gamma) *
                (wiener[i] @ A @ wiener[i])
                for i in range(l)
            ]
            result[ig, :] = Xvals

        return result

    # ============================================================
    # 7. Change-point detection
    # ============================================================

    def sequential_change_detection(self, X_t_post, W_t_post, tau_true, phi_true,
                                    gamma_true, m, gamma_vector, A, c_alpha):
        """
        Perform sequential change-point detection on new observations.

        Args:
            X_t_post (array-like): Post-training data.
            W_t_post (array-like): Corresponding exogenous series.
            tau_true, phi_true, gamma_true: Estimated parameters.
            m (int): Training window size.
            gamma_vector (list[float]): γ tuning parameters.
            A (np.ndarray): Weight matrix.
            c_alpha (np.ndarray): Critical thresholds.

        Returns:
            list[int]: Detected change-point locations (0 if none detected).
        """
        g = len(gamma_vector)
        max_SAS = [0.0] * g
        max_SAS_loc = [0] * g

        if gamma_true == 0:
            G_m = self.compute_score_matrix(X_t_post, W_t_post, phi_true, tau_true, gamma_true)[:-1].T
            S = np.zeros(3)
        else:
            G_m = self.compute_score_matrix(X_t_post, W_t_post, phi_true, tau_true, gamma_true).T
            S = np.zeros(4)

        for j in range(len(X_t_post) - 1):
            S += G_m[j]
            cur = float(S @ A @ S)
            new_vals = [
                (1 + (j + 1) / m) ** -2 *
                ((j + 1) / (m + j + 1)) ** (-2 * gamma) *
                (cur / m)
                for gamma in gamma_vector
            ]
            max_SAS = [max(a, b) for a, b in zip(max_SAS, new_vals)]
            for i in range(g):
                if max_SAS[i] >= c_alpha[1][i] and max_SAS_loc[i] == 0:
                    max_SAS_loc[i] = j

        return [loc + m + 1 if loc > 0 else 0 for loc in max_SAS_loc]

    def detect_change_once(self, X_t, W_t, end_point, gamma_vector, wiener_num=1000):
        """
        Perform one complete change-point detection procedure:

            1. Estimate parameters using first `end_point` observations.
            2. Estimate Wiener covariance.
            3. Simulate critical values c_alpha.
            4. Run weighted sequential test on remaining data.

        Args:
            X_t (array-like): Full data series.
            W_t (array-like): Exogenous covariates.
            end_point (int): End index for training sample.
            gamma_vector (list[float]): γ tuning parameters.
            wiener_num (int): Number of Wiener process simulations.

        Returns:
            Tuple[list[int], np.ndarray]:
                - Detected change points for each γ.
                - Estimated critical thresholds c_alpha.
        """
        X_t_pre, X_t_post = X_t[:end_point + 1], X_t[end_point:]
        W_t_pre, W_t_post = W_t[:end_point], W_t[end_point:]

        given = (X_t_pre, W_t_pre, self.function_type, self.c)
        x0 = np.array([200.0, 0.0, 0.0, 0.0])

        res = optimize.minimize(self.objective_partial_score, x0=x0,
                                args=given, method='BFGS', tol=1e-6)
        par_vector = res.x
        print("Estimated parameters:", np.round(par_vector, 3))

        tau_true = par_vector[0]
        phi_true = par_vector[1:3]
        gamma_true = par_vector[3]

        GG_est = self.estimate_wiener_covariance(X_t_pre, W_t_pre, phi_true, tau_true, gamma_true)
        A = np.linalg.inv(GG_est)
        N = len(X_t_post) / len(X_t_pre)

        sup_output = []
        for _ in range(wiener_num):
            out_gamma = self.simulate_weighted_wiener(gamma_vector, GG_est, A, 1000, N)
            sup_output.append(np.max(out_gamma, axis=1))

        sup_output = pd.DataFrame(sup_output)
        c_alpha = np.percentile(sup_output, [90, 95, 97.5, 99], axis=0, method='nearest')

        cp = self.sequential_change_detection(
            X_t_post, W_t_post, tau_true, phi_true, gamma_true,
            end_point, gamma_vector, A, c_alpha
        )
        return cp, c_alpha