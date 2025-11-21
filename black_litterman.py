
# black_litterman_full_project.py

import numpy as np
import pandas as pd
import yfinance as yf
from scipy.optimize import minimize
import matplotlib.pyplot as plt
from datetime import datetime

# -------------------------
# User settings
# -------------------------
TICKERS = [
    "AAPL","MSFT","AMZN","GOOGL","META","JPM","JNJ","V","PG","NVDA","HD","DIS","BAC","XOM","PFE"
]  # 15 large-cap tickers

START_DATE = "2019-01-01"   # 5+ years if running in 2025
END_DATE = None             # None means today
RISK_FREE = 0.0175          # annual risk-free rate (example ~1.75%). Adjust as necessary.
DELTA = 2.5                 # risk aversion coefficient (commonly 2-4); can be estimated from data
TAU = 0.025                 # small scalar, often between 0.01 - 0.05

# Optimization settings
DAYS_PER_YEAR = 252

# -------------------------
# Helper functions
# -------------------------
def download_price_data(tickers, start, end=None):
    print("Downloading price data...")
    data = yf.download(tickers, start=start, end=end, progress=False)["Adj Close"]
    # If single ticker, ensure DataFrame
    if isinstance(data, pd.Series):
        data = data.to_frame()
    data = data.dropna(axis=1, how='all')  # drop columns with all NaNs
    return data

def compute_returns_and_stats(price_df):
    # daily returns
    ret = price_df.pct_change().dropna()
    mean_daily = ret.mean()
    cov_daily = ret.cov()
    # annualize
    mean_annual = mean_daily * DAYS_PER_YEAR
    cov_annual = cov_daily * DAYS_PER_YEAR
    return ret, mean_annual, cov_annual

def get_market_caps(tickers):
    metas = {}
    for t in tickers:
        try:
            info = yf.Ticker(t).info
            mc = info.get("marketCap", None)
            so = info.get("sharesOutstanding", None)
            price = info.get("regularMarketPrice", None)
            # If marketCap not available, try compute from price * sharesOutstanding
            if mc is None and price is not None and so is not None:
                mc = price * so
        except Exception as e:
            print(f"Warning: failed to get info for {t}: {e}")
            mc = None
        metas[t] = mc
    return metas

def market_cap_weights(market_caps, tickers):
    # market_caps: dict ticker->marketcap (could be None)
    caps = np.array([market_caps.get(t, None) for t in tickers], dtype=float)
    # If any None or zero, fallback to equal weights
    if np.any(np.isnan(caps)) or np.sum(caps) == 0:
        print("Market caps missing for some tickers - using equal weights fallback.")
        w = np.ones(len(tickers)) / len(tickers)
    else:
        w = caps / np.sum(caps)
    return w

# Reverse optimization: pi = delta * Sigma * w_market
def reverse_optimization(delta, sigma, w_mkt):
    pi = delta * sigma.dot(w_mkt)
    return pi

# Black-Litterman posterior expected returns (classic formulation)
def black_litterman_posterior(pi, sigma, P, Q, tau, Omega):
    # all inputs are numpy arrays, sigma is covariance matrix
    inv_tau_sigma = np.linalg.inv(tau * sigma)
    # compute posterior
    middle = np.linalg.inv(inv_tau_sigma + P.T.dot(np.linalg.inv(Omega)).dot(P))
    rhs = inv_tau_sigma.dot(pi) + P.T.dot(np.linalg.inv(Omega)).dot(Q)
    mu_bl = middle.dot(rhs)
    return mu_bl

# Given expected returns mu and covariance Sigma, compute minimum variance weights for a target return
def minimize_variance_for_target(mu, Sigma, target_return, bounds=(0,1)):
    n = len(mu)
    x0 = np.ones(n) / n
    # objective: portfolio variance
    def obj(w):
        return w.T.dot(Sigma).dot(w)
    # constraints: sum(w)=1, return==target
    cons = [
        {'type': 'eq', 'fun': lambda w: np.sum(w) - 1},
        {'type': 'eq', 'fun': lambda w: w.dot(mu) - target_return}
    ]
    bnds = tuple([bounds]*n)
    res = minimize(obj, x0, method='SLSQP', bounds=bnds, constraints=cons)
    if not res.success:
        print("Min variance optimizer warning:", res.message)
    return res.x

# Maximize Sharpe ratio (long-only) using numeric optimization
def maximize_sharpe(mu, Sigma, rf=0.0, bounds=(0,1)):
    n = len(mu)
    x0 = np.ones(n) / n
    def neg_sharpe(w):
        port_return = w.dot(mu)
        port_vol = np.sqrt(w.T.dot(Sigma).dot(w))
        if port_vol == 0:
            return 1e6
        return - (port_return - rf) / port_vol
    cons = [{'type': 'eq', 'fun': lambda w: np.sum(w) - 1}]
    bnds = tuple([bounds]*n)
    res = minimize(neg_sharpe, x0, method='SLSQP', bounds=bnds, constraints=cons)
    if not res.success:
        print("Sharpe optimization warning:", res.message)
    return res.x

# Efficient frontier by minimizing variance for grid of target returns
def efficient_frontier(mu, Sigma, n_points=50, bounds=(0,1)):
    # target returns grid
    mu_min, mu_max = np.min(mu), np.max(mu)
    targets = np.linspace(mu_min, mu_max, n_points)
    weights = []
    rets = []
    vols = []
    for t in targets:
        try:
            w = minimize_variance_for_target(mu, Sigma, t, bounds)
            port_ret = w.dot(mu)
            port_vol = np.sqrt(w.T.dot(Sigma).dot(w))
            weights.append(w)
            rets.append(port_ret)
            vols.append(port_vol)
        except Exception as e:
            # skip points that fail
            continue
    return np.array(rets), np.array(vols), np.array(weights)

# -------------------------
# Main pipeline
# -------------------------
def run_pipeline(tickers=TICKERS, start=START_DATE, end=END_DATE,
                 risk_free=RISK_FREE, delta=DELTA, tau=TAU):
    # 1) Download prices
    price_df = download_price_data(tickers, start, end)
    print(f"Downloaded {price_df.shape[1]} tickers, {price_df.shape[0]} rows.")
    tickers_present = list(price_df.columns)
    # 2) Returns and statistics
    ret_df, mu_annual, sigma_annual = compute_returns_and_stats(price_df)
    mu = mu_annual.loc[tickers_present].values
    Sigma = sigma_annual.loc[tickers_present, tickers_present].values
    n = len(tickers_present)
    print("Computed annualized returns and covariance matrix.")
    # 3) Market cap weights
    market_caps = get_market_caps(tickers_present)
    w_mkt = market_cap_weights(market_caps, tickers_present)
    # 4) Reverse optimization: equilibrium returns (pi)
    pi = reverse_optimization(delta, Sigma, w_mkt)
    print("Computed equilibrium (implied) returns (pi).")
    # 5) Define investor views P and Q
    # Example: construct three illustrative views:
    # View 1: AAPL will outperform MSFT by 2% (absolute differential)
    # View 2: NVDA will have 12% expected return (absolute)
    # View 3: Energy group (XOM) outperforms market by 1.5%
    # We'll map to tickers_present indices
    idx = {t: i for i, t in enumerate(tickers_present)}
    # Build P matrix (rows = number of views)
    P = np.zeros((3, n))
    Q = np.zeros(3)
    # View 1: AAPL - MSFT = 0.02 (i.e., AAPL expected > MSFT by 2% absolute)
    if "AAPL" in idx and "MSFT" in idx:
        P[0, idx["AAPL"]] = 1
        P[0, idx["MSFT"]] = -1
        Q[0] = 0.02
    else:
        # fallback: pick first two tickers
        P[0, 0] = 1
        P[0, 1] = -1
        Q[0] = 0.02
    # View 2: NVDA absolute return 0.12
    if "NVDA" in idx:
        P[1, idx["NVDA"]] = 1
        Q[1] = 0.12
    else:
        P[1, 0] = 1
        Q[1] = mu[0]  # fallback
    # View 3: XOM - market (using market portfolio weights) = 0.015
    if "XOM" in idx:
        P[2, idx["XOM"]] = 1
        # Represent market as weighted average: subtract market weights row
        P[2, :] -= w_mkt
        Q[2] = 0.015
    else:
        P[2, 2] = 1
        P[2, :] -= w_mkt
        Q[2] = 0.015
    # 6) Omega: diagonal matrix for view uncertainty
    # Basic choice: Omega = diag(P @ (tau * Sigma) @ P.T) * (1 / confidence)
    # We'll set confidences (higher => more confident, smaller omega)
    confidences = np.array([0.6, 0.5, 0.4])  # values in (0,1]; higher means stronger view
    # Compute base omega diag
    base_omega = np.diag(P.dot(tau * Sigma).dot(P.T))
    # Avoid zero
    base_omega = np.clip(base_omega, 1e-8, None)
    Omega = np.diag(base_omega / confidences)
    # 7) Posterior returns via Black-Litterman
    mu_bl = black_litterman_posterior(pi, Sigma, P, Q, tau, Omega).flatten()
    print("Computed Black-Litterman posterior returns.")
    # 8) Optimization: compute MVO (max Sharpe) using historical mu and Sigma and BL mu
    w_mvo = maximize_sharpe(mu, Sigma, rf=risk_free)
    w_bl = maximize_sharpe(mu_bl, Sigma, rf=risk_free)
    # 9) Portfolio stats
    def portfolio_stats(w, mu_vec, Sigma_mat):
        ret = w.dot(mu_vec)
        vol = np.sqrt(w.T.dot(Sigma_mat).dot(w))
        sharpe = (ret - risk_free) / vol if vol > 0 else np.nan
        return {'return': ret, 'vol': vol, 'sharpe': sharpe}
    stats_market = portfolio_stats(w_mkt, mu, Sigma)
    stats_mvo = portfolio_stats(w_mvo, mu, Sigma)
    stats_bl = portfolio_stats(w_bl, mu_bl, Sigma)
    # 10) Efficient frontier for both sets of expected returns (historical MVO and BL)
    rets_mvo, vols_mvo, weights_mvo = efficient_frontier(mu, Sigma, n_points=40)
    rets_bl, vols_bl, weights_bl = efficient_frontier(mu_bl, Sigma, n_points=40)
    print("Computed efficient frontiers.")
    # Prepare DataFrames for output
    df_weights = pd.DataFrame({
        'ticker': tickers_present,
        'market_cap_weight': w_mkt,
        'mvo_weight': w_mvo,
        'bl_weight': w_bl
    }).set_index('ticker')
    df_stats = pd.DataFrame({
        'portfolio': ['market_cap', 'mvo_on_hist_mu', 'bl_on_bl_mu'],
        'return': [stats_market['return'], stats_mvo['return'], stats_bl['return']],
        'vol': [stats_market['vol'], stats_mvo['vol'], stats_bl['vol']],
        'sharpe': [stats_market['sharpe'], stats_mvo['sharpe'], stats_bl['sharpe']]
    })
    # Return lots of objects for analysis and plotting
    results = {
        'tickers': tickers_present,
        'price': price_df,
        'returns': ret_df,
        'mu_hist': mu,
        'Sigma': Sigma,
        'w_market': w_mkt,
        'pi': pi,
        'P': P,
        'Q': Q,
        'Omega': Omega,
        'mu_bl': mu_bl,
        'w_mvo': w_mvo,
        'w_bl': w_bl,
        'weights_df': df_weights,
        'stats_df': df_stats,
        'ef_hist': (rets_mvo, vols_mvo, weights_mvo),
        'ef_bl': (rets_bl, vols_bl, weights_bl)
    }
    return results

# -------------------------
# Plotting and Reporting
# -------------------------
def plot_efficient_frontier(rets1, vols1, rets2=None, vols2=None):
    plt.figure(figsize=(8,6))
    plt.plot(vols1, rets1, label='Efficient Frontier (historical mu)')
    if rets2 is not None and vols2 is not None:
        plt.plot(vols2, rets2, label='Efficient Frontier (Black-Litterman mu)')
    plt.xlabel('Volatility (Std Dev)')
    plt.ylabel('Expected Return')
    plt.title('Efficient Frontier Comparison')
    plt.legend()
    plt.grid(True)
    plt.show()

def plot_weights_comparison(weights_df):
    ax = weights_df[['market_cap_weight','mvo_weight','bl_weight']].plot(kind='bar', figsize=(12,5))
    plt.title('Portfolio Weight Comparison')
    plt.ylabel('Weight')
    plt.tight_layout()
    plt.show()

def show_top_holdings(weights_df, top_n=10):
    print("\nTop holdings by Market Cap weight:")
    print(weights_df['market_cap_weight'].sort_values(ascending=False).head(top_n))
    print("\nTop holdings by Black-Litterman weight:")
    print(weights_df['bl_weight'].sort_values(ascending=False).head(top_n))

# -------------------------
# Run
# -------------------------
if _name_ == "_main_":
    results = run_pipeline()
    print("\nWeights table:")
    print(results['weights_df'].round(4))
    print("\nPortfolio stats:")
    print(results['stats_df'].round(4))
    # plots
    ef_hist = results['ef_hist']
    ef_bl = results['ef_bl']
    plot_efficient_frontier(ef_hist[0], ef_hist[1], ef_bl[0], ef_bl[1])
    plot_weights_comparison(results['weights_df'])
    show_top_holdings(results['weights_df'])
