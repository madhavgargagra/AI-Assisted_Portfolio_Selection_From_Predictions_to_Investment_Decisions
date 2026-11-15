"""Stage 3 traditional portfolio benchmarks.

Usage:
 python stage3_benchmark_updated.py --input train_data.csv
 python stage3_benchmark_updated.py --input train_data.csv --market-caps historical_market_caps.csv

Market cap CSV columns: date,symbol,market_cap (positive currency units, same currency).
Dates represent when the cap value was publicly observable, not a later download date.
At each decision date, the latest value on or before that date is used (no lookahead).
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
import matplotlib.pyplot as plt

N_WEEKS = 52
CAP = 0.30
RF_ANNUAL = 0.0  # provisional; agree risk-free rate with team

def optimize_mvo(returns, rf_annual=RF_ANNUAL):
    mu = returns.mean().to_numpy() * 52
    cov = returns.cov().to_numpy() * 52
    n = len(mu)
    def neg_sharpe(w):
        risk = np.sqrt(max(float(w @ cov @ w), 1e-16))
        return -(float(w @ mu) - rf_annual) / risk
    starts = [np.ones(n)/n]
    starts += [np.where(np.arange(n)==j, CAP, (1-CAP)/(n-1)) for j in range(n)]
    candidates=[]
    for start in starts:
        sol = minimize(neg_sharpe, start, method='SLSQP', bounds=[(0,CAP)]*n,
                       constraints=[{'type':'eq','fun':lambda w: np.sum(w)-1}],
                       options={'maxiter':2000,'ftol':1e-9})
        w = sol.x
        if (np.all(np.isfinite(w)) and abs(w.sum()-1)<1e-5 and
            w.min()>-1e-6 and w.max()<CAP+1e-6):
            candidates.append(w)
    if not candidates:
        raise RuntimeError('No feasible MVO solution')
    return min(candidates,key=neg_sharpe)

def capped_inverse_market_cap(caps):
    """Allocate proportional to 1/market_cap subject to 30% cap and full investment."""
    caps=np.asarray(caps,dtype=float)
    if not np.isfinite(caps).all() or (caps<=0).any():
        raise ValueError('Market caps must be positive and finite')
    n=len(caps)
    if n*CAP<1-1e-10:
        raise ValueError('Weight cap makes full allocation impossible')
    score=1/caps
    w=np.zeros(n)
    active=np.ones(n,dtype=bool)
    remaining=1.0
    while active.any():
        proposed=remaining*score[active]/score[active].sum()
        idx=np.where(active)[0]
        exceed=proposed>CAP+1e-12
        if not exceed.any():
            w[idx]=proposed
            break
        capped_idx=idx[exceed]
        w[capped_idx]=CAP
        active[capped_idx]=False
        remaining=1-w.sum()
    if abs(w.sum()-1)>1e-8 or (w>CAP+1e-8).any():
        raise RuntimeError('Invalid inverse-market-cap weights')
    return w

def metrics(w,returns):
    mu=returns.mean().to_numpy()*52
    cov=returns.cov().to_numpy()*52
    ret=float(w@mu)
    vol=float(np.sqrt(max(w@cov@w,0)))
    return ret,vol,(ret-RF_ANNUAL)/vol if vol>0 else np.nan

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--input',default='train_data.csv')
    parser.add_argument('--output',default='stage3_outputs')
    parser.add_argument('--market-caps',default=None,help='Optional CSV: date,symbol,market_cap')
    args=parser.parse_args()
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    df=pd.read_csv(args.input,parse_dates=['date'])
    required={'date','symbol','ret_1w'}
    if not required.issubset(df.columns):
        raise ValueError('Missing columns: '+str(required-set(df.columns)))
    if df.duplicated(['date','symbol']).any():
        raise ValueError('Duplicate stock-date rows')
    r=df.pivot(index='date',columns='symbol',values='ret_1w').sort_index()
    if r.isna().any().any():
        raise ValueError('Missing returns: check data pipeline')
    if r.shape[1]!=10 or len(r)<N_WEEKS:
        raise ValueError('Expected 10 assets and at least 52 weekly observations')
    caps=None
    if args.market_caps:
        caps=pd.read_csv(args.market_caps,parse_dates=['date'])
        needed={'date','symbol','market_cap'}
        if not needed.issubset(caps.columns):
            raise ValueError('Market-cap CSV needs date,symbol,market_cap')
        if caps.duplicated(['date','symbol']).any():
            raise ValueError('Duplicate market-cap date/symbol records')
        caps=caps.sort_values('date')
        if (caps.market_cap<=0).any() or caps.market_cap.isna().any():
            raise ValueError('Market caps must be positive')
    equal=np.ones(r.shape[1])/r.shape[1]
    weights=[];stats=[]
    for k in range(N_WEEKS,len(r)+1):
        window=r.iloc[k-N_WEEKS:k]
        date=window.index[-1]
        strategies=[('Equal Weight',equal),('Historical MVO',optimize_mvo(window))]
        if caps is not None:
            past=caps[caps.date<=date]
            latest_caps=past.sort_values('date').drop_duplicates('symbol',keep='last').set_index('symbol')
            missing=r.columns.difference(latest_caps.index)
            if len(missing):
                raise ValueError(f'Missing as-of market caps for {date.date()}: {list(missing)}')
            inv=capped_inverse_market_cap(latest_caps.loc[r.columns,'market_cap'].to_numpy())
            strategies.append(('Inverse Market Cap',inv))
        for name,w in strategies:
            ret,vol,sharpe=metrics(w,window)
            weights.extend({'decision_date':date,'strategy':name,'symbol':s,'weight':float(v)}
                           for s,v in zip(r.columns,w))
            stats.append({'decision_date':date,'strategy':name,'estimated_annual_return':ret,
                          'estimated_annual_volatility':vol,'estimated_sharpe':sharpe})
    weight_df=pd.DataFrame(weights)
    stat_df=pd.DataFrame(stats)
    weight_df.to_csv(out/'rolling_portfolio_weights.csv',index=False)
    stat_df.to_csv(out/'rolling_portfolio_estimates.csv',index=False)
    last=weight_df[weight_df.decision_date==weight_df.decision_date.max()].pivot(index='symbol',columns='strategy',values='weight')
    last.to_csv(out/'latest_training_weights.csv')
    latest_metrics=stat_df[stat_df.decision_date==stat_df.decision_date.max()]
    latest_metrics.to_csv(out/'latest_training_metrics.csv',index=False)
    ax=last.plot(kind='bar',figsize=(11,5),rot=45)
    ax.set_ylabel('Portfolio weight')
    ax.set_title(f'Portfolio weights at final training date ({r.index[-1].date()})')
    plt.tight_layout()
    plt.savefig(out/'portfolio_weights.png',dpi=180)
    plt.close()
    print('Created Stage 3 results in',out.resolve())
    print(last.round(4).to_string())
    print(latest_metrics.to_string(index=False))
    if caps is None:
        print('\nNOTE: Inverse Market Cap NOT computed. Provide historical_market_caps.csv via --market-caps.')
    print('\nNOTE: All metrics are in-sample historical estimates, not out-of-sample performance.')

if __name__=='__main__':
    main()
