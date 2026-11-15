
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
import matplotlib.pyplot as plt

N_WEEKS=52
CAP=.30
RF_ANNUAL=0.0

def optimize_mvo(returns, rf_annual=RF_ANNUAL):
    mu=returns.mean().to_numpy()*52
    cov=returns.cov().to_numpy()*52
    n=len(mu)
    def neg_sharpe(w):
        risk=np.sqrt(max(float(w@cov@w),1e-16))
        return -(float(w@mu)-rf_annual)/risk
    res=minimize(neg_sharpe,np.ones(n)/n,method='SLSQP',bounds=[(0,CAP)]*n,
                 constraints=[{'type':'eq','fun':lambda w: np.sum(w)-1}],
                 options={'maxiter':3000,'ftol':1e-11})
    # SLSQP can report line-search failure at a valid boundary solution.
    # Retry from diversified feasible starting weights and select best feasible solution.
    candidates=[]
    for start in [np.ones(n)/n, *[np.where(np.arange(n)==j, CAP, (1-CAP)/(n-1)) for j in range(n)]]:
        sol=minimize(neg_sharpe,start,method='SLSQP',bounds=[(0,CAP)]*n,
          constraints=[{'type':'eq','fun':lambda w: np.sum(w)-1}],
          options={'maxiter':2000,'ftol':1e-9})
        w=sol.x
        if np.all(np.isfinite(w)) and abs(sum(w)-1)<1e-5 and min(w)>-1e-6 and max(w)<CAP+1e-6:
            candidates.append(w)
    if not candidates:raise RuntimeError('No feasible MVO solution')
    return min(candidates,key=neg_sharpe)

def metrics(w,returns):
    mu=returns.mean().to_numpy()*52
    cov=returns.cov().to_numpy()*52
    ret=float(w@mu)
    vol=float(np.sqrt(w@cov@w))
    return ret,vol,(ret-RF_ANNUAL)/vol if vol else np.nan

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--input',default='train_data.csv')
    parser.add_argument('--output',default='stage3_outputs')
    args=parser.parse_args()
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    df=pd.read_csv(args.input,parse_dates=['date'])
    required={'date','symbol','ret_1w'}
    if not required.issubset(df.columns):raise ValueError('Missing columns: '+str(required-set(df.columns)))
    if df.duplicated(['date','symbol']).any():raise ValueError('Duplicate stock-date rows')
    r=df.pivot(index='date',columns='symbol',values='ret_1w').sort_index()
    if r.isna().any().any():raise ValueError('Missing returns: check data pipeline')
    if r.shape[1]!=10:raise ValueError('Expected exactly 10 assets')
    if len(r)<N_WEEKS:raise ValueError('Not enough weekly observations')
    equal=np.ones(r.shape[1])/r.shape[1]
    weights=[];stats=[]
    for k in range(N_WEEKS,len(r)+1):
        window=r.iloc[k-N_WEEKS:k]
        mvo=optimize_mvo(window)
        date=window.index[-1]
        for name,w in [('Equal Weight',equal),('Historical MVO',mvo)]:
            ret,vol,sharpe=metrics(w,window)
            weights.extend([{'decision_date':date,'strategy':name,'symbol':symbol,'weight':float(weight)} for symbol,weight in zip(r.columns,w)])
            stats.append({'decision_date':date,'strategy':name,'estimated_annual_return':ret,'estimated_annual_volatility':vol,'estimated_sharpe':sharpe})
    pd.DataFrame(weights).to_csv(out/'rolling_portfolio_weights.csv',index=False)
    pd.DataFrame(stats).to_csv(out/'rolling_portfolio_estimates.csv',index=False)
    latest=pd.DataFrame(weights).query('decision_date == @date') if False else pd.DataFrame(weights)
    last=latest[latest.decision_date==latest.decision_date.max()].pivot(index='symbol',columns='strategy',values='weight')
    last.to_csv(out/'latest_training_weights.csv')
    pd.DataFrame(stats).query('decision_date == decision_date.max()').to_csv(out/'latest_training_metrics.csv',index=False)
    ax=last.plot(kind='bar',figsize=(11,5),rot=45)
    ax.set_ylabel('Portfolio weight');ax.set_title('Portfolio weights at final training date (2022-12-26)')
    plt.tight_layout();plt.savefig(out/'portfolio_weights.png',dpi=180);plt.close()
    print('Created Stage 3 results in',out.resolve())
    print(last.round(4).to_string())
    print(pd.DataFrame(stats).tail(2).to_string(index=False))

if __name__=='__main__':main()
