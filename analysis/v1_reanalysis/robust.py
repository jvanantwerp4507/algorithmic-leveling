import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, statsmodels.api as sm, statsmodels.formula.api as smf, pymannkendall as mk
from scipy import stats
import pathlib as _p; exec(open(_p.Path(__file__).with_name("repro.py")).read().split("rows=[]")[0])  # reuse load()
valid=["alright","alot","everyday","gonna","grey","theatre","yall"]
grp={"alright":"Target","alot":"Target","everyday":"Target","gonna":"Target","grey":"Control","theatre":"Control","yall":"HighID"}
S={}
for v in valid:
    df=data[v]; a,b=df.columns[:2]
    S[v]=pd.DataFrame({"a":df[a],"b":df[b]})
    S[v]["share"]=S[v].a/(S[v].a+S[v].b)
    S[v]["lo"]=np.log(S[v].a/S[v].b)         # log-odds
print("== 1. Data checks ==")
for v in valid:
    d=S[v]; print(f"{v:9s} last-month a,b={d.a.iloc[-1]},{d.b.iloc[-1]}  Nov-2026 share={d.share.iloc[-1]*100:.1f} vs prior-3mo {d.share.iloc[-4:-1].mean()*100:.1f}; minor-term mean pre2014={min(d.a[:'2013'].mean(),d.b[:'2013'].mean()):.1f} post2019={min(d.a['2019':].mean(),d.b['2019':].mean()):.1f}")
# 2016 break test on every series: level shift at 2016-01 in the *total* (a+b) and in share
print("\n== 2. Jump at Jan 2016 (mean of 6 mo after - 6 mo before), in raw a and b ==")
for v in valid:
    d=S[v]; pre=d.loc["2015-07":"2015-12"]; post=d.loc["2016-01":"2016-06"]
    print(f"{v:9s} a: {pre.a.mean():5.1f}->{post.a.mean():5.1f}   b: {pre.b.mean():5.1f}->{post.b.mean():5.1f}   share pp: {pre.share.mean()*100:.1f}->{post.share.mean()*100:.1f}")

print("\n== 3. Seasonality: share of variance in log-odds from month-of-year dummies (post-2014) ==")
for v in valid:
    d=S[v]["2014":].copy(); d["m"]=d.index.month; d["t"]=np.arange(len(d))
    r=smf.ols("lo~t+C(m)",d).fit(); r0=smf.ols("lo~t",d).fit()
    print(f"{v:9s} R2 trend only={r0.rsquared:.2f}, +month dummies={r.rsquared:.2f}, F-test months p={r.compare_f_test(r0)[1]:.3g}")

print("\n== 4. Trend in log-odds, deseasonalized, HAC (Newey-West, 12 lags) slope per year + 95% CI ==")
def trend(d,start):
    d=d[start:].copy(); d["m"]=d.index.month; d["t"]=(d.index.year+(d.index.month-1)/12)
    r=smf.ols("lo~t+C(m)",d).fit(cov_type="HAC",cov_kwds={"maxlags":12})
    return r.params["t"],r.conf_int().loc["t"].values,r.pvalues["t"]
res={}
for v in valid:
    for st in ["2014","2019"]:
        b,ci,p=trend(S[v],st); res[(v,st)]=(b,ci,p)
        print(f"{v:9s} from {st}: dlogit/yr={b:+.3f} [{ci[0]:+.3f},{ci[1]:+.3f}] p={p:.3g}")

print("\n== 5. Seasonal Mann-Kendall (Hamed-Rao) on share, post-2019 ==")
for v in valid:
    s=S[v].share["2019":]*100
    r=mk.seasonal_test(s.values,period=12)
    print(f"{v:9s} seasonal MK trend={r.trend:12s} p={r.p:.4f} slope pp/yr={r.slope*12:+.2f}")

print("\n== 6. Estimated single breakpoint in log-odds (grid search, min 36 mo each side, level+slope change), full series ==")
def bp(d):
    y=d.lo.values; t=np.arange(len(y)); best=None
    for k in range(36,len(y)-36):
        X=np.column_stack([np.ones(len(y)),t,(t>=k),(t>=k)*(t-k)])
        r=np.linalg.lstsq(X,y,rcond=None); rss=((y-X@r[0])**2).sum()
        if best is None or rss<best[0]: best=(rss,k)
    X0=np.column_stack([np.ones(len(y)),t]); rss0=((y-X0@np.linalg.lstsq(X0,y,rcond=None)[0])**2).sum()
    return d.index[best[1]], 1-best[0]/rss0
for v in valid:
    print(f"{v:9s} best break: {bp(S[v])[0].strftime('%Y-%m')}  (RSS reduction vs single line {100*bp(S[v])[1]:.0f}%)")

print("\n== 7. Pre-trend: slope 2004-2013 (log-odds/yr, HAC) ==")
for v in valid:
    d=S[v][:"2013"].copy(); d["m"]=d.index.month; d["t"]=d.index.year+(d.index.month-1)/12
    r=smf.ols("lo~t+C(m)",d).fit(cov_type="HAC",cov_kwds={"maxlags":12})
    print(f"{v:9s} {r.params['t']:+.3f}/yr [{r.conf_int().loc['t'][0]:+.3f},{r.conf_int().loc['t'][1]:+.3f}] p={r.pvalues['t']:.3g}")

print("\n== 8. Pair-level inference: post-2019 log-odds slopes, group means (n pairs) ==")
rows=[(v,grp[v],res[(v,'2019')][0]) for v in valid]
g=pd.DataFrame(rows,columns=["pair","grp","slope"]); print(g.round(3).to_string(index=False))
print(g.groupby("grp").slope.agg(["mean","count"]).round(3))
tg=g[g.grp=="Target"].slope.values; cg=g[g.grp=="Control"].slope.values
print("Welch t Targets(n=4) vs Controls(n=2):",stats.ttest_ind(tg,cg,equal_var=False)); print("Mann-Whitney exact p (4 vs 2, min possible =",round(1/15,3),"two-sided ~0.133):",stats.mannwhitneyu(tg,cg).pvalue)

print("\n== 9. Equivalence (TOST) of control post-2019 log-odds slope vs +/-0.05 logit/yr (~1.2 pp/yr at 50%) ==")
for v in ["grey","theatre"]:
    b,ci,p=res[(v,"2019")]; se=(ci[1]-ci[0])/(2*1.96)
    for bound in (0.03,0.05):
        p1=1-stats.norm.cdf((b+bound)/se); p2=stats.norm.cdf((b-bound)/se)
        print(f"{v:8s} bound ±{bound}: slope={b:+.3f}, SE={se:.3f}, TOST p={max(p1,p2):.3f}")
print("\n== 10. DiD: pooled log-odds ~ pair FE + month FE + targets×post-2019 trend, cluster by pair is infeasible (7 clusters) -> HAC by month ==")
L=[]
for v in valid:
    d=S[v].copy(); d["pair"]=v; d["grp"]=grp[v]; d["t"]=d.index.year+(d.index.month-1)/12; d["m"]=d.index.month; L.append(d)
P=pd.concat(L); P=P[P.index>="2014"]; P["post19"]=(P.index>="2019").astype(int)
P["t19"]=np.maximum(P.t-2019,0)
P["target"]=(P.grp=="Target").astype(int)
r=smf.ols("lo~C(pair)+C(pair):t+C(m)+t19+t19:target",P).fit(cov_type="HAC",cov_kwds={"maxlags":12,"groups":None} if False else {"maxlags":12})
print("post-2019 slope change, controls+HighID (t19):",round(r.params["t19"],3),"; extra for Targets (t19:target):",round(r.params["t19:target"],3),"p=",round(r.pvalues["t19:target"],4))
