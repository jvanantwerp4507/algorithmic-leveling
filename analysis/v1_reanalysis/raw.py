import warnings; warnings.filterwarnings("ignore")
import pathlib as _p; exec(open(_p.Path(__file__).with_name("repro.py")).read().split("rows=[]")[0])
for v in ["alright","gonna","yall","alot"]:
    df=data[v]; a,b=df.columns[:2]
    print(f"\n{a} / {b}: annual mean index (a, b, share%)")
    g=df.groupby(df.index.year).mean()
    for y in [2004,2008,2012,2014,2016,2018,2019,2020,2021,2022,2023,2024,2025,2026]:
        print(f"  {y}: {g.loc[y,a]:5.1f} {g.loc[y,b]:5.1f}  {100*g.loc[y,a]/(g.loc[y,a]+g.loc[y,b]):5.1f}")
# Jan-2016 jump check across all pairs: mean abs month-to-month change in raw a around 2016-01 vs typical
print("\nJan-2016 month-over-month change in raw index (Dec15 -> Jan16 -> Feb16):")
for v in ["alright","alot","everyday","gonna","grey","theatre","yall"]:
    df=data[v]; print(f"  {v:9s}", df.loc["2015-12":"2016-02"].values.tolist())
