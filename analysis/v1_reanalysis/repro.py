import glob, os, numpy as np, pandas as pd, pymannkendall as mk
import pathlib
D=str(pathlib.Path(__file__).resolve().parents[2]/"data"/"v1_unquoted")
cat={"grey":"Control","cancelled":"Control","theatre":"Control","catalogue":"Control","alright":"Target","alot":"Target","everyday":"Target","gonna":"EyeDialect","kinda":"EyeDialect","yall":"HighID","needs_washed":"Regional"}
def load():
    out={}
    for f in sorted(glob.glob(D+"/*.csv")):
        n=os.path.basename(f).replace(".csv","")
        v,s=n.split("_vs_"); s=s.rsplit("_",1)[0]; 
        df=pd.read_csv(f,index_col=0,parse_dates=True)
        out[v]=df
    return out
data=load()
rows=[]
for v,df in data.items():
    a,b=df.columns[0],df.columns[1]
    share=df[a]/(df[a]+df[b]).replace(0,np.nan)*100
    mm=min(df[a].mean(),df[b].mean())
    def t(s):
        s=s.dropna()
        try: r=mk.hamed_rao_modification_test(s)
        except Exception: r=mk.original_test(s)
        return round(r.slope*12,2), r.p
    s14,p14=t(share[share.index.year>=2014]); s19,p19=t(share[share.index.year>=2019])
    rows.append(dict(pair=f"{a}/{b}",n=len(df),zeros_a=(df[a]==0).sum(),zeros_b=(df[b]==0).sum(),pre14=round(share[share.index.year<2014].mean(),1),last12=round(share.tail(12).mean(),1),s14=s14,p14=round(p14,4),s19=s19,p19=round(p19,4),minor=round(mm,1)))
pd.set_option("display.width",250)
print(pd.DataFrame(rows).to_string(index=False))
# joint-scale diagnostics: max per series, date of last row
for v,df in data.items():
    print(v, df.index.min().date(), df.index.max().date(), "max a/b:",df.iloc[:,0].max(),df.iloc[:,1].max(), "last3:",df.tail(3).values.tolist())
