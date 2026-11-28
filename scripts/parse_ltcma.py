"""Parse the LTCMA 2027 USD table from pdftotext -layout output of PDF pages 68-69.

Usage:
  pdftotext -f 68 -l 68 -layout ltcma-report.pdf p68.txt
  pdftotext -f 69 -l 69 -layout ltcma-report.pdf p69.txt
  python scripts/parse_ltcma.py p68.txt p69.txt
"""
import sys
import re, numpy as np, pandas as pd
names = ["U.S. Inflation","U.S. Cash","U.S. Intermediate Treasuries","U.S. Long Treasuries","TIPS","U.S. Aggregate Bonds","U.S. Securitized","U.S. Short Duration Government/Credit","U.S. Long Duration Government/Credit","U.S. Inv Grade Corporate Bonds","U.S. Long Corporate Bonds","U.S. High Yield Bonds","U.S. Leveraged Loans","World Government Bonds hedged","World Government Bonds","World ex-U.S. Government Bonds hedged","World ex-U.S. Government Bonds","Emerging Markets Sovereign Debt","Emerging Markets Local Currency Debt","Emerging Markets Corporate Bonds","U.S. Muni 1-15 Yr Blend","U.S. Muni High Yield","U.S. Large Cap","U.S. Mid Cap","U.S. Small Cap","Euro Area Large Cap","Japanese Equity","Hong Kong Equity","UK Large Cap","EAFE Equity","Chinese Domestic Equity","Emerging Markets Equity","AC Asia ex-Japan Equity","AC World Equity","U.S. Equity Value Factor","U.S. Equity Momentum Factor","U.S. Equity Quality Factor","U.S. Equity Minimum Volatility Factor","U.S. Equity Dividend Yield Factor","Global Convertible Bonds hedged","Global Core Real Estate","Americas Core Real Estate","European Core Real Estate","Asia Pacific Core Real Estate","U.S. Core Real Estate","U.S. REITs","Commercial Mortgage Loans","Global Core Infrastructure","Global Core Transport","Global Timberland","Commodities","Gold","Private Equity","Venture Capital","Diversified Hedge Funds","Event Driven Hedge Funds","Long Bias Hedge Funds","Relative Value Hedge Funds","Macro Hedge Funds","Direct Lending"]
n=len(names); C=np.full((n,n),np.nan); stats={}
txt=open(sys.argv[1]).read()
num=r'-?\d+\.\d\d'
for i,nm in enumerate(names):
    pat=re.escape(nm)+r'\s+((?:'+num+r'\s*)+)'
    m=[mm for mm in re.finditer(pat,txt)]
    v=None
    for mm in m:
        vv=[float(x) for x in re.findall(num,mm.group(1))]
        if len(vv)==4+min(i,21)+1 or (i>21 and len(vv)==4+22): v=vv;break
    assert v is not None,(i,nm,[len(re.findall(num,mm.group(1))) for mm in m])
    stats[nm]=v[:4]; c=v[4:]
    for j,x in enumerate(c): C[i,j]=C[j,i]=x
L=[l for l in open(sys.argv[2]) if re.match(r'^\s*-?\d\.\d\d',l)]
for k,l in enumerate(L):
    i=22+k; v=[float(x) for x in re.findall(r'-?\d\.\d\d',l)]
    for j,x in enumerate(v): C[i,22+j]=C[22+j,i]=x
assert not np.isnan(C).any(); assert np.allclose(np.diag(C),1)
st=pd.DataFrame(stats,index=["compound_2027","arithmetic_2027","volatility","compound_2026"]).T/100
st.index.name="asset_class"
corr=pd.DataFrame(C,index=names,columns=names)
ev=np.linalg.eigvalsh(C); print("min eig",ev.min())
st.to_csv('data/ltcma_2027_usd_stats.csv'); corr.round(2).to_csv('data/ltcma_2027_usd_corr.csv')
print(st.loc[["U.S. Intermediate Treasuries","U.S. Long Treasuries","U.S. Large Cap","Private Equity","Gold"]])
print(corr.loc["U.S. Large Cap",["U.S. Aggregate Bonds","U.S. High Yield Bonds","Private Equity","Gold","Commodities"]])
