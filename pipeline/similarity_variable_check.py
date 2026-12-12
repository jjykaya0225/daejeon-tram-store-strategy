"""
유사도 변수 민감도 확인 (보조): 6개(본 결과) vs 7개 vs 8개(군집분석과 같은 변수)
대상: 트램 후보 29곳, 핵심 기준은 최종발표와 같음 (A: 4정거장 이하 + 유사도, B: 2.587km 이상 + 인구 + 유사도)
실행:  python pipeline/similarity_variable_check.py   (similarity_scoring.py, scenario_quadrant.py 먼저)
결과:  분석결과/19_유사도_변수비교.csv
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.preprocessing import StandardScaler

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "분석결과"
BASE6 = ["인구밀도", "점포_1만명당", "카페_1만명당", "제과점_1만명당", "평균업력_년", "일평균승하차량"]
LOG = ["점포_1만명당", "카페_1만명당", "제과점_1만명당", "일평균승하차량", "음식점_1만명당"]
SETS = {"6개": BASE6, "7개+인구수": BASE6 + ["인구수"], "7개+음식점": BASE6 + ["음식점_1만명당"],
        "8개": BASE6 + ["인구수", "음식점_1만명당"]}

base = pd.read_csv(OUT / "01_분석데이터_26변수.csv", encoding="utf-8-sig")
def score(cols):
    V = base[cols].fillna(0).copy()
    lc = [c for c in LOG if c in cols]; V[lc] = np.log1p(V[lc])
    X = StandardScaler().fit_transform(V)
    ref = X[base["성심당유무"] == 1].mean(axis=0)
    return pd.Series((100 / (1 + np.linalg.norm(X - ref, axis=1))).round(1), index=base["행정동"])

q = pd.read_csv(OUT / "17_시나리오별_사분면.csv", encoding="utf-8-sig")
pb = base[(base["트램유무"] == 1) & (base["성심당유무"] == 0)]; pool = pb["행정동"]
condA = q.set_index("행정동")["기존점정거장수"] <= pb["기존점정거장수"].median()      # 4
condB = q.set_index("행정동")["기존점거리_km"] >= pb["기존점거리_km"].median()        # 2.587 (반올림 2.59)
popB = q.set_index("행정동")["인구수"] >= pb["인구수"].median()                       # 15,519 (최종발표 B 인구 기준)
res = q[["자치구", "행정동"]].set_index("행정동")
core = {}
for k, cols in SETS.items():
    s = score(cols); med = s[pool].median()
    res[f"점수_{k}"] = s[res.index]
    res[f"순위_{k}"] = res[f"점수_{k}"].rank(ascending=False, method="min").astype(int)
    hi = res[f"점수_{k}"] >= med
    res[f"A_{k}"] = np.where(condA & hi, "핵심", ""); res[f"B_{k}"] = np.where(condB & popB & hi, "핵심", "")
    core[k] = (set(res.index[condA & hi]), set(res.index[condB & popB & hi]), med)
res.sort_values("점수_6개", ascending=False).to_csv(OUT / "19_유사도_변수비교.csv", encoding="utf-8-sig")

A6, B6, _ = core["6개"]
for k in SETS:
    A, B, med = core[k]
    rho = spearmanr(res["점수_6개"], res[f"점수_{k}"])[0]
    print(f"[{k}] 중앙값 {med:.1f}  순위상관 {rho:.2f}  A핵심 {len(A)} (+{sorted(A-A6)} -{sorted(A6-A)})  B핵심 {len(B)} (+{sorted(B-B6)} -{sorted(B6-B)})")
print(res.sort_values("점수_6개", ascending=False)[[c for c in res if c.startswith("순위")]].head(12).to_string())
print("A1:", {k: res[condA][f"점수_{k}"].idxmax() for k in SETS}, "B1(인구 순):", {k: q.set_index("행정동").loc[list(core[k][1]), "인구수"].idxmax() for k in SETS})
