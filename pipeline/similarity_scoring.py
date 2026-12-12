"""
성심당 입지 유사도 스코어링

실행:  python pipeline/similarity_scoring.py   (run_pipeline.py 를 먼저 한 번 실행해 둘 것)
결과:  분석결과/16_유사도점수_전체.csv, 분석결과/16_유사도점수_트램후보.csv

[원본]  받은 코드 그대로: 6개 변수 표준화 → 성심당 있는 동 평균과의 유클리드 거리 → 점수
[보완]  치우친 변수(1만명당 밀도, 승하차량)에 log1p 를 먼저 적용해 중앙동 같은 극단값의 영향을 줄임
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "분석결과"

cols = ["인구밀도", "점포_1만명당", "카페_1만명당", "제과점_1만명당", "평균업력_년", "일평균승하차량"]
LOG_COLS = ["점포_1만명당", "카페_1만명당", "제과점_1만명당", "일평균승하차량"]


def score(base, log=False):
    """받은 코드와 같은 계산. log=True 이면 LOG_COLS 에 log1p 를 먼저 적용"""
    V = base[cols].fillna(0).copy()
    if log:
        V[LOG_COLS] = np.log1p(V[LOG_COLS])
    X = StandardScaler().fit_transform(V)
    ref = X[base["성심당유무"] == 1].mean(axis=0)          # 성심당 입지 프로파일
    dist = np.linalg.norm(X - ref, axis=1)                 # 유클리드 거리
    return (1 / (1 + dist) * 100).round(1)


base = pd.read_csv(ROOT / "대전_행정동_분석데이터.csv", encoding="utf-8-sig")
base["유사도점수_원본"] = score(base, log=False)
base["유사도점수_보완"] = score(base, log=True)
for c in ("원본", "보완"):
    base[f"순위_{c}"] = base[f"유사도점수_{c}"].rank(ascending=False, method="min").astype(int)

# 기존 분석 결과(시나리오, 군집) 붙이기
cand = pd.read_csv(OUT / "08_후보지_전체.csv", encoding="utf-8-sig")[["행정동", "시나리오"]]
clus = pd.read_csv(OUT / "06_행정동별_군집.csv", encoding="utf-8-sig")[["행정동코드", "군집"]]
base = base.merge(clus, on="행정동코드", how="left").merge(cand, on="행정동", how="left")
fill = pd.Series(np.where(base["트램유무"] == 1, "시장성 군집 아님", "트램 없음"), index=base.index)
base["시나리오"] = base["시나리오"].fillna(fill).replace({"해당없음": "A·B 기준 밖"})
base.loc[base["성심당유무"] == 1, "시나리오"] = "기존점 있음"

show = ["자치구", "행정동", "성심당유무", "트램유무", "군집", "시나리오",
        "유사도점수_원본", "순위_원본", "유사도점수_보완", "순위_보완"]
allv = base.sort_values("유사도점수_보완", ascending=False)[show + cols]
allv.to_csv(OUT / "16_유사도점수_전체.csv", index=False, encoding="utf-8-sig")

tram = base[(base["트램유무"] == 1) & (base["성심당유무"] == 0)].copy()
for c in ("원본", "보완"):
    tram[f"트램후보순위_{c}"] = tram[f"유사도점수_{c}"].rank(ascending=False, method="min").astype(int)
tcols = ["자치구", "행정동", "군집", "시나리오", "유사도점수_원본", "트램후보순위_원본",
         "유사도점수_보완", "트램후보순위_보완"]
tram = tram.sort_values("유사도점수_보완", ascending=False)[tcols]
tram.to_csv(OUT / "16_유사도점수_트램후보.csv", index=False, encoding="utf-8-sig")

print("기준(성심당 있는 동):", ", ".join(base.loc[base["성심당유무"] == 1, "행정동"]))
print("\n[전체 82개 동 TOP10 — 원본 코드]")
print(base.sort_values("유사도점수_원본", ascending=False)[show].head(10).to_string(index=False))
print("\n[전체 82개 동 TOP10 — 보완(log)]")
print(base.sort_values("유사도점수_보완", ascending=False)[show].head(10).to_string(index=False))
print("\n[트램 있고 기존점 없는 29개 동]")
print(tram.to_string(index=False))
rho = base["유사도점수_원본"].corr(base["유사도점수_보완"], method="spearman")
print(f"\n원본-보완 순위 상관(Spearman): {rho:.2f}")
