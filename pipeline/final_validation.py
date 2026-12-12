"""
최종발표 부록 2·4 검증 분석

실행:  python pipeline/final_validation.py   (scenario_quadrant.py 먼저)
결과:  분석결과/20_B기준_민감도.csv   (부록 2: B 기준을 바꿔도 대표 후보가 유지되는지)
       분석결과/21_기준프로파일_점검.csv (부록 4: 성심당 4개 동 중 한 곳씩 빼기, 가장 닮은 점포 1곳 기준)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.preprocessing import StandardScaler

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "분석결과"
COLS = ["인구밀도", "점포_1만명당", "카페_1만명당", "제과점_1만명당", "평균업력_년", "일평균승하차량"]
LOG = ["점포_1만명당", "카페_1만명당", "제과점_1만명당", "일평균승하차량"]

# ── 공통: 반올림하지 않은 유사도 (similarity_scoring.py 보완 버전과 같은 계산) ──
base = pd.read_csv(ROOT / "대전_행정동_분석데이터.csv", encoding="utf-8-sig")
V = base[COLS].fillna(0).copy(); V[LOG] = np.log1p(V[LOG])
X = StandardScaler().fit_transform(V)
store = base.index[base["성심당유무"] == 1]
names = base["행정동"]
score = lambda ref: pd.Series(100 / (1 + np.linalg.norm(X - ref, axis=1)), index=names)

avg = score(X[store].mean(axis=0))

# ── 부록 2: B 기준 민감도 ─────────────────────────────────────────
q = pd.read_csv(OUT / "17_시나리오별_사분면.csv", encoding="utf-8-sig")
q0 = pd.read_csv(OUT / "17_시나리오별_사분면_원본.csv", encoding="utf-8-sig")[["행정동", "유사도점수_원본"]]
fin = pd.read_csv(OUT / "대전트램 데이터셋_최종본.csv", encoding="utf-8-sig")[["행정동", "참고_시장성지수", "트램역세권인구"]]
q = q.merge(q0, on="행정동").merge(fin, on="행정동")
q["유사도_정밀"] = q["행정동"].map(avg)          # 동점(19.6 등)을 가르려고 반올림 전 값 사용
S = "유사도_정밀"
B = q[q["기존점거리_km"] >= q["기존점거리_km"].median()]          # 거리 조건 (2.587km 이상) 15곳
md = q.median(numeric_only=True)


def pick(mask, by="인구수"):
    return " · ".join(B[mask].sort_values(by, ascending=False)["행정동"])


rows = [
    ("채택: 인구 × 유사도, 29곳 중앙값", pick((B["인구수"] >= md["인구수"]) & (B[S] >= md[S]))),
    ("기준선을 B 15곳 중앙값으로", pick((B["인구수"] >= B["인구수"].median()) & (B[S] >= B[S].median()))),
    ("상권 축을 참고 시장성 지수로 (29곳 중앙값)",
     pick((B["인구수"] >= md["인구수"]) & (B["참고_시장성지수"] >= md["참고_시장성지수"]))),
    ("상권 축을 참고 시장성 지수 0 이상으로", pick((B["인구수"] >= md["인구수"]) & (B["참고_시장성지수"] >= 0))),
    ("수요 축을 역세권 인구로",
     pick((B["트램역세권인구"] >= md["트램역세권인구"]) & (B[S] >= md[S]), "트램역세권인구")),
    ("이전 방식: 유사도만 (시장성 군집 20곳)", pick(B["시장성군집"] & (B[S] >= md[S]), S)),
    (f"log 변환 전 원본 점수 (기준 {md['유사도점수_원본']:.1f})",
     pick((B["인구수"] >= md["인구수"]) & (B["유사도점수_원본"] >= md["유사도점수_원본"]))),
]
sens = pd.DataFrame(rows, columns=["기준", "B 핵심 후보"])
for d in ("관저2동", "온천2동"):
    sens[f"{d} 유지"] = sens["B 핵심 후보"].str.contains(d)
sens.to_csv(OUT / "20_B기준_민감도.csv", index=False, encoding="utf-8-sig")
print("[부록 2] B 기준 민감도"); print(sens.to_string(index=False))

# ── 부록 4: 기준 프로파일 점검 ─────────────────────────────────────
out = []
for i in store:                                           # 한 곳씩 빼고 나머지 3곳 평균 기준
    s = score(X[[j for j in store if j != i]].mean(axis=0))
    out.append({"구분": "한 곳 빼기", "행정동": names[i],
                "순위(82개 동 중)": int(s.rank(ascending=False, method="min")[names[i]])})
D = np.stack([np.linalg.norm(X - X[i], axis=1) for i in store], axis=1)
near = pd.Series(100 / (1 + D.min(axis=1)), index=names)
who = pd.Series(names[store].values[D.argmin(axis=1)], index=names)
pool = base[(base["트램유무"] == 1) & (base["성심당유무"] == 0)]["행정동"]
ra, rn = avg[pool].rank(ascending=False, method="min"), near[pool].rank(ascending=False, method="min")
rho = spearmanr(avg[pool], near[pool])[0]
for d in ("둔산1동", "온천2동", "자양동", "도안동", "관저2동"):
    out.append({"구분": "기준 방식 비교", "행정동": d, "4개 동 평균 순위(29곳)": int(ra[d]),
                "가장 닮은 점포 1곳 순위(29곳)": int(rn[d]), "가장 닮은 점포": who[d]})
chk = pd.DataFrame(out)
chk.to_csv(OUT / "21_기준프로파일_점검.csv", index=False, encoding="utf-8-sig")
print("\n[부록 4] 기준 프로파일 점검"); print(chk.fillna("").to_string(index=False))
print(f"두 방식의 순위 상관 (29곳): spearman {rho:.3f}, pearson {avg[pool].corr(near[pool]):.3f}")
