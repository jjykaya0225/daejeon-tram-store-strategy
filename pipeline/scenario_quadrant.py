"""
시나리오별 핵심 후보 선정 (최종발표 기준, 교수님 피드백 반영)

실행:  python pipeline/scenario_quadrant.py [원본]
       (run_pipeline.py → similarity_scoring.py 를 먼저 실행해 둘 것)
결과:  분석결과/17_시나리오별_사분면.csv
       분석결과/figures/17_사분면_A_근거리분산.png, 17_사분면_B_원거리흡수.png

대상: 트램이 지나고 기존점이 없는 29개 동 전체 (군집 필터 없음)
기준선은 모두 이 29곳의 중앙값
  A 근거리 분산형: 기존점까지 4정거장 이하 + 유사도 22.6 이상 → 유사도 순
  B 원거리 흡수형: 기존점에서 2.587km 이상 + 인구 15,519명 이상 + 유사도 22.6 이상 → 인구 순
그림
  A: 가로 = 기존점까지 정거장 수(오른쪽일수록 가까움), 세로 = 유사도
  B: 거리 조건을 만족한 동만 색칠, 가로 = 인구, 세로 = 유사도
  → 두 그림 모두 오른쪽 위가 핵심 후보
군집분석은 후보를 거르지 않고, 핵심 후보가 시장성 군집(0·1·2)에 속하는지 일관성 확인에만 사용
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "분석결과"
FIG = OUT / "figures"
SCORE = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1] in ("원본", "보완") else "보완"
S = f"유사도점수_{SCORE}"

full = pd.read_csv(OUT / "01_분석데이터_26변수.csv", encoding="utf-8-sig")
sim = pd.read_csv(OUT / "16_유사도점수_전체.csv", encoding="utf-8-sig")[["행정동", "군집", S]]
cand = full[(full["트램유무"] == 1) & (full["성심당유무"] == 0)].merge(sim, on="행정동")
assert len(cand) == 29

A_TH = cand["기존점정거장수"].median()          # 4
B_TH = cand["기존점거리_km"].median()           # 2.587
P_TH = cand["인구수"].median()                  # 15,519
S_TH = cand[S].median()                         # 22.6 (보완)
MARKET = {0, 1, 2}                              # 시장성 군집 (상업성 점수 > 0 또는 기존점 포함)


def quad(cond, high, good):
    if cond and high:
        return good
    if cond:
        return "조건은 맞지만 상권이 덜 닮음"
    if high:
        return "상권은 닮았지만 조건 밖"
    return "해당 낮음"


cand["A_조건"] = cand["기존점정거장수"] <= A_TH
cand["B_조건"] = cand["기존점거리_km"] >= B_TH
cand["A_사분면"] = [quad(c, s >= S_TH, "A 핵심 후보") for c, s in zip(cand["A_조건"], cand[S])]
cand["B_사분면"] = [
    "B 조건 밖 (가까움)" if not c else
    "B 핵심 후보" if (p >= P_TH and s >= S_TH) else
    "인구는 많지만 상권이 덜 닮음" if p >= P_TH else
    "상권은 닮았지만 인구 적음" if s >= S_TH else "해당 낮음"
    for c, p, s in zip(cand["B_조건"], cand["인구수"], cand[S])]

a = cand["A_사분면"] == "A 핵심 후보"
b = cand["B_사분면"] == "B 핵심 후보"
cand["A_순위"] = cand[S].where(a).rank(ascending=False, method="min")          # 유사도 순
cand["B_순위"] = cand["인구수"].where(b).rank(ascending=False, method="min")   # 인구 순
cand["시장성군집"] = cand["군집"].isin(MARKET)

COLORS = {"A 핵심 후보": "#d62728", "B 핵심 후보": "#1f4fd6",
          "조건은 맞지만 상권이 덜 닮음": "#f0a030", "인구는 많지만 상권이 덜 닮음": "#f0a030",
          "상권은 닮았지만 조건 밖": "#9a9a9a", "상권은 닮았지만 인구 적음": "#9a9a9a",
          "해당 낮음": "#d0d0d0", "B 조건 밖 (가까움)": "#eeeeee"}


def draw(df, xcol, qcol, xth, title, xlabel, fname, invert, good, note):
    fig, ax = plt.subplots(figsize=(10, 7))
    for q, g in df.groupby(qcol):
        faded = q.startswith("B 조건 밖")
        ax.scatter(g[xcol], g[S], s=40 + g["인구수"] / 300, color=COLORS[q],
                   edgecolor="#bbbbbb" if faded else "k", alpha=.5 if faded else .85,
                   label=q, zorder=2 if faded else 3)
    for _, r in df.iterrows():
        faded = str(r[qcol]).startswith("B 조건 밖")
        ax.annotate(r["행정동"], (r[xcol], r[S]), fontsize=8 if faded else 9,
                    color="#aaaaaa" if faded else "k", xytext=(5, 4), textcoords="offset points")
    ax.axvline(xth + .5 if xcol == "기존점정거장수" else xth, color="k", ls="--", lw=.9)
    ax.axhline(S_TH, color="k", ls="--", lw=.9)
    if invert:
        ax.invert_xaxis()
    x0, x1 = ax.get_xlim(); y0, y1 = ax.get_ylim()
    x1 = x1 + (x1 - x0) * .05                      # 오른쪽 끝 동 이름이 잘리지 않게
    y1 = y1 + (y1 - y0) * .12
    ax.set_xlim(x0, x1); ax.set_ylim(y0, y1)
    ax.text(x1, y1, good, ha="right", va="top", fontsize=10, color=COLORS[qcol[0] + " 핵심 후보"],
            fontweight="bold")
    ax.set_xlabel(xlabel); ax.set_ylabel(f"성심당 입지 유사도 점수 ({SCORE}, 높을수록 닮음)")
    ax.set_title(f"{title}  ({note}, 세로 기준 {S_TH:.1f})", fontsize=11)
    ax.legend(loc="lower left", fontsize=9)
    ax.grid(alpha=.25)
    fig.tight_layout()
    fig.savefig(FIG / fname, dpi=150)
    plt.close(fig)
    print("saved", FIG / fname)


sfx = "" if SCORE == "보완" else "_원본"
draw(cand, "기존점정거장수", "A_사분면", A_TH, "시나리오 A 근거리 분산형",
     "기존점까지 트램 정거장 수 (오른쪽일수록 가까움)", f"17_사분면_A_근거리분산{sfx}.png", True,
     "A 핵심\n(4정거장 이하 + 성심당 입지와 닮음)", f"트램 후보 29곳, 점 크기 = 인구, 가로 기준 ≤ {A_TH:g}정거장")
draw(cand, "인구수", "B_사분면", P_TH, "시나리오 B 원거리 흡수형",
     "동 인구 (오른쪽일수록 흡수할 주민이 많음)", f"17_사분면_B_원거리흡수{sfx}.png", False,
     f"B 핵심\n({B_TH:.3f}km 이상 + 인구 + 유사도)",
     f"색칠 = 기존점에서 {B_TH:.3f}km 이상 {int(cand['B_조건'].sum())}곳, 가로 기준 {P_TH:,.0f}명")

cols = ["자치구", "행정동", "군집", "시장성군집", "기존점정거장수", "기존점거리_km", "인구수", S,
        "A_사분면", "A_순위", "B_사분면", "B_순위"]
res = cand[cols].sort_values(S, ascending=False)
res.to_csv(OUT / f"17_시나리오별_사분면{sfx}.csv", index=False, encoding="utf-8-sig")

print(f"\n기준 (29곳 중앙값): A ≤ {A_TH:g}정거장 · B ≥ {B_TH:.3f}km · 인구 {P_TH:,.0f} · 유사도 {S_TH:.2f} ({SCORE})")
for q, key in (("A", S), ("B", "인구수")):
    g = res[res[f"{q}_사분면"] == f"{q} 핵심 후보"].sort_values(f"{q}_순위")
    print(f"\n[{q} 핵심 후보] {len(g)}곳 ({'유사도' if q == 'A' else '인구'} 순)")
    print(g[["행정동", "기존점정거장수", "기존점거리_km", "인구수", S, "시장성군집"]].to_string(index=False))
core = res[(res["A_사분면"] == "A 핵심 후보") | (res["B_사분면"] == "B 핵심 후보")]
print(f"\n고유 핵심 후보 {len(core)}곳 · 시장성 군집 소속 {int(core['시장성군집'].sum())}곳")
