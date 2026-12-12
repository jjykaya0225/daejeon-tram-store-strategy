"""
군집 요약 그림 (히트맵 대신 발표용)

실행:  python pipeline/cluster_summary_chart.py   (run_pipeline.py 를 먼저 실행해 둘 것)
결과:  분석결과/figures/06_군집별_상업성.png

군집별 상업성 점수(인구, 점포·음식점·카페 밀도, 승하차량의 평균 z-score)를 막대로 보여주고,
0보다 크거나 성심당이 있는 군집 = 시장성 군집(Q2)을 색으로 구분한다.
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

NAMES = {0: "원도심 상업밀집형", 1: "교통거점·중심상업형", 2: "주거·상업 혼합형",
         3: "외곽·노후 주거형", 4: "고밀 순수주거형"}
STORES = {0: "대전역점", 1: "본점", 2: "DCC점·롯데대전점", 3: "", 4: ""}

df = pd.read_csv(OUT / "01_분석데이터_26변수.csv", encoding="utf-8-sig")
cl = pd.read_csv(OUT / "06_행정동별_군집.csv", encoding="utf-8-sig")[["행정동코드", "군집"]]
mk = pd.read_csv(OUT / "07_트램동_시장성.csv", encoding="utf-8-sig")
z = mk.groupby("군집")["군집_상업성z"].first()
df = df.merge(cl, on="행정동코드")
n_all = df.groupby("군집").size()
n_tram = df[df["트램유무"] == 1].groupby("군집").size().reindex(n_all.index, fill_value=0)

order = z.sort_values(ascending=True).index          # 아래 → 위로 점수 높은 순
fig, ax = plt.subplots(figsize=(11, 5.2))
for i, c in enumerate(order):
    market = z[c] > 0 or STORES[c] != ""
    ax.barh(i, z[c], color="#d62728" if market else "#9bb7d4", height=.6, zorder=3)
    lab = f"{z[c]:+.2f}"
    ax.text(z[c] + (.03 if z[c] >= 0 else -.03), i, lab, va="center",
            ha="left" if z[c] >= 0 else "right", fontsize=10, fontweight="bold")
    note = f"전체 {n_all[c]}개 동 · 트램 {n_tram[c]}개 동"
    if STORES[c]:
        note += f" · ★ 성심당 {STORES[c]}"
    ax.text(1.02, i, note, va="center", fontsize=9, transform=ax.get_yaxis_transform())
ax.set_yticks(range(len(order)))
ax.set_yticklabels([f"군집{c}  {NAMES[c]}" for c in order], fontsize=10)
ax.axvline(0, color="k", lw=1)
ax.set_xlim(-1.2, 1.0)
ax.set_xlabel("상업성 점수 (대전 평균 = 0, 오른쪽일수록 장사가 잘될 동네)")
ax.set_title("군집별 상업성: 빨간 군집 = 시장성 군집 (트램 후보를 고르는 범위)", fontsize=12)
ax.grid(axis="x", alpha=.3, zorder=0)
fig.subplots_adjust(left=.22, right=.62)
fig.savefig(OUT / "figures" / "06_군집별_상업성.png", dpi=150)
print("saved", OUT / "figures" / "06_군집별_상업성.png")
print(pd.DataFrame({"상업성z": z, "동수": n_all, "트램동": n_tram}))
