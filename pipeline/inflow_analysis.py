"""
외부지역 유입인구 분석 (구 단위)

데이터: 국가데이터처 KOBIGS 「통신 모바일 인구이동량 통계」 유입 원자료 (SK텔레콤 기반, 주 단위)
        외지인유입_원자료/유입_시군구_관내외.xlsx  → 시트 '4.지역별 인구이동량_시군구'
정의:   관외 유입 = 그 구(시군구) 밖에 사는 사람이 그 구의 행정동에 와서 30분 이상 머문 건수
        → 대전 다른 구 거주자 + 대전 밖 거주자를 모두 포함 (원자료에서 둘을 나눌 수 없음)

실행:  python pipeline/inflow_analysis.py   (run_pipeline.py 를 먼저 실행해 둘 것)
결과:  분석결과/18_구별_외부유입.csv, 분석결과/18_후보_외부유입.csv, 분석결과/figures/18_구별_외부유입.png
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
SRC = ROOT / "외지인유입_원자료" / "유입_시군구_관내외.xlsx"
GU = ["동구", "중구", "서구", "유성구", "대덕구"]
STORE_GU = {"동구": "대전역점", "중구": "본점", "서구": "롯데대전점", "유성구": "DCC점", "대덕구": ""}

raw = pd.read_excel(SRC, sheet_name="4.지역별 인구이동량_시군구")
d = raw[raw["시도"] == "대전광역시"].copy()
d["연도"] = d["주차구분"].str[:4].astype(int)
weeks = sorted(d["주차구분"].unique())
recent = weeks[-52:]                                  # 최근 52주 (약 1년)
print(f"기간: {weeks[0]} ~ {weeks[-1]} ({len(weeks)}주), 최근 1년: {recent[0]} ~ {recent[-1]}")

base = pd.read_csv(OUT / "01_분석데이터_26변수.csv", encoding="utf-8-sig")
pop = base.groupby("자치구")["인구수"].sum()

r = d[d["주차구분"].isin(recent)].groupby("시군구")[["관내", "관외", "합계"]].mean()
t = pd.DataFrame({
    "주평균_외부유입": r["관외"].round(0).astype(int),
    "주평균_구내이동": r["관내"].round(0).astype(int),
    "외부유입_비율(%)": (r["관외"] / r["합계"] * 100).round(1),
    "인구": pop,
}).reindex(GU)
t["인구1명당_주간외부유입"] = (t["주평균_외부유입"] / t["인구"]).round(2)
t["대전_외부유입_점유율(%)"] = (t["주평균_외부유입"] / t["주평균_외부유입"].sum() * 100).round(1)
y = d.groupby(["연도", "시군구"])["관외"].mean().unstack()
t["2019대비_증감(%)"] = ((t["주평균_외부유입"] / y.loc[2019]) - 1).mul(100).round(1)
t["성심당"] = pd.Series(STORE_GU)
t.index.name = "자치구"
t.to_csv(OUT / "18_구별_외부유입.csv", encoding="utf-8-sig")
print(t.to_string())

# 후보 동에 소속 구 지표 붙이기 (A·B 사분면 결과 기준)
q = pd.read_csv(OUT / "17_시나리오별_사분면.csv", encoding="utf-8-sig")
c = q.merge(t[["인구1명당_주간외부유입", "외부유입_비율(%)", "2019대비_증감(%)"]],
            left_on="자치구", right_index=True)
c = c[["자치구", "행정동", "기존_시나리오", "A_사분면", "B_사분면", "인구1명당_주간외부유입",
       "외부유입_비율(%)", "2019대비_증감(%)"]].sort_values(["인구1명당_주간외부유입", "행정동"], ascending=[False, True])
c.to_csv(OUT / "18_후보_외부유입.csv", index=False, encoding="utf-8-sig")
for s in ("A", "B"):
    core = c[c[f"{s}_사분면"] == f"{s} 핵심 후보"]
    print(f"\n[{s} 핵심 후보의 소속 구]", core.groupby("자치구")["행정동"].apply(", ".join).to_dict())

# 그림: 왼쪽 = 인구 1명당 주간 외부유입, 오른쪽 = 연도별 추세
fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={"width_ratios": [1, 1.25]})
order = t.sort_values("인구1명당_주간외부유입", ascending=True)
cols = ["#C0392B" if g in ("중구", "동구") else "#9bb7d4" for g in order.index]   # 혼잡한 본점·대전역점이 있는 원도심
a1.barh(order.index, order["인구1명당_주간외부유입"], color=cols, height=.6)
for i, (g, v) in enumerate(order["인구1명당_주간외부유입"].items()):
    lab = f"{v:.2f}  (주 {order.loc[g, '주평균_외부유입'] / 1e4:.1f}만 건)"
    a1.text(v + .01, i, lab, va="center", fontsize=10)
a1.set_xlim(0, order["인구1명당_주간외부유입"].max() * 1.55)
a1.set_xlabel("구 인구 1명당 주간 외부 유입 (건)")
a1.set_title("구 밖에서 들어오는 사람: 인구 대비 규모\n(빨강 = 본점·대전역점이 있는 원도심, 최근 1년 평균)", fontsize=11)
yy = y.loc[2019:].reindex(columns=GU) / 1e4
for g in GU:
    a2.plot(yy.index, yy[g], marker="o", lw=2, label=g,
            color={"동구": "#C0392B", "중구": "#E67E22", "서구": "#1F4E79", "유성구": "#7D3C98", "대덕구": "#7F7F7F"}[g])
a2.set_ylabel("주평균 외부 유입 (만 건)")
a2.set_title("연도별 주평균 외부 유입 추이 (2026년은 11월까지)", fontsize=11)
a2.legend(ncol=5, fontsize=9, loc="upper center", bbox_to_anchor=(.5, -.12))
a2.grid(alpha=.3)
fig.tight_layout()
fig.savefig(OUT / "figures" / "18_구별_외부유입.png", dpi=150, bbox_inches="tight")
print("\nsaved", OUT / "figures" / "18_구별_외부유입.png")
print(yy.round(1).to_string())

# 최종 데이터셋에 소속 구의 외부 유입 지표 3개 붙이기 (같은 구의 동은 같은 값)
FINAL = OUT / "대전트램 데이터셋_최종본.csv"
add = t[["주평균_외부유입", "인구1명당_주간외부유입", "2019대비_증감(%)"]].add_prefix("구_")
fin = pd.read_csv(FINAL, encoding="utf-8-sig")
fin = fin.drop(columns=[c for c in add.columns if c in fin.columns]).merge(add, left_on="자치구", right_index=True, how="left")
fin.to_csv(FINAL, index=False, encoding="utf-8-sig")
print("최종 데이터셋:", fin.shape, "추가 열:", list(add.columns))
