"""
PPT 범위 밖 추가 분석 (STEP 10~14) — run_pipeline.py 에서 호출

10  주차 여건            공공 주차장(전국주차장정보표준데이터) → 동별 주차면수, 점포·정거장 500m 내 주차면
11  트램 역세권 인구      정거장 반경 500m 안의 인구(면적 가중) → 후보 동의 '걸어서 오는' 잠재 고객
12  미충족 수요          인구 × 기존점까지 거리 → 거리 때문에 성심당을 못 가던 수요의 크기
13  군집 강건성          k=3~6, K-means vs Ward 비교 → 후보지가 군집 설정에 흔들리지 않는지
14  지하철 시간대 패턴    평일·주말 시간대 승하차 → 기존점 인근역의 혼잡 시간과 관광/여가 수요
15  종합 비교표          시나리오 후보에 위 지표를 붙인 최종 의사결정 표
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from shapely.geometry import Point, shape
from shapely.ops import transform, unary_union
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score

import config as C

LAT0, LON0 = 36.35, 127.38
KX, KY = 111.32 * np.cos(np.radians(LAT0)), 110.57          # 위경도 → km (대전 범위에서 오차 <0.5%)
to_km = lambda x, y, z=None: ((np.asarray(x) - LON0) * KX, (np.asarray(y) - LAT0) * KY)
R = C.WALK_RADIUS_KM


def _dong_polys(geo):
    return {int(f["properties"]["adm_cd2"]): transform(to_km, shape(f["geometry"])) for f in geo["features"]}


def _pt(lat, lon):
    x, y = to_km(lon, lat)
    return Point(float(x), float(y))


# ── STEP 10. 주차 ───────────────────────────────────────────
def step10_parking(df, geo, tram, ssd, log, REPORT, OUT, FIG):
    log("STEP 10. [추가] 주차 여건 — 공공 주차장 데이터")
    pk = pd.read_csv(C.PARKING_CSV, encoding="utf-8-sig")
    pk["주차구획수"] = pd.to_numeric(pk["주차구획수"], errors="coerce").fillna(0)
    polys = _dong_polys(geo)
    pts = [_pt(a, b) for a, b in zip(pk["위도"], pk["경도"])]
    pk["행정동코드"] = [next((k for k, p in polys.items() if p.contains(q)), np.nan) for q in pts]
    pk = pk.dropna(subset=["행정동코드"]); pk["행정동코드"] = pk["행정동코드"].astype(int)
    pk["x"], pk["y"] = to_km(pk["경도"], pk["위도"])

    g = pk.groupby("행정동코드").agg(주차장수=("주차구획수", "size"), 공영주차면수=("주차구획수", "sum"))
    df = df.merge(g, left_on="행정동코드", right_index=True, how="left")
    df[["주차장수", "공영주차면수"]] = df[["주차장수", "공영주차면수"]].fillna(0).astype(int)
    df["주차면_1만명당"] = (df["공영주차면수"] / df["인구수"] * 1e4).round(1)

    def spaces_near(lat, lon):
        x, y = to_km(lon, lat)
        return int(pk.loc[np.hypot(pk["x"] - x, pk["y"] - y) <= R, "주차구획수"].sum())

    ssd_rows = [{"점포": s["점포명"], f"반경{int(R*1000)}m_공영주차면": spaces_near(s["위도"], s["경도"])}
                for _, s in ssd.iterrows()]
    tram = tram.copy()
    tram[f"반경{int(R*1000)}m_공영주차면"] = [spaces_near(a, b) for a, b in zip(tram["위도"], tram["경도"])]
    st_sum = tram.groupby("행정동코드")[f"반경{int(R*1000)}m_공영주차면"].max()
    df["정거장주변_공영주차면"] = df["행정동코드"].map(st_sum)

    ssd_tab = pd.DataFrame(ssd_rows)
    ssd_tab.to_csv(OUT / "10_기존점_주변주차.csv", index=False, encoding="utf-8-sig")
    print(ssd_tab.to_string(index=False))
    msg = (f"- 대전 경계 내 공영·부설 주차장 {len(pk)}곳, {int(pk['주차구획수'].sum()):,}면 (출처: 전국주차장정보표준데이터)\n"
           f"- 민영·건물 부설 주차장은 대부분 미포함(예: DCC·도안 신도시 0에 가까움) → '공공 주차 인프라' 지표로 해석\n"
           f"- 동별 변수 추가: 주차장수, 공영주차면수, 주차면_1만명당, 정거장주변_공영주차면(반경 {int(R*1000)}m)")
    print(msg); REPORT.append(msg); REPORT.append("\n" + ssd_tab.to_markdown(index=False))

    fig, ax = plt.subplots(figsize=(9, 5))
    d = df.sort_values("주차면_1만명당", ascending=False).head(25)
    ax.bar(d["행정동"], d["주차면_1만명당"], color=["#D55E00" if t else "#999" for t in d["트램유무"]])
    ax.set_title("인구 1만명당 공영 주차면 상위 25개 동 (주황 = 트램 동)"); ax.tick_params(axis="x", rotation=70)
    fig.tight_layout(); fig.savefig(FIG / "10_주차면_1만명당.png", dpi=150); plt.close(fig)
    return df


# ── STEP 11. 역세권 인구 ─────────────────────────────────────
def step11_catchment(df, geo, tram, log, REPORT, OUT):
    log(f"STEP 11. [추가] 트램 역세권 인구 (정거장 반경 {int(R*1000)}m, 면적 가중)")
    polys = _dong_polys(geo)
    pop = dict(zip(df["행정동코드"], df["인구수"]))
    dens = {k: pop[k] / p.area for k, p in polys.items()}            # 명/km² (동 내 균등 가정)

    def catch(buf):
        return sum(dens[k] * p.intersection(buf).area for k, p in polys.items() if p.intersects(buf))

    tram = tram.copy()
    bufs = {r["번호"]: _pt(r["위도"], r["경도"]).buffer(R, 64) for _, r in tram.iterrows()}
    tram["역세권인구"] = [round(catch(bufs[n])) for n in tram["번호"]]
    dong_buf = tram.groupby("행정동코드")["번호"].apply(lambda s: unary_union([bufs[n] for n in s]))
    df["트램역세권인구"] = df["행정동코드"].map(lambda k: round(catch(dong_buf[k])) if k in dong_buf else 0)
    tram[["번호", "정거장명(가칭)", "행정동", "역세권인구"]].sort_values("역세권인구", ascending=False).to_csv(
        OUT / "11_정거장별_역세권인구.csv", index=False, encoding="utf-8-sig")
    top = tram.sort_values("역세권인구", ascending=False).head(8)
    msg = ("- 정거장 반경 내 인구 = Σ(동 인구밀도 × 원과 동 경계의 교집합 면적)\n"
           f"- 역세권 인구 상위: " + ", ".join(f"{r['정거장명(가칭)']}({r['역세권인구']:,})" for _, r in top.iterrows()))
    print(msg); REPORT.append(msg)
    return df


# ── STEP 12. 미충족 수요 ─────────────────────────────────────
def step12_unmet(df, log, REPORT):
    log("STEP 12. [추가] 미충족 수요 지수 (인구 × 기존점 거리)")
    df["미충족수요"] = (df["인구수"] * df["기존점거리_km"] / 1e4).round(1)       # 단위: 만명·km
    df["미충족수요_순위"] = df["미충족수요"].rank(ascending=False).astype(int)
    t = df[df["트램유무"] == 1].sort_values("미충족수요", ascending=False).head(8)
    msg = ("- 거리가 멀수록, 인구가 많을수록 '가까운 성심당이 없어 생기지 못한 수요'가 크다고 봄 (시나리오 B 근거)\n"
           "- 트램 동 상위: " + ", ".join(f"{r['행정동']}({r['미충족수요']})" for _, r in t.iterrows()))
    print(msg); REPORT.append(msg)
    return df


# ── STEP 13. 강건성 ─────────────────────────────────────────
def step13_robust(df, Xs, cand_fn, log, REPORT, OUT):
    log("STEP 13. [추가] 군집 강건성 — k·알고리즘이 바뀌어도 후보가 유지되는가")
    Z = linkage(Xs, method="ward")
    rows, hits = [], {}
    for k in range(3, 7):
        km = KMeans(n_clusters=k, n_init=50, random_state=C.RANDOM_STATE).fit_predict(Xs)
        wd = fcluster(Z, k, criterion="maxclust")
        rows.append({"k": k, "KMeans-Ward 일치도(ARI)": round(adjusted_rand_score(km, wd), 3)})
        for lab_name, lab in [("KMeans", km), ("Ward", wd)]:
            for n in cand_fn(lab):
                hits[n] = hits.get(n, 0) + 1
    ari = pd.DataFrame(rows)
    stab = (pd.Series(hits, name="후보포함횟수").div(8).round(2).rename("후보유지율(8개 설정)")
            .sort_values(ascending=False).rename_axis("행정동").reset_index())
    ari.to_csv(OUT / "13_군집일치도.csv", index=False, encoding="utf-8-sig")
    stab.to_csv(OUT / "13_후보유지율.csv", index=False, encoding="utf-8-sig")
    print(ari.to_string(index=False)); print(stab.head(20).to_string(index=False))
    msg = ("- 8개 설정(k=3~6 × K-means/Ward)에서 '시장성 군집 & 트램 & 기존점 없음' 후보에 들어간 비율\n"
           "- 유지율 1.0 = 어떤 설정에서도 후보 → 결론이 군집 설정에 의존하지 않음")
    print(msg); REPORT.append(msg); REPORT.append("\n" + ari.to_markdown(index=False))
    return df.merge(stab, on="행정동", how="left").fillna({"후보유지율(8개 설정)": 0})


# ── STEP 14. 지하철 시간대 ───────────────────────────────────
def step14_subway(log, REPORT, OUT, FIG):
    log("STEP 14. [추가] 지하철 시간대 패턴 — 기존점 인근역 혼잡 시간·주말 수요")
    s = pd.read_csv(C.SUBWAY_CSV, encoding="cp949")
    hours = [c for c in s.columns if c.endswith("시")]
    s["날짜"] = pd.to_datetime(s["날짜"]); s["주말"] = s["날짜"].dt.dayofweek >= 5
    s["합계"] = s[hours].sum(axis=1)
    daily = s.groupby(["역명", "주말", "날짜"])["합계"].sum().groupby(["역명", "주말"]).mean().unstack()
    daily.columns = ["평일_일평균", "주말_일평균"]
    daily["주말/평일"] = daily["주말_일평균"] / daily["평일_일평균"]
    daily = daily.round({"평일_일평균": 0, "주말_일평균": 0, "주말/평일": 2}).sort_values("주말/평일", ascending=False)
    daily.to_csv(OUT / "14_역별_주말평일비.csv", encoding="utf-8-sig")
    print(daily.to_string())

    focus = [n for n in C.STORE_STATIONS if n in s["역명"].unique()]
    prof = s[s["역명"].isin(focus)].groupby(["주말", "날짜"])[hours].sum().groupby("주말").mean()
    allp = s.groupby(["주말", "날짜"])[hours].sum().groupby("주말").mean()
    fig, ax = plt.subplots(figsize=(11, 4.5))
    for wk, ls in [(False, "-"), (True, "--")]:
        ax.plot(hours, prof.loc[wk] / prof.loc[wk].sum(), ls, color="#D55E00", label=f"기존점 인근역({'·'.join(focus)}) {'주말' if wk else '평일'}")
        ax.plot(hours, allp.loc[wk] / allp.loc[wk].sum(), ls, color="#777", label=f"전체 역 {'주말' if wk else '평일'}")
    ax.set_ylabel("시간대 비중"); ax.tick_params(axis="x", rotation=60); ax.legend(fontsize=8)
    ax.set_title("시간대별 승하차 비중 — 기존점 인근역 vs 전체")
    fig.tight_layout(); fig.savefig(FIG / "14_시간대패턴.png", dpi=150); plt.close(fig)

    wk = prof.loc[True]; pk = wk.idxmax()
    msg = (f"- 주말/평일 비율이 높은 역 = 관광·여가 목적 이동이 많은 역: {', '.join(daily.index[:4])}\n"
           f"- 기존점 인근역({'·'.join(focus)}) 주말 피크: {pk} → 이 시간대가 기존점 혼잡 시간과 겹칠 가능성\n"
           "- 그림: figures/14_시간대패턴.png")
    print(msg); REPORT.append(msg); REPORT.append("\n" + daily.to_markdown())


# ── STEP 15. 종합 비교표 ─────────────────────────────────────
def step15_summary(df, cand, A, B, AB, log, REPORT, OUT):
    log("STEP 15. [추가] 시나리오 후보 종합 비교표")
    lab = {**{n: "A 근거리분산" for n in A["행정동"]}, **{n: "B 원거리흡수" for n in B["행정동"]},
           **{n: "A·B 경계" for n in AB["행정동"]}}
    cols = ["행정동", "자치구", "기존점정거장수", "기존점거리_km", "인구수", "트램역세권인구",
            "미충족수요", "전체점포수", "제과점_1만명당",
            "후보유지율(8개 설정)", "참고_시장성지수"]
    t = df[df["행정동"].isin(lab)].copy(); t.insert(0, "시나리오", t["행정동"].map(lab))
    t = t.sort_values(["시나리오", "참고_시장성지수"], ascending=[True, False])[["시나리오"] + cols]
    t.to_csv(OUT / "15_후보_종합비교.csv", index=False, encoding="utf-8-sig")
    print(t.to_string(index=False))
    REPORT.append("- 해석 가이드: 역세권인구↑(차 없이 올 고객), 미충족수요↑(B 근거), 제과점 포화도↓(경쟁), "
                  "후보유지율 1.0 이 안정적")
    REPORT.append("\n" + t.to_markdown(index=False))
    return t
