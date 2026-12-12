"""
대전 트램 × 성심당 수요 분산형 점포 전략 — 분석 파이프라인

실행:  python pipeline/run_pipeline.py
결과:  분석결과/ 폴더 (CSV, 그림, report.md)

STEP 1  데이터 로드 & 검증          (최종 병합 데이터 82 x 21)
STEP 2  파생변수 완성 (분석 변수 26개 = 21 + 파생 5)  음식점 밀도, 기존점까지 거리·정거장 수 등
STEP 3  EDA                          기술통계, 분포, 상관관계
STEP 4  군집 전처리                  log 변환 + 표준화
STEP 5  군집 수 결정                 엘보우 · 실루엣 · 덴드로그램
STEP 6  K-means 군집화 & 군집 프로파일   → 핵심질문 1 (행정동 유형화)
STEP 7  트램 동 시장성 지수          → 핵심질문 2 (트램 지역 시장성)
STEP 8  시나리오 A·B 후보지 선정     → 핵심질문 3 (수요 분산 후보지)
STEP 9  지도 시각화 & 리포트
"""
import json
import os
import sys
import warnings

os.environ.setdefault("OMP_NUM_THREADS", "1")        # Windows KMeans 메모리 경고 방지
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")
warnings.filterwarnings("ignore", category=UserWarning)
import zipfile
from collections import deque

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import PatchCollection
from matplotlib.patches import Polygon as MplPolygon
from scipy.cluster.hierarchy import dendrogram, linkage
from shapely.geometry import shape
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import calinski_harabasz_score, silhouette_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
import config as C

sys.stdout.reconfigure(encoding="utf-8")
plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False
C.OUT.mkdir(exist_ok=True)
FIG = C.OUT / "figures"
FIG.mkdir(exist_ok=True)
REPORT = []          # report.md 에 들어갈 내용


def log(title):
    print(f"\n{'=' * 60}\n{title}\n{'=' * 60}")
    REPORT.append(f"\n## {title}\n")


def haversine(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))


# ───────────────────────────────────────────────────────────
# STEP 1. 로드 & 검증
# ───────────────────────────────────────────────────────────
def step1_load():
    log("STEP 1. 데이터 로드 & 검증")
    df = pd.read_csv(C.MERGED_CSV, encoding="utf-8-sig")
    tram = pd.read_csv(C.TRAM_CSV, encoding="utf-8-sig")
    geo = json.load(open(C.GEOJSON, encoding="utf-8"))

    assert len(df) == 82, f"행정동 수가 82가 아님: {len(df)}"
    assert df["행정동코드"].is_unique
    assert df.isna().sum().sum() == 0, "병합 데이터에 결측 존재"
    assert df["트램정거장수"].sum() == len(tram), "트램 정거장 수 불일치"

    with zipfile.ZipFile(C.SHOP_ZIP) as z, z.open(C.SHOP_MEMBER) as f:
        shop = pd.read_csv(f, encoding="utf-8-sig", low_memory=False,
                           usecols=["상호명", "지점명", "상권업종소분류명", "행정동명", "경도", "위도"])
    ssd = shop[shop["상호명"].str.contains("성심당", na=False)
               & (shop["상권업종소분류명"] != "기타 기술/직업 훈련학원")].copy()   # 제과제빵학원 제외
    ssd["점포명"] = np.where(ssd["상호명"].eq("성심당") & ssd["지점명"].notna(),
                          "성심당" + ssd["지점명"].fillna(""), ssd["상호명"])
    ssd = ssd.reset_index(drop=True)
    assert len(ssd) == df["성심당점포수"].sum(), "성심당 점포 수 불일치"

    msg = (f"- 병합 데이터: {df.shape[0]}개 동 × {df.shape[1]}개 변수, 결측 0\n"
           f"- 트램 정거장: {len(tram)}개, 성심당 점포: {len(ssd)}개 "
           f"({', '.join(ssd['점포명'])})")
    print(msg); REPORT.append(msg)
    return df, tram, geo, ssd


# ───────────────────────────────────────────────────────────
# STEP 2. 파생변수 완성
# ───────────────────────────────────────────────────────────
def build_tram_graph():
    adj = {}
    def link(a, b):
        adj.setdefault(a, set()).add(b); adj.setdefault(b, set()).add(a)
    loop = C.TRAM_LOOP
    for a, b in zip(loop, loop[1:] + loop[:1]):
        link(a, b)
    for br in C.TRAM_BRANCHES:
        for a, b in zip(br, br[1:]):
            link(a, b)
    return adj


def bfs_hops(adj, sources):
    dist = {s: 0 for s in sources}
    q = deque(sources)
    while q:
        u = q.popleft()
        for v in adj[u]:
            if v not in dist:
                dist[v] = dist[u] + 1; q.append(v)
    return dist


def step2_features(df, tram, geo, ssd):
    log("STEP 2. 파생변수 완성 (기존점 거리·정거장 수)")
    df = df.copy()
    # PPT: 음식점 밀도는 카페·제과점과 겹치지 않게 정의
    # (원 데이터의 음식점수 = 상가 '음식' 대분류 전체 → 카페·빵/도넛 포함되어 있으므로 차감)
    df["음식점수_순"] = df["음식점수"] - df["카페수"] - df["제과점수"]
    df["음식점_1만명당"] = (df["음식점수_순"] / df["인구수"] * 1e4).round(2)

    # 동 중심 좌표 (경계 폴리곤 중심점)
    cen = {}
    for f in geo["features"]:
        c = shape(f["geometry"]).centroid
        cen[int(f["properties"]["adm_cd2"])] = (c.y, c.x)
    df["중심_위도"] = df["행정동코드"].map(lambda k: cen[k][0])
    df["중심_경도"] = df["행정동코드"].map(lambda k: cen[k][1])

    # 성심당 점포 → 가장 가까운 트램 정거장
    adj = build_tram_graph()
    assert set(adj) == set(tram["번호"]), "노선 연결망과 정거장 목록 불일치 (config 확인)"
    ssd_station = {}
    for _, s in ssd.iterrows():
        d = haversine(s["위도"], s["경도"], tram["위도"].values, tram["경도"].values)
        i = int(np.argmin(d))
        ssd_station[s["점포명"]] = (int(tram["번호"].iloc[i]), d[i])
        print(f"  {s['점포명']:<14} → {tram['번호'].iloc[i]} {tram['정거장명(가칭)'].iloc[i]} ({d[i]:.2f}km)")
    hops_by_store = {name: bfs_hops(adj, [st]) for name, (st, _) in ssd_station.items()}

    near_store, dist_km, hops, hop_store = [], [], [], []
    for _, r in df.iterrows():
        st = tram[tram["행정동코드"] == r["행정동코드"]]
        pts = list(zip(st["위도"], st["경도"])) if len(st) else [(r["중심_위도"], r["중심_경도"])]
        best = min(((haversine(la, lo, s["위도"], s["경도"]), s["점포명"])
                    for la, lo in pts for _, s in ssd.iterrows()))
        dist_km.append(round(best[0], 3)); near_store.append(best[1])
        if len(st):
            h = min((hops_by_store[n][int(b)], n) for b in st["번호"] for n in hops_by_store)
            hops.append(h[0]); hop_store.append(h[1])
        else:
            hops.append(np.nan); hop_store.append(None)
    names = tram.groupby("행정동코드")["정거장명(가칭)"].apply(", ".join)
    df["트램정거장"] = df["행정동코드"].map(names).fillna("")
    df["최근접성심당"] = near_store
    df["기존점거리_km"] = dist_km
    df["기존점정거장수"] = hops
    df["정거장수기준_성심당"] = hop_store

    # 변수 개수 기준 (PPT·공유 문서와 통일): 분석 변수 26개 = 병합 데이터 21개 + 파생 5개
    added = ["음식점_1만명당", "최근접성심당", "기존점거리_km", "기존점정거장수", "정거장수기준_성심당"]
    helper = ["음식점수_순(음식점_1만명당 계산용 중간값)", "트램정거장(정거장 이름, 표시용)"]
    assert df.shape[1] == 21 + len(added) + len(helper) + 2, "변수 개수 정의 확인 필요"
    msg = (f"- 분석 변수 {21 + len(added)}개 = 병합 데이터 21개 + 파생 {len(added)}개 ({', '.join(added)})\n"
           f"- 그 외 보조 열 {len(helper)}개({', '.join(helper)})와 동 중심 좌표 2개는 변수 개수에서 제외\n"
           f"- 기존점정거장수는 트램 동만 값 존재 (비트램 동 NaN)\n"
           f"- 성심당 인근 정거장: " + ", ".join(f"{k}→{v[0]}({v[1]:.2f}km)" for k, v in ssd_station.items()))
    print(msg); REPORT.append(msg)
    df.to_csv(C.OUT / "01_분석데이터_26변수.csv", index=False, encoding="utf-8-sig")
    return df, ssd_station


# ───────────────────────────────────────────────────────────
# STEP 3. EDA
# ───────────────────────────────────────────────────────────
def step3_eda(df):
    log("STEP 3. 탐색적 데이터 분석 (EDA)")
    num = C.CLUSTER_FEATURES + ["전체점포수", "카페수", "제과점수", "트램정거장수", "기존점거리_km"]
    desc = df[num].describe().T
    desc["왜도"] = df[num].skew()
    desc.round(2).to_csv(C.OUT / "02_기술통계.csv", encoding="utf-8-sig")
    print(desc[["mean", "50%", "max", "왜도"]].round(2).to_string())

    fig, axes = plt.subplots(2, 4, figsize=(16, 7))
    for ax, col in zip(axes.flat, C.CLUSTER_FEATURES):
        ax.hist(df[col], bins=20, color="#4C72B0", edgecolor="white"); ax.set_title(col)
    fig.suptitle("군집 변수 분포 (원자료)"); fig.tight_layout()
    fig.savefig(FIG / "03_변수분포.png", dpi=150); plt.close(fig)

    corr = df[num].corr()
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(num)), num, rotation=60, ha="right"); ax.set_yticks(range(len(num)), num)
    for i in range(len(num)):
        for j in range(len(num)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=7)
    fig.colorbar(im); ax.set_title("상관관계 행렬"); fig.tight_layout()
    fig.savefig(FIG / "03_상관행렬.png", dpi=150); plt.close(fig)

    skewed = desc.index[desc["왜도"].abs() > 1].tolist()
    high = [(a, b, round(corr.loc[a, b], 2)) for i, a in enumerate(num) for b in num[i + 1:]
            if abs(corr.loc[a, b]) >= 0.8]
    msg = (f"- 왜도 |>1| 변수: {', '.join(skewed)} → log 변환 대상\n"
           f"- 고상관(|r|≥0.8) 쌍: {high if high else '없음'}\n"
           f"- 그림: figures/03_변수분포.png, figures/03_상관행렬.png")
    print(msg); REPORT.append(msg)


# ───────────────────────────────────────────────────────────
# STEP 4~6. 군집분석
# ───────────────────────────────────────────────────────────
def step4_preprocess(df):
    log("STEP 4. 군집 전처리 (log1p + 표준화)")
    X = df[C.CLUSTER_FEATURES].copy()
    for c in C.LOG_FEATURES:
        X[c] = np.log1p(X[c])
    Xs = StandardScaler().fit_transform(X)
    msg = f"- 군집 변수 {len(C.CLUSTER_FEATURES)}개: {', '.join(C.CLUSTER_FEATURES)}\n- log1p 적용: {', '.join(C.LOG_FEATURES)}"
    print(msg); REPORT.append(msg)
    return Xs


def step5_choose_k(Xs, df):
    log("STEP 5. 군집 수 결정")
    rows = []
    for k in C.K_RANGE:
        km = KMeans(n_clusters=k, n_init=50, random_state=C.RANDOM_STATE).fit(Xs)
        rows.append({"k": k, "SSE": km.inertia_,
                     "실루엣": silhouette_score(Xs, km.labels_),
                     "CH지수": calinski_harabasz_score(Xs, km.labels_),
                     "최소군집크기": np.bincount(km.labels_).min()})
    ev = pd.DataFrame(rows).round(3)
    ev.to_csv(C.OUT / "05_군집수평가.csv", index=False, encoding="utf-8-sig")
    print(ev.to_string(index=False))

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
    a1.plot(ev["k"], ev["SSE"], "o-"); a1.set_title("엘보우 (SSE)"); a1.set_xlabel("k")
    a2.plot(ev["k"], ev["실루엣"], "o-", color="C1"); a2.set_title("실루엣 계수"); a2.set_xlabel("k")
    fig.tight_layout(); fig.savefig(FIG / "05_엘보우_실루엣.png", dpi=150); plt.close(fig)

    Z = linkage(Xs, method="ward")
    fig, ax = plt.subplots(figsize=(18, 6))
    dendrogram(Z, labels=df["행정동"].tolist(), leaf_font_size=7, ax=ax)
    ax.set_title("Ward 계층적 군집 덴드로그램"); fig.tight_layout()
    fig.savefig(FIG / "05_덴드로그램.png", dpi=150); plt.close(fig)

    if C.K_FINAL:
        k = C.K_FINAL; why = "config 고정값"
    else:
        cand = ev[(ev["k"] >= 3) & (ev["k"] <= 6) & (ev["최소군집크기"] >= 3)]
        k = int(cand.loc[cand["실루엣"].idxmax(), "k"]); why = "k=3~6 중 실루엣 최대 (최소 군집 3개 이상)"
    msg = f"- 선택 k = {k} ({why})\n- 엘보우·덴드로그램과 함께 해석 가능성 확인 후 필요 시 config.K_FINAL 로 고정"
    print(msg); REPORT.append(msg)
    REPORT.append("\n" + ev.to_markdown(index=False))
    return k


def step6_cluster(df, Xs, k):
    log("STEP 6. K-means 군집화 & 군집 프로파일 (핵심질문 1)")
    km = KMeans(n_clusters=k, n_init=100, random_state=C.RANDOM_STATE).fit(Xs)
    df = df.copy()
    # 군집 번호를 '전체점포 밀도' 순으로 정렬해 재현성 있게 부여
    order = pd.Series(Xs[:, C.CLUSTER_FEATURES.index("점포_1만명당")]).groupby(km.labels_).mean().sort_values(ascending=False)
    remap = {old: new for new, old in enumerate(order.index)}
    df["군집"] = [remap[l] for l in km.labels_]

    zdf = pd.DataFrame(Xs, columns=C.CLUSTER_FEATURES); zdf["군집"] = df["군집"]
    zprof = zdf.groupby("군집").mean()

    # 자동 특성 라벨: 표준화 평균이 가장 높은/낮은 변수
    labels = {}
    for c, row in zprof.iterrows():
        hi = row.sort_values(ascending=False).index[:2]; lo = row.sort_values().index[:1]
        labels[c] = f"{'·'.join(hi)} 높음 / {lo[0]} 낮음"
    df["군집특성"] = df["군집"].map(labels)

    prof_cols = C.CLUSTER_FEATURES + ["전체점포수", "카페수", "제과점수"]
    prof = df.groupby("군집")[prof_cols].mean().round(1)
    prof.insert(0, "동수", df.groupby("군집").size())
    prof["트램동비율"] = df.groupby("군집")["트램유무"].mean().round(2)
    prof["성심당점포"] = df.groupby("군집")["성심당점포수"].sum()
    prof["대표동"] = df.groupby("군집")["행정동"].apply(lambda s: ", ".join(s.head(6)))
    prof["자동특성"] = prof.index.map(labels)
    prof.to_csv(C.OUT / "06_군집프로파일.csv", encoding="utf-8-sig")
    print(prof.drop(columns=["대표동"]).to_string())

    # 군집 특성 히트맵
    fig, ax = plt.subplots(figsize=(10, 0.8 * k + 2))
    im = ax.imshow(zprof, cmap="RdBu_r", vmin=-2, vmax=2, aspect="auto")
    ax.set_xticks(range(len(C.CLUSTER_FEATURES)), C.CLUSTER_FEATURES, rotation=40, ha="right")
    ax.set_yticks(range(k), [f"군집{c} (n={n})" for c, n in prof["동수"].items()])
    for i in range(k):
        for j in range(len(C.CLUSTER_FEATURES)):
            ax.text(j, i, f"{zprof.iloc[i, j]:.1f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, label="표준화 평균"); ax.set_title("군집별 특성 (z-score)"); fig.tight_layout()
    fig.savefig(FIG / "06_군집특성_히트맵.png", dpi=150); plt.close(fig)

    # PCA 2D
    pca = PCA(n_components=2).fit(Xs); P = pca.transform(Xs)
    fig, ax = plt.subplots(figsize=(10, 8))
    for c in range(k):
        m = df["군집"] == c
        ax.scatter(P[m, 0], P[m, 1], label=f"군집{c}", s=50, alpha=.8)
    for i, r in df.iterrows():
        mark = "★" if r["성심당유무"] else ("▲" if r["트램유무"] else "")
        ax.annotate(mark + r["행정동"], P[i], fontsize=6.5)
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.0%})")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.0%})")
    ax.set_title("PCA 2차원 군집 분포 (★성심당 동, ▲트램 동)"); ax.legend(); fig.tight_layout()
    fig.savefig(FIG / "06_PCA_군집.png", dpi=150); plt.close(fig)

    df[["행정동코드", "자치구", "행정동", "군집", "군집특성", "트램유무", "성심당유무"]].to_csv(
        C.OUT / "06_행정동별_군집.csv", index=False, encoding="utf-8-sig")
    ssd_clusters = sorted(df.loc[df["성심당유무"] == 1, "군집"].unique().tolist())
    msg = (f"- 성심당 기존점이 속한 군집: {ssd_clusters} (=검증된 '성심당형 상권')\n"
           "- 군집 이름은 히트맵/프로파일을 보고 직접 붙이기 (예: 도심상업형, 대단지주거형, 외곽저밀형)")
    print(msg); REPORT.append(msg)
    REPORT.append("\n" + prof.drop(columns=["대표동"]).to_markdown())
    return df, ssd_clusters, zprof


# ───────────────────────────────────────────────────────────
# STEP 7. 트램 지역 시장성 (PPT 방식: 군집 특성으로 판단)
# ───────────────────────────────────────────────────────────
def step7_market(df, ssd_clusters, zprof):
    log("STEP 7. 트램 지역 시장성 — 군집 특성 기반 (핵심질문 2)")
    df = df.copy()
    # ① 군집별 '시장·상업성' = 시장성 관련 변수의 군집 평균 z-score 평균
    zc = zprof[C.MARKET_FEATURES].mean(axis=1).round(2)
    market_clusters = sorted(set(zc[zc > 0].index) | set(ssd_clusters))
    df["군집_상업성z"] = df["군집"].map(zc)
    df["성심당형군집"] = df["군집"].isin(ssd_clusters).astype(int)
    df["시장성군집"] = df["군집"].isin(market_clusters).astype(int)

    # ② (참고용) 동 단위 가중 지수 — 순위 결정에는 쓰지 않고 동점·해석 보조로만 사용
    score = np.zeros(len(df)); wsum = sum(abs(w) for w in C.MARKET_WEIGHTS.values())
    for col, w in C.MARKET_WEIGHTS.items():
        v = np.log1p(df[col]) if df[col].skew() > 1 else df[col]
        score += w * (v - v.mean()) / v.std()
    df["참고_시장성지수"] = (score / wsum).round(3)

    tram = df[df["트램유무"] == 1].sort_values(["시장성군집", "군집_상업성z", "참고_시장성지수"], ascending=False)
    cols = ["행정동", "자치구", "군집", "군집_상업성z", "시장성군집", "성심당형군집", "성심당유무",
            "트램정거장수", "인구수", "전체점포수", "카페수", "제과점_1만명당", "참고_시장성지수"]
    tram[cols].to_csv(C.OUT / "07_트램동_시장성.csv", index=False, encoding="utf-8-sig")
    print(f"군집별 상업성 z: {zc.to_dict()}  →  시장성 군집 {market_clusters}")
    print(tram[cols].to_string(index=False))

    ct = pd.crosstab(df["군집"], df["트램유무"].map({1: "트램동", 0: "비트램동"}))
    ct["상업성z"] = zc; ct["시장성군집"] = ct.index.isin(market_clusters).astype(int)
    fig, ax = plt.subplots(figsize=(8, 4))
    ct[["트램동", "비트램동"]].plot.bar(stacked=True, ax=ax, color=["#D55E00", "#BBBBBB"], rot=0)
    for i, (c, r) in enumerate(ct.iterrows()):
        ax.text(i, r["트램동"] + r["비트램동"] + .5, f"상업성 {r['상업성z']:+.2f}" + (" ✔" if r["시장성군집"] else ""),
                ha="center", fontsize=9)
    ax.set_title("군집별 트램 동 분포와 상업성 (✔ = 시장성 군집)"); ax.set_ylabel("동 수")
    fig.tight_layout(); fig.savefig(FIG / "07_군집별_트램동.png", dpi=150); plt.close(fig)

    n_ok = int(((tram["시장성군집"] == 1) & (tram["성심당유무"] == 0)).sum())
    msg = (f"- 시장성 판단 변수: {', '.join(C.MARKET_FEATURES)} 의 군집 평균 z\n"
           f"- 군집별 상업성 z: {zc.to_dict()}\n"
           f"- 시장성 군집(상업성 z>0 또는 성심당 기존점 보유): {market_clusters}\n"
           f"- 트램 동 {len(tram)}개 중 시장성 군집 & 기존점 없음: {n_ok}개 → 후보 모집단\n"
           f"- 참고_시장성지수(가중 z)는 동점 정렬·해석 보조용")
    print(msg); REPORT.append(msg)
    REPORT.append("\n" + ct.to_markdown())
    REPORT.append("\n" + tram[cols].to_markdown(index=False))
    return df


# ───────────────────────────────────────────────────────────
# STEP 8. 시나리오 A·B
# ───────────────────────────────────────────────────────────
def step8_scenarios(df):
    log("STEP 8. 시나리오 A·B 후보지 (핵심질문 3)")
    pool = df[(df["트램유무"] == 1) & (df["성심당유무"] == 0)].copy()      # 기준은 트램 동 전체 분포로
    a_th = C.SCENARIO_A_MAX_HOPS if C.SCENARIO_A_MAX_HOPS is not None else pool["기존점정거장수"].median()
    b_th = C.SCENARIO_B_MIN_KM if C.SCENARIO_B_MIN_KM is not None else pool["기존점거리_km"].median()
    cand = pool[pool["시장성군집"] == 1].copy()                            # 후보 = 시장성 군집만

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
    a1.hist(cand["기존점정거장수"], bins=range(0, int(cand["기존점정거장수"].max()) + 2), edgecolor="w")
    a1.axvline(a_th, color="r", ls="--"); a1.set_title(f"기존점까지 정거장 수 (A 기준 ≤ {a_th:g})")
    a2.hist(cand["기존점거리_km"], bins=15, edgecolor="w", color="C1")
    a2.axvline(b_th, color="r", ls="--"); a2.set_title(f"기존점까지 거리 km (B 기준 ≥ {b_th:.2f})")
    fig.tight_layout(); fig.savefig(FIG / "08_시나리오_기준분포.png", dpi=150); plt.close(fig)

    near, far = cand["기존점정거장수"] <= a_th, cand["기존점거리_km"] >= b_th
    cand["시나리오"] = np.select([near & far, near, far],
                              ["A·B 경계", "A 근거리분산", "B 원거리흡수"], default="해당없음")
    cols = ["행정동", "자치구", "군집", "최근접성심당", "기존점거리_km", "기존점정거장수",
            "정거장수기준_성심당", "트램정거장", "지하철역수", "인구수", "전체점포수",
            "제과점_1만명당", "참고_시장성지수"]
    cand = cand.sort_values("참고_시장성지수", ascending=False)
    cand[["시나리오"] + cols].to_csv(C.OUT / "08_후보지_전체.csv", index=False, encoding="utf-8-sig")

    # PPT 판단 변수로 정렬: A = 정거장 수 적을수록, B = 거리 멀수록 (동점은 참고지수)
    # 두 조건을 모두 만족하는 '경계' 동은 따로 보고, A·B 목록은 서로 겹치지 않게
    A = cand[cand["시나리오"] == "A 근거리분산"].sort_values(
        ["기존점정거장수", "참고_시장성지수"], ascending=[True, False]).head(C.TOP_N)
    B = cand[cand["시나리오"] == "B 원거리흡수"].sort_values(
        ["기존점거리_km", "참고_시장성지수"], ascending=[False, False]).head(C.TOP_N)
    AB = cand[cand["시나리오"] == "A·B 경계"]
    with pd.ExcelWriter(C.OUT / "08_시나리오별_TOP후보.xlsx") as w:
        A[cols].to_excel(w, sheet_name="A_근거리분산형", index=False)
        B[cols].to_excel(w, sheet_name="B_원거리흡수형", index=False)
        AB[cols].to_excel(w, sheet_name="AB_경계", index=False)
        cand[["시나리오"] + cols].to_excel(w, sheet_name="후보전체", index=False)
    print(f"[A·B 경계] {', '.join(AB['행정동']) or '없음'}")
    print(f"[A 근거리 분산형] 정거장 수 ≤ {a_th:g}\n" + A[cols].to_string(index=False))
    print(f"\n[B 원거리 흡수형] 거리 ≥ {b_th:.2f}km\n" + B[cols].to_string(index=False))

    # PPT 판단 변수 2개로 그린 시나리오 사분면
    fig, ax = plt.subplots(figsize=(10, 7))
    palette = {"A 근거리분산": "red", "B 원거리흡수": "blue", "A·B 경계": "purple", "해당없음": "grey"}
    for s, g in cand.groupby("시나리오"):
        ax.scatter(g["기존점정거장수"], g["기존점거리_km"], s=40 + g["인구수"] / 300,
                   color=palette[s], alpha=.6, edgecolor="k", label=s)
    for _, r in cand.iterrows():
        ax.annotate(r["행정동"], (r["기존점정거장수"], r["기존점거리_km"]), fontsize=8,
                    xytext=(4, 3), textcoords="offset points")
    ax.axvline(a_th + .5, color="r", ls="--", lw=.8); ax.axhline(b_th, color="b", ls="--", lw=.8)
    ax.set_xlabel("기존점까지 트램 정거장 수 (시나리오 A 판단 변수)")
    ax.set_ylabel("기존점까지 직선거리 km (시나리오 B 판단 변수)")
    ax.set_title("시장성 군집 내 트램 후보 동의 시나리오 구분 (점 크기 = 인구)"); ax.legend()
    fig.tight_layout(); fig.savefig(FIG / "08_시나리오_사분면.png", dpi=150); plt.close(fig)

    msg = (f"- 후보 모집단: 트램 동 & 기존점 없음 & 시장성 군집 → {len(cand)}개 동 "
           f"(제외: {', '.join(pool.loc[pool['시장성군집'] == 0, '행정동'])})\n"
           f"- A 기준: 기존점까지 정거장 수 ≤ {a_th:g} / B 기준: 거리 ≥ {b_th:.2f}km "
           f"(기존점 없는 트램 동 {len(pool)}곳의 중앙값. 기존점이 있는 트램 동은 거리가 0에 가까워 제외)\n"
           f"- 정렬: A는 정거장 수 오름차순, B는 거리 내림차순 (PPT 판단 변수), 동점은 참고지수\n"
           f"- A TOP{C.TOP_N}: {', '.join(A['행정동'])}\n- B TOP{C.TOP_N}: {', '.join(B['행정동'])}\n"
           f"- A·B 경계(두 조건 모두 충족): {', '.join(AB['행정동']) or '없음'}")
    print(msg); REPORT.append(msg)
    REPORT.append(f"\n**A 근거리 분산형 TOP{C.TOP_N}**\n\n" + A[cols].to_markdown(index=False))
    REPORT.append(f"\n**B 원거리 흡수형 TOP{C.TOP_N}**\n\n" + B[cols].to_markdown(index=False))
    REPORT.append(f"\n**A·B 경계**\n\n" + AB[cols].to_markdown(index=False))
    return cand, A, B, AB


# ───────────────────────────────────────────────────────────
# STEP 8-2. 주차 혼잡 피드백 대응 — 트램 접근성 비교
# ───────────────────────────────────────────────────────────
def step8b_parking(tram, ssd, A, B, AB):
    log("STEP 8-2. 주차 혼잡 대응: '차 없이 오는 점포' 접근성 비교")
    rows = []
    for _, s in ssd.iterrows():
        d = haversine(s["위도"], s["경도"], tram["위도"].values, tram["경도"].values)
        i = int(np.argmin(d))
        rows.append({"구분": "기존점", "이름": s["점포명"], "최근접 트램정거장": tram["정거장명(가칭)"].iloc[i],
                     "정거장까지_km": round(d[i], 2), "도보_분(80m/분)": round(d[i] * 1000 / 80)})
    for lab, sub in [("A 후보", A), ("B 후보", B), ("A·B 경계", AB)]:
        for _, r in sub.iterrows():
            rows.append({"구분": lab, "이름": r["행정동"], "최근접 트램정거장": r["트램정거장"],
                         "정거장까지_km": "≤0.25 (정거장 앞 출점 전제)", "도보_분(80m/분)": "≤3"})
    acc = pd.DataFrame(rows)
    acc.to_csv(C.OUT / "08_주차대응_트램접근성.csv", index=False, encoding="utf-8-sig")
    print(acc.to_string(index=False))
    msg = ("- 기존점은 트램 정거장에서 떨어져 있어(위 표) 방문객 상당수가 자차·택시로 접근 → 주차 혼잡\n"
           "- 후보점은 '정거장 바로 앞(도보 0~3분)' 입지를 전제로 하므로 주차 수요 자체를 줄이는 설계\n"
           "- 대응 방안은 report 하단 '주차 혼잡 대응 전략' 참고")
    print(msg); REPORT.append(msg); REPORT.append("\n" + acc.to_markdown(index=False))


# ───────────────────────────────────────────────────────────
# STEP 9. 지도 & 리포트
# ───────────────────────────────────────────────────────────
def step9_map(df, geo, tram, ssd, A, B):
    log("STEP 9. 지도 시각화 & 리포트")
    code2c = dict(zip(df["행정동코드"], df["군집"]))
    k = df["군집"].nunique(); cmap = plt.get_cmap("tab10")
    fig, ax = plt.subplots(figsize=(11, 12))
    patches, colors = [], []
    for f in geo["features"]:
        g = shape(f["geometry"]); c = code2c[int(f["properties"]["adm_cd2"])]
        for poly in getattr(g, "geoms", [g]):
            patches.append(MplPolygon(np.array(poly.exterior.coords), closed=True)); colors.append(cmap(c))
    ax.add_collection(PatchCollection(patches, facecolor=colors, edgecolor="white", lw=.6, alpha=.55))

    adj = build_tram_graph(); pos = tram.set_index("번호")[["경도", "위도"]]
    for a in adj:
        for b in adj[a]:
            if a < b:
                ax.plot(*zip(pos.loc[a], pos.loc[b]), color="#333", lw=1.5)
    ax.scatter(tram["경도"], tram["위도"], s=12, color="#333", zorder=3, label="트램 정거장")
    ax.scatter(ssd["경도"], ssd["위도"], marker="*", s=350, color="gold", edgecolor="k", zorder=5, label="성심당 기존점")
    for sub, mk, col, lab in [(A, "o", "red", "A 후보"), (B, "s", "blue", "B 후보")]:
        ax.scatter(sub["중심_경도"], sub["중심_위도"], marker=mk, s=140, facecolor="none",
                   edgecolor=col, lw=2.2, zorder=4, label=lab)
    for _, r in df.iterrows():
        ax.text(r["중심_경도"], r["중심_위도"], r["행정동"], fontsize=5.5, ha="center", alpha=.8)
    for c in range(k):
        ax.scatter([], [], color=cmap(c), alpha=.55, s=120, marker="s", label=f"군집{c}")
    ax.autoscale(); ax.set_aspect(1 / np.cos(np.radians(36.35)))
    ax.legend(loc="lower right", fontsize=8); ax.set_title("행정동 군집 · 트램 노선 · 성심당 기존점 · 시나리오 후보지")
    ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout(); fig.savefig(FIG / "09_종합지도.png", dpi=170); plt.close(fig)
    REPORT.append("- 그림: figures/09_종합지도.png")

    head = ("# 대전 트램 × 성심당 수요 분산형 점포 전략 — 분석 결과\n\n"
            "> `python pipeline/run_pipeline.py` 자동 생성 리포트. 수치 해석·군집 이름은 직접 보완하세요.\n")
    parking = """
## 주차 혼잡 대응 전략 (중간발표 피드백)

**문제**: 기존점(특히 본점·대전역점 일대 원도심)은 주차 공간이 부족해 방문 차량이 주변 도로·골목을 막는다.

**핵심 아이디어**: 주차장을 늘리는 것이 아니라 *차를 가지고 올 이유를 줄이는* 출점 전략.

1. **정거장 직결 입지 (본 분석의 출점 조건)** — 후보는 모두 트램 정거장이 있는 동이며,
   점포는 정거장 도보 3분(약 250m) 이내에 둔다. → 트램·도보 고객 비중↑, 주차 수요↓
2. **수요 분산 자체가 주차 해법** — 시나리오 B(원거리 흡수형)는 관저·도안·진잠 등
   기존점까지 차로 오던 외곽 주민을 동네에서 흡수 → 원도심으로 들어오는 차량 자체가 감소
3. **포장·픽업 특화 매장(테이크아웃형)** — 신규점은 체류형이 아닌 사전주문 픽업 중심으로 설계해
   1인당 체류시간과 정차 시간을 줄임 (원격 웨이팅이 실패한 이유는 '줄 관리'였지, 픽업이 아님)
4. **트램 연계 프로모션** — 트램 이용 인증(교통카드 태그 영수증 등) 시 소액 할인/전용 상품 →
   대중교통 전환 유도
5. **기존점 주변 단기 대책** — 인근 공영주차장 제휴(구매 시 주차 할인), 단기 정차용 픽업 존 운영

**데이터 보강 시**: 공공데이터포털 '전국주차장정보표준데이터'(대전)의 주차면수를 행정동별로
집계해 `주차면수_1만명당` 변수로 추가하면, 후보지별 주차 여건을 정량 비교할 수 있다.
"""
    (C.OUT / "report.md").write_text(head + "\n".join(REPORT) + parking, encoding="utf-8")
    print(f"→ 결과 저장: {C.OUT}")


def main():
    df, tram, geo, ssd = step1_load()
    df, _ = step2_features(df, tram, geo, ssd)
    step3_eda(df)
    Xs = step4_preprocess(df)
    k = step5_choose_k(Xs, df)
    df, ssd_clusters, zprof = step6_cluster(df, Xs, k)
    df = step7_market(df, ssd_clusters, zprof)
    cand, A, B, AB = step8_scenarios(df)
    step8b_parking(tram, ssd, A, B, AB)

    # ── PPT 범위 밖 추가 분석 ──
    import extra_analysis as X
    args = (log, REPORT)
    if C.USE_PARKING:                          # 주차장 데이터는 최종 분석에서 제외 (config.USE_PARKING)
        df = X.step10_parking(df, geo, tram, ssd, *args, C.OUT, FIG)
    df = X.step11_catchment(df, geo, tram, *args, C.OUT)
    df = X.step12_unmet(df, *args)

    feats = C.CLUSTER_FEATURES
    def cand_fn(labels):                       # 같은 규칙(시장성 군집 & 트램 & 기존점 없음)을 다른 군집 결과에 적용
        z = pd.DataFrame(Xs, columns=feats).groupby(labels).mean()[C.MARKET_FEATURES].mean(axis=1)
        ok = set(z[z > 0].index) | set(pd.Series(labels)[df["성심당유무"].values == 1])
        m = pd.Series(labels).isin(ok).values & (df["트램유무"] == 1).values & (df["성심당유무"] == 0).values
        return df.loc[m, "행정동"].tolist()
    df = X.step13_robust(df, Xs, cand_fn, *args, C.OUT)
    X.step14_subway(*args, C.OUT, FIG)
    X.step15_summary(df, cand, A, B, AB, *args, C.OUT)

    step9_map(df, geo, tram, ssd, A, B)
    # 최종 통합 데이터에는 주차장 변수를 넣지 않음
    parking_cols = ["주차장수", "공영주차면수", "주차면_1만명당", "정거장주변_공영주차면"]
    df.drop(columns=parking_cols, errors="ignore").to_csv(C.OUT / "99_최종_분석결과_통합.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
