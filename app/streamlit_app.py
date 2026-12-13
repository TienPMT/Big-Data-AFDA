"""AFDA — Airline Flight Delay Analysis Dashboard (Minimalist Aviation Console).

Chạy từ thư mục app/:
  streamlit run streamlit_app.py --server.port 8501
"""
import json
from pathlib import Path
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from predictor import (
    OP_SCENARIOS,
    build_recommendations,
    get_op_state_from_preset,
    load_inference_bundle,
    predict_24h_curve,
    predict_flight,
)

BASE_DIR = Path(__file__).resolve().parent.parent
EXPORTS_DIR = BASE_DIR / "exports"
ANALYTICS_DIR = EXPORTS_DIR / "analytics"
MODELS_DIR = EXPORTS_DIR / "models"

PALETTE = {
    "navy": "#0F2942",
    "blue": "#2563EB",
    "slate": "#475569",
    "muted": "#64748B",
    "border": "#E2E8F0",
    "surface": "#F8FAFC",
    "amber": "#D97706",
    "red": "#DC2626",
    "emerald": "#059669",
}
HEAT_SCALE = ["#FEF3C7", "#F59E0B", "#DC2626"]
NAVY_SCALE = ["#EFF6FF", "#93C5FD", "#1D4ED8", "#0F2942"]
CLUSTER_COLOR_MAP = {
    "Rất ổn định": "#059669",
    "Ổn định": "#10B981",
    "Ổn định — Ít trễ": "#059669",
    "Rủi ro trung bình": "#D97706",
    "Rủi ro cao": "#EA580C",
    "Điểm nóng tắc nghẽn": "#DC2626",
}

DOW_LABELS = {
    1: "Thứ 2",
    2: "Thứ 3",
    3: "Thứ 4",
    4: "Thứ 5",
    5: "Thứ 6",
    6: "Thứ 7",
    7: "Chủ nhật",
}

CAUSE_ITEMS = [
    ("late_aircraft_delay_min", "Máy bay chặng trước đến trễ"),
    ("carrier_delay_min", "Lỗi vận hành nội bộ hãng"),
    ("nas_delay_min", "Hệ thống không lưu (NAS)"),
    ("weather_delay_min", "Thời tiết bất lợi"),
    ("security_delay_min", "Kiểm tra an ninh"),
]

REASON_VI_MAP = {
    "A": "Nội bộ hãng (A)",
    "B": "Thời tiết (B)",
    "C": "Không lưu NAS (C)",
    "D": "An ninh (D)",
    "Carrier": "Nội bộ hãng (A)",
    "Weather": "Thời tiết (B)",
    "National Air System (NAS)": "Không lưu NAS (C)",
    "Security": "An ninh (D)",
    "Unknown": "Khác",
}

MODEL_LABELS = {
    "logistic_regression": "Logistic Regression",
    "random_forest": "Random Forest",
    "gbt": "GBTClassifier",
}

BENCH_METHOD_VI = {
    "spark_parquet": "Spark + Snappy Parquet",
    "spark_raw_csv": "Spark + CSV thô",
    "pandas_raw_csv": "Pandas + CSV thô",
}

BENCH_TASK_VI = {
    "count_rows": "Đọc và đếm tổng số dòng",
    "delay_rate_by_carrier_year": "Nhóm tính tỷ lệ trễ theo hãng & năm",
}

FEATURE_VI_MAP = {
    "origin_hour_rate": "Tắc nghẽn sân bay đi theo giờ",
    "dest_hour_rate": "Tắc nghẽn sân bay đến theo giờ",
    "route_rate": "Tỷ lệ trễ lịch sử của tuyến bay",
    "carrier_rate": "Tỷ lệ trễ lịch sử của hãng bay",
    "carrier_origin_rate": "Hiệu suất hãng tại sân bay đi",
    "carrier_hour_rate": "Hiệu suất hãng theo khung giờ",
    "origin_rate": "Mức độ trễ chung của sân bay đi",
    "dest_rate": "Mức độ trễ chung của sân bay đến",
    "origin_month_rate": "Mùa vụ trễ tại sân bay đi",
    "dest_month_rate": "Mùa vụ trễ tại sân bay đến",
    "hour_rate": "Mức độ trễ theo khung giờ chung",
    "month_cos": "Tính mùa vụ theo tháng (chu kỳ cos)",
    "month_sin": "Tính mùa vụ theo tháng (chu kỳ sin)",
    "hour_sin": "Chu kỳ giờ khởi hành (sin)",
    "hour_cos": "Chu kỳ giờ khởi hành (cos)",
    "arr_hour_sin": "Chu kỳ giờ hạ cánh dự kiến (sin)",
    "arr_hour_cos": "Chu kỳ giờ hạ cánh dự kiến (cos)",
    "is_weekend": "Chuyến bay cuối tuần",
    "distance": "Khoảng cách đường bay",
    "crs_elapsed_time": "Thời gian bay theo lịch trình",
    "origin_sched_vol": "Lưu lượng lịch cất cánh theo giờ",
    "dest_sched_vol": "Lưu lượng lịch hạ cánh theo giờ",
    "origin_lag_delay_rate_2_4h": "Tỷ lệ trễ sân bay đi (2–4h trước)",
    "origin_lag_avg_dep_delay_2_4h": "Độ trễ TB sân bay đi (2–4h trước)",
    "origin_lag_cancel_rate_2_4h": "Tỷ lệ hủy sân bay đi (2–4h trước)",
    "origin_lag_severe_rate_2_4h": "Sự cố nặng sân bay đi (2–4h trước)",
    "dest_lag_arr_delay_rate_2_4h": "Tỷ lệ đến trễ sân bay đích (2–4h trước)",
    "carrier_lag_delay_rate_2_4h": "Tỷ lệ trễ toàn hãng (2–4h trước)",
    "carrier_lag_cancel_rate_2_4h": "Tỷ lệ hủy toàn hãng (2–4h trước)",
}

st.set_page_config(
    page_title="AFDA — Phân tích & Dự báo Trễ Chuyến Bay",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Fira+Code:wght@500;600&family=Fira+Sans:wght@400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Fira Sans', -apple-system, BlinkMacSystemFont, sans-serif;
    color: #0F172A;
}
.block-container {
    padding-top: 1.75rem;
    padding-bottom: 2.5rem;
    max-width: 1280px;
}
h1, h2, h3 {
    color: #0F2942;
    letter-spacing: -0.02em;
    font-weight: 600;
}
.afda-subtitle {
    color: #475569;
    font-size: 0.98rem;
    margin-top: -0.35rem;
    margin-bottom: 1.25rem;
}
.afda-insight {
    color: #334155;
    font-size: 0.94rem;
    margin: 0.25rem 0 0.9rem 0;
}
.afda-kpi-row {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    border-top: 1px solid #E2E8F0;
    border-bottom: 1px solid #E2E8F0;
    margin-bottom: 1.25rem;
}
.afda-kpi {
    padding: 0.9rem 1rem;
    border-right: 1px solid #E2E8F0;
}
.afda-kpi:last-child { border-right: none; }
.afda-kpi-label {
    font-size: 0.82rem;
    color: #64748B;
    margin-bottom: 0.2rem;
}
.afda-kpi-val {
    font-family: 'Fira Code', monospace;
    font-variant-numeric: tabular-nums;
    font-size: 1.6rem;
    font-weight: 600;
    color: #0F2942;
    line-height: 1.2;
}
.afda-kpi-sub {
    font-size: 0.8rem;
    color: #475569;
    margin-top: 0.2rem;
}
.risk-box {
    border: 1px solid #E2E8F0;
    border-radius: 8px;
    padding: 1rem 1.1rem;
    background: #FFFFFF;
}
.risk-head {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 0.45rem;
}
.risk-title {
    font-size: 0.9rem;
    font-weight: 500;
    color: #334155;
}
.risk-pill {
    font-size: 0.78rem;
    font-weight: 600;
    padding: 0.15rem 0.55rem;
    border-radius: 999px;
}
.risk-score {
    font-family: 'Fira Code', monospace;
    font-variant-numeric: tabular-nums;
    font-size: 2rem;
    font-weight: 600;
    color: #0F2942;
    margin-bottom: 0.5rem;
}
.risk-track {
    width: 100%;
    height: 6px;
    background: #E2E8F0;
    border-radius: 999px;
    overflow: hidden;
}
.risk-fill {
    height: 100%;
    border-radius: 999px;
}
@media (max-width: 768px) {
    .afda-kpi-row { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}
</style>
""",
    unsafe_allow_html=True,
)


def style_plotly(fig: go.Figure, height: int = 380, top_legend: bool = False) -> go.Figure:
    """Apply clean Swiss-style aviation theme to Plotly figures without title/legend overlap."""
    top_margin = 76 if top_legend else 46
    layout_kwargs: dict = {
        "height": height,
        "font": dict(family="Fira Sans, sans-serif", color="#0F172A", size=12),
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": "rgba(0,0,0,0)",
        "margin": dict(l=16, r=16, t=top_margin, b=24),
        "title": dict(font=dict(size=15, color="#0F2942"), y=0.97, yanchor="top"),
        "hoverlabel": dict(bgcolor="#FFFFFF", bordercolor="#CBD5E1", font=dict(color="#0F172A")),
    }
    if top_legend:
        layout_kwargs["legend"] = dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
            title_text="",
        )
    fig.update_layout(**layout_kwargs)
    fig.update_xaxes(showgrid=False, linecolor="#CBD5E1")
    fig.update_yaxes(gridcolor="#F1F5F9", zeroline=False)
    return fig


def translate_feature(raw_name: str) -> str:
    """Translate raw Spark MLlib feature names into natural Vietnamese."""
    if raw_name in FEATURE_VI_MAP:
        return FEATURE_VI_MAP[raw_name]
    if raw_name.startswith("month_str="):
        return f"Tháng {raw_name.split('=', 1)[1]}"
    if raw_name.startswith("dow_str="):
        val = raw_name.split("=", 1)[1]
        return DOW_LABELS.get(int(val), raw_name) if val.isdigit() else raw_name
    if raw_name.startswith("hour_str="):
        val = raw_name.split("=", 1)[1]
        return f"Khung {int(val):02d}:00" if val.isdigit() else raw_name
    if raw_name.startswith("op_carrier="):
        return f"Hãng bay {raw_name.split('=', 1)[1]}"
    return raw_name


def render_risk_card(title: str, res: dict) -> None:
    pct = round(res["probability"] * 100.0, 1)
    color_map = {
        "green": ("#059669", "#ECFDF5"),
        "orange": ("#D97706", "#FFFBEB"),
        "red": ("#DC2626", "#FEF2F2"),
    }
    fg, bg = color_map.get(res["risk_color"], ("#0F2942", "#F8FAFC"))
    st.markdown(
        f"""
        <div class="risk-box">
          <div class="risk-head">
            <span class="risk-title">{title}</span>
            <span class="risk-pill" style="color:{fg};background:{bg};border:1px solid {fg}33;">
              Mức {res['risk_level']}
            </span>
          </div>
          <div class="risk-score">{pct:.1f}%</div>
          <div class="risk-track">
            <div class="risk-fill" style="width:{min(pct, 100):.1f}%;background:{fg};"></div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def format_display_cols(
    df: pd.DataFrame,
    int_cols: tuple[str, ...] | list[str] = (),
    pct_cols: tuple[str, ...] | list[str] = (),
    float_cols: tuple[str, ...] | list[str] = (),
) -> pd.DataFrame:
    """Format integer, percentage, and 2-decimal float columns cleanly for Vietnamese tables."""
    out = df.copy()
    for col in int_cols:
        if col in out.columns:
            out[col] = out[col].map(lambda v: f"{int(round(float(v))):,}" if pd.notna(v) else "—")
    for col in pct_cols:
        if col in out.columns:
            out[col] = out[col].map(lambda v: f"{float(v):.2f}%" if pd.notna(v) else "—")
    for col in float_cols:
        if col in out.columns:
            out[col] = out[col].map(lambda v: f"{float(v):.2f}" if pd.notna(v) else "—")
    return out


def format_airport_table(df: pd.DataFrame, include_cluster: bool = False) -> pd.DataFrame:
    """Prepare Vietnamese-labeled airport ranking table."""
    cols = ["origin", "city", "state", "total_flights", "pct_delayed_15", "pct_severe_event"]
    rename_map = {
        "origin": "Mã sân bay",
        "city": "Thành phố",
        "state": "Bang",
        "total_flights": "Tổng chuyến bay",
        "pct_delayed_15": "Tỷ lệ trễ ≥ 15p (%)",
        "pct_severe_event": "Sự cố nghiêm trọng (%)",
    }
    if include_cluster and "cluster_label" in df.columns:
        cols.append("cluster_label")
        rename_map["cluster_label"] = "Nhóm rủi ro"
    out = df[cols].rename(columns=rename_map)
    return format_display_cols(
        out,
        int_cols=["Tổng chuyến bay"],
        pct_cols=["Tỷ lệ trễ ≥ 15p (%)", "Sự cố nghiêm trọng (%)"],
    )


@st.cache_data
def load_analytics_data() -> dict[str, pd.DataFrame]:
    names = [
        "kpi_yearly",
        "delay_causes_yearly",
        "airport_stats",
        "airline_stats",
        "time_heatmap",
        "top_routes",
        "cancellation_reasons",
    ]
    data: dict[str, pd.DataFrame] = {}
    for name in names:
        path = ANALYTICS_DIR / f"{name}.csv"
        if not path.exists():
            raise FileNotFoundError(f"Thiếu {path}. Hãy chạy spark/jobs/02_aggregate.py trước.")
        data[name] = pd.read_csv(path)
    return data


@st.cache_data
def load_optional_csv(name: str) -> pd.DataFrame | None:
    """Load an optional Phase-B CSV safely without raising if not generated yet."""
    path = ANALYTICS_DIR / f"{name}.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path)
    return df if len(df) > 0 else None


@st.cache_data
def load_model_artifacts() -> tuple[dict, dict]:
    metrics_path = MODELS_DIR / "metrics.json"
    bundle_path = MODELS_DIR / "inference_bundle.json"
    if not metrics_path.exists() or not bundle_path.exists():
        raise FileNotFoundError(f"Thiếu dữ liệu mô hình trong {MODELS_DIR}. Hãy chạy spark/jobs/03_model.py trước.")
    with open(metrics_path, "r", encoding="utf-8") as f:
        metrics = json.load(f)
    return metrics, load_inference_bundle(bundle_path)


@st.cache_data
def load_v1_baseline_artifacts() -> tuple[dict | None, dict | None]:
    """Load frozen V1 static-schedule baseline artifacts for dual-scenario demo & V1 vs V2 comparison."""
    v1_dir = MODELS_DIR / "v1_baseline"
    metrics_path = v1_dir / "metrics.json"
    bundle_path = v1_dir / "inference_bundle.json"
    if not metrics_path.exists() or not bundle_path.exists():
        return None, None
    with open(metrics_path, "r", encoding="utf-8") as f:
        v1_metrics = json.load(f)
    return v1_metrics, load_inference_bundle(bundle_path)


def render_tab_overview(
    kpi_f: pd.DataFrame,
    airports_df: pd.DataFrame,
    clusters_df: pd.DataFrame | None,
    extreme_df: pd.DataFrame | None,
    year_range: tuple[int, int],
    min_airport_flights: int,
) -> None:
    """Render Tab 1: Toàn cảnh, bản đồ rủi ro, phân cụm sân bay và ngày cực đoan."""
    tot_flights = int(kpi_f["total_flights"].sum())
    tot_cancelled = int(kpi_f["cancelled_flights"].sum())
    tot_delayed = int(kpi_f["delayed_15_flights"].sum())
    tot_severe = int(kpi_f["severe_event_flights"].sum())
    non_cancelled = max(tot_flights - tot_cancelled, 1)

    pct_del = tot_delayed * 100 / non_cancelled
    pct_can = tot_cancelled * 100 / max(tot_flights, 1)
    pct_sev = tot_severe * 100 / max(tot_flights, 1)

    st.markdown(
        f"""
        <div class="afda-kpi-row">
          <div class="afda-kpi">
            <div class="afda-kpi-label">Tổng chuyến bay ({year_range[0]}–{year_range[1]})</div>
            <div class="afda-kpi-val">{tot_flights:,}</div>
            <div class="afda-kpi-sub">Dữ liệu sạch trên HDFS</div>
          </div>
          <div class="afda-kpi">
            <div class="afda-kpi-label">Tỷ lệ trễ từ 15 phút trở lên</div>
            <div class="afda-kpi-val">{pct_del:.2f}%</div>
            <div class="afda-kpi-sub">{tot_delayed:,} chuyến bị trễ</div>
          </div>
          <div class="afda-kpi">
            <div class="afda-kpi-label">Tỷ lệ hủy chuyến</div>
            <div class="afda-kpi-val">{pct_can:.2f}%</div>
            <div class="afda-kpi-sub">{tot_cancelled:,} chuyến bị hủy</div>
          </div>
          <div class="afda-kpi">
            <div class="afda-kpi-label">Sự cố nghiêm trọng (Hủy hoặc ≥ 60p)</div>
            <div class="afda-kpi-val">{pct_sev:.2f}%</div>
            <div class="afda-kpi-sub">{tot_severe:,} chuyến ảnh hưởng nặng</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    peak_yr = kpi_f.loc[kpi_f["pct_delayed_15"].idxmax()]
    st.markdown(
        f'<p class="afda-insight"><strong>Nhận định chính:</strong> Giai đoạn {year_range[0]}–{year_range[1]} ghi nhận gần 1/5 số chuyến bay đến trễ từ 15 phút trở lên; '
        f'năm căng thẳng nhất là <strong>{int(peak_yr["year"])}</strong> ({peak_yr["pct_delayed_15"]:.2f}% trễ, {peak_yr["pct_severe_event"]:.2f}% sự cố nghiêm trọng).</p>',
        unsafe_allow_html=True,
    )

    # Interactive State filter + Map metric selector
    base_ap = airports_df.copy()
    has_clusters = clusters_df is not None and {"origin", "cluster_label"}.issubset(clusters_df.columns)
    if has_clusters:
        cluster_cols = [c for c in ["origin", "cluster_id", "cluster_label"] if c in clusters_df.columns]
        base_ap = base_ap.merge(clusters_df[cluster_cols].drop_duplicates("origin"), on="origin", how="left")

    all_states = sorted(base_ap["state"].dropna().astype(str).unique().tolist())
    c_ctrl1, c_ctrl2 = st.columns([1.6, 1.0])
    with c_ctrl1:
        map_options = ["pct_delayed_15", "pct_severe_event"]
        if has_clusters:
            map_options.append("cluster_label")
        map_labels = {
            "pct_delayed_15": "Tỷ lệ trễ ≥ 15 phút (%)",
            "pct_severe_event": "Tỷ lệ sự cố nghiêm trọng (%)",
            "cluster_label": "Nhóm cụm rủi ro (K-Means)",
        }
        map_metric = st.radio(
            "Chỉ số hiển thị trên bản đồ sân bay",
            options=map_options,
            format_func=lambda x: map_labels[x],
            horizontal=True,
        )
    with c_ctrl2:
        selected_states = st.multiselect(
            "Lọc theo Bang của Hoa Kỳ (để trống = tất cả)",
            options=all_states,
            default=[],
            placeholder="Ví dụ: CA, TX, IL, NY...",
        )

    ap_map = base_ap[
        (base_ap["total_flights"] >= min_airport_flights)
        & base_ap["latitude"].notna()
        & base_ap["longitude"].notna()
    ].copy()
    if selected_states:
        ap_map = ap_map[ap_map["state"].astype(str).isin(selected_states)]

    if ap_map.empty:
        st.info("Không có sân bay nào khớp với ngưỡng chuyến bay và bộ lọc Bang đang chọn.")
    else:
        geo_labels = {
            "origin": "Mã sân bay",
            "city": "Thành phố",
            "state": "Bang",
            "total_flights": "Tổng chuyến bay",
            "pct_delayed_15": "Tỷ lệ trễ ≥ 15p (%)",
            "pct_severe_event": "Sự cố nghiêm trọng (%)",
            "cluster_label": "Nhóm rủi ro (K-Means)",
        }
        hover_cols = {
            "origin": True,
            "city": True,
            "state": True,
            "total_flights": ":,",
            "pct_delayed_15": ":.2f",
            "pct_severe_event": ":.2f",
            "latitude": False,
            "longitude": False,
        }
        if map_metric == "cluster_label":
            ap_map_plot = ap_map.dropna(subset=["cluster_label"]).copy()
            if ap_map_plot.empty:
                st.info("Chưa có dữ liệu phân cụm cho các sân bay khớp với bộ lọc hiện tại.")
                fig_geo = None
            else:
                fig_geo = px.scatter_geo(
                    ap_map_plot,
                    lat="latitude",
                    lon="longitude",
                    size="total_flights",
                    color="cluster_label",
                    hover_name="airport_name",
                    hover_data=hover_cols,
                    color_discrete_map=CLUSTER_COLOR_MAP,
                    labels=geo_labels,
                    size_max=34,
                    scope="usa",
                    title=f"Phân cụm rủi ro tại {len(ap_map_plot)} sân bay chính (≥ {min_airport_flights:,} chuyến)",
                )
                style_plotly(fig_geo, height=470, top_legend=True)
        else:
            fig_geo = px.scatter_geo(
                ap_map,
                lat="latitude",
                lon="longitude",
                size="total_flights",
                color=map_metric,
                hover_name="airport_name",
                hover_data=hover_cols,
                color_continuous_scale=HEAT_SCALE,
                labels=geo_labels,
                size_max=34,
                scope="usa",
                title=f"Bản đồ mức độ rủi ro tại {len(ap_map)} sân bay chính (≥ {min_airport_flights:,} chuyến)",
            )
            style_plotly(fig_geo, height=450)

        if fig_geo is not None:
            fig_geo.update_geos(
                bgcolor="rgba(0,0,0,0)",
                landcolor="#F1F5F9",
                lakecolor="#FFFFFF",
                subunitcolor="#CBD5E1",
                countrycolor="#94A3B8",
            )
            fig_geo.update_layout(margin=dict(l=0, r=0, t=58 if map_metric == "cluster_label" else 44, b=0))
            st.plotly_chart(fig_geo, width="stretch")

    # Yearly trend chart with fixed margin so title never overlaps legend
    fig_trend = go.Figure()
    fig_trend.add_trace(
        go.Scatter(
            x=kpi_f["year"],
            y=kpi_f["pct_delayed_15"],
            name="Trễ ≥ 15 phút (%)",
            mode="lines+markers+text",
            text=[f"{v:.1f}%" for v in kpi_f["pct_delayed_15"]],
            textposition="top center",
            line=dict(color=PALETTE["navy"], width=3),
            hovertemplate="Năm %{x}<br>Trễ ≥ 15p: %{y:.2f}%<extra></extra>",
        )
    )
    fig_trend.add_trace(
        go.Scatter(
            x=kpi_f["year"],
            y=kpi_f["pct_severe_event"],
            name="Sự cố nghiêm trọng (%)",
            mode="lines+markers",
            line=dict(color=PALETTE["red"], width=2.5),
            hovertemplate="Năm %{x}<br>Sự cố nghiêm trọng: %{y:.2f}%<extra></extra>",
        )
    )
    fig_trend.update_xaxes(title_text="Năm", dtick=1)
    fig_trend.update_yaxes(title_text="Tỷ lệ (%)", range=[0, max(float(kpi_f["pct_delayed_15"].max()) + 6.0, 26.0)])
    style_plotly(fig_trend, height=340, top_legend=True)
    fig_trend.update_layout(title="Diễn biến tỷ lệ trễ và sự cố nghiêm trọng theo năm")
    st.plotly_chart(fig_trend, width="stretch")

    if not ap_map.empty:
        with st.expander("Xem bảng xếp hạng Top 15 sân bay bận rộn và trễ nhiều nhất"):
            c_ap1, c_ap2 = st.columns(2)
            with c_ap1:
                st.caption("Top 15 sân bay có sản lượng cao nhất")
                st.dataframe(
                    format_airport_table(ap_map.nlargest(15, "total_flights"), include_cluster=has_clusters),
                    width="stretch",
                    hide_index=True,
                )
            with c_ap2:
                st.caption("Top 15 sân bay có tỷ lệ trễ ≥ 15p cao nhất")
                st.dataframe(
                    format_airport_table(ap_map.nlargest(15, "pct_delayed_15"), include_cluster=has_clusters),
                    width="stretch",
                    hide_index=True,
                )

    # Phase B optional: K-Means Airport Clusters summary
    with st.expander("Phân cụm rủi ro sân bay bằng K-Means (dữ liệu mở rộng)", expanded=has_clusters):
        if not has_clusters:
            st.caption(
                "Chưa có tệp `exports/analytics/airport_clusters.csv`. "
                "Bảng phân cụm sẽ tự động hiển thị sau khi chạy `03_cluster_airports.py`."
            )
        else:
            cl_view = clusters_df.copy()
            if selected_states and "state" in cl_view.columns:
                cl_view = cl_view[cl_view["state"].astype(str).isin(selected_states)]
            if cl_view.empty:
                st.info("Không có sân bay thuộc cụm nào trong Bang đã chọn.")
            else:
                grp_cols = ["cluster_id", "cluster_label"] if "cluster_id" in cl_view.columns else ["cluster_label"]
                summary_cl = (
                    cl_view.groupby(grp_cols, as_index=False)
                    .agg(
                        so_san_bay=("origin", "count"),
                        tb_chuyen_bay=("total_flights", "mean"),
                        tb_tre_15=("pct_delayed_15", "mean"),
                        tb_nghiem_trong=("pct_severe_event", "mean"),
                        tb_huy=("pct_cancelled", "mean"),
                    )
                    .sort_values(grp_cols[0])
                )
                summary_cl = summary_cl.rename(columns={
                    "cluster_label": "Nhóm rủi ro",
                    "so_san_bay": "Số sân bay",
                    "tb_chuyen_bay": "TB chuyến bay",
                    "tb_tre_15": "TB trễ ≥ 15p (%)",
                    "tb_nghiem_trong": "TB sự cố nặng (%)",
                    "tb_huy": "TB tỷ lệ hủy (%)",
                }).drop(columns=[c for c in ["cluster_id"] if c in summary_cl.columns])
                st.dataframe(
                    format_display_cols(
                        summary_cl,
                        int_cols=("Số sân bay", "TB chuyến bay"),
                        pct_cols=("TB trễ ≥ 15p (%)", "TB sự cố nặng (%)", "TB tỷ lệ hủy (%)"),
                    ),
                    width="stretch",
                    hide_index=True,
                )

    # Phase B optional: Top 10 Extreme Days
    with st.expander("Top 10 ngày sự kiện thời tiết & gián đoạn cực đoan", expanded=extreme_df is not None):
        if extreme_df is None:
            st.caption(
                "Chưa có tệp `exports/analytics/extreme_days.csv`. "
                "Bảng Top 10 ngày cực đoan sẽ tự động hiển thị sau khi cập nhật từ nhánh `feat/analytics`."
            )
        else:
            ex = extreme_df.copy()
            if "fl_date" in ex.columns:
                parsed = pd.to_datetime(ex["fl_date"], errors="coerce")
                ex = ex[parsed.isna() | ((parsed.dt.year >= year_range[0]) & (parsed.dt.year <= year_range[1]))].copy()
            sort_col = "pct_severe_event" if "pct_severe_event" in ex.columns else "pct_cancelled"
            ex_top = ex.nlargest(10, sort_col).copy()
            if "dominant_cancel_reason" in ex_top.columns:
                ex_top["dominant_cancel_reason"] = (
                    ex_top["dominant_cancel_reason"].astype(str).map(lambda x: REASON_VI_MAP.get(x, x))
                )
            rename_ex = {
                "fl_date": "Ngày bay",
                "total_flights": "Tổng chuyến",
                "cancelled_flights": "Chuyến hủy",
                "severe_event_flights": "Sự cố nặng",
                "pct_cancelled": "Tỷ lệ hủy (%)",
                "pct_severe_event": "Tỷ lệ sự cố nặng (%)",
                "weather_delay_min": "Phút trễ thời tiết",
                "dominant_cancel_reason": "Lý do hủy chính",
            }
            keep_ex = [c for c in rename_ex if c in ex_top.columns]
            ex_show = format_display_cols(
                ex_top[keep_ex].rename(columns=rename_ex),
                int_cols=("Tổng chuyến", "Chuyến hủy", "Sự cố nặng", "Phút trễ thời tiết"),
                pct_cols=("Tỷ lệ hủy (%)", "Tỷ lệ sự cố nặng (%)"),
            )
            st.dataframe(ex_show, width="stretch", hide_index=True)


def render_tab_causes(
    causes_f: pd.DataFrame,
    heatmap_df: pd.DataFrame,
    airlines_df: pd.DataFrame,
    cancel_f: pd.DataFrame,
    domino_df: pd.DataFrame | None,
    year_range: tuple[int, int],
) -> None:
    """Render Tab 2: Nguyên nhân, giờ bay, hiệu ứng domino và so sánh hãng bay."""
    view_mode = st.radio(
        "Chế độ xem",
        options=["causes_hours", "airlines_seasons"],
        format_func=lambda x: "5 nguyên nhân & Khung giờ bay" if x == "causes_hours" else "So sánh hãng bay & Mùa vụ hủy chuyến",
        horizontal=True,
        label_visibility="collapsed",
    )

    if view_mode == "causes_hours":
        cause_totals = [
            {"Nguyên nhân": label, "Phút": float(causes_f[col].sum())}
            for col, label in CAUSE_ITEMS
        ]
        c_df = pd.DataFrame(cause_totals)
        c_df["Tỷ trọng (%)"] = (c_df["Phút"] * 100.0 / max(c_df["Phút"].sum(), 1.0)).round(2)
        c_df = c_df.sort_values("Tỷ trọng (%)")

        top_cause = c_df.iloc[-1]
        st.markdown(
            f'<p class="afda-insight"><strong>Nguyên nhân số 1:</strong> <strong>{top_cause["Nguyên nhân"]}</strong> chiếm tới '
            f'<strong>{top_cause["Tỷ trọng (%)"]:.1f}%</strong> tổng thời gian trễ — cho thấy hiệu ứng trễ dây chuyền từ sáng đến chiều là nút thắt lớn nhất.</p>',
            unsafe_allow_html=True,
        )

        fig_c = px.bar(
            c_df,
            x="Tỷ trọng (%)",
            y="Nguyên nhân",
            orientation="h",
            text=[f"{v:.1f}%" for v in c_df["Tỷ trọng (%)"]],
            title=f"Cơ cấu 5 nguyên nhân gây trễ chuyến ({year_range[0]}–{year_range[1]})",
            color_discrete_sequence=[PALETTE["navy"]],
            hover_data={"Phút": ":,.0f"},
        )
        fig_c.update_traces(textposition="outside")
        fig_c.update_xaxes(range=[0, max(float(c_df["Tỷ trọng (%)"].max()) + 8.0, 48.0)])
        style_plotly(fig_c, height=300)
        st.plotly_chart(fig_c, width="stretch")

        hm_pivot = heatmap_df.pivot(index="day_of_week", columns="dep_hour", values="pct_delayed_15")
        hm_pivot.index = [DOW_LABELS.get(int(i), str(i)) for i in hm_pivot.index]
        fig_hm = px.imshow(
            hm_pivot,
            aspect="auto",
            color_continuous_scale=HEAT_SCALE,
            labels={"x": "Giờ khởi hành dự kiến (00h–23h)", "y": "Ngày trong tuần", "color": "Trễ ≥ 15p (%)"},
            title="Tỷ lệ trễ theo Thứ × Giờ khởi hành (Khung 05h–08h sáng ổn định nhất; tắc nghẽn dồn vào 17h–21h)",
        )
        fig_hm.update_xaxes(dtick=1)
        style_plotly(fig_hm, height=350)
        st.plotly_chart(fig_hm, width="stretch")

        # Phase B optional: Domino hourly curve
        st.subheader("Diễn biến hiệu ứng trễ dây chuyền (Domino) theo giờ trong ngày")
        if domino_df is None:
            st.caption(
                "Chưa có tệp `exports/analytics/domino_hourly.csv`. "
                "Biểu đồ hiệu ứng domino 05h–22h sẽ tự động hiển thị sau khi cập nhật từ nhánh `feat/analytics`."
            )
        else:
            dom = domino_df.sort_values("dep_hour").copy()
            dom_plot = dom[(dom["dep_hour"] >= 5) & (dom["dep_hour"] <= 22)] if (dom["dep_hour"] >= 5).any() else dom
            fig_dom = go.Figure()
            line_specs = [
                ("avg_late_aircraft_min", "Máy bay chặng trước đến trễ (phút)", PALETTE["red"], 3),
                ("avg_carrier_min", "Lỗi nội bộ hãng (phút)", PALETTE["navy"], 2.2),
                ("avg_nas_min", "Hệ thống không lưu NAS (phút)", PALETTE["blue"], 2),
                ("avg_weather_min", "Thời tiết (phút)", PALETTE["amber"], 1.8),
            ]
            for col_name, label_vi, color_hex, width_px in line_specs:
                if col_name in dom_plot.columns:
                    fig_dom.add_trace(
                        go.Scatter(
                            x=dom_plot["dep_hour"],
                            y=dom_plot[col_name],
                            name=label_vi,
                            mode="lines+markers",
                            line=dict(color=color_hex, width=width_px),
                            hovertemplate=f"Khung %{{x:02d}}:00<br>{label_vi}: %{{y:.2f}} phút<extra></extra>",
                        )
                    )
            fig_dom.update_xaxes(title_text="Giờ khởi hành dự kiến (05h–22h)", dtick=1)
            fig_dom.update_yaxes(title_text="Phút trễ trung bình mỗi chuyến")
            style_plotly(fig_dom, height=360, top_legend=True)
            fig_dom.update_layout(title="Hiệu ứng Domino theo giờ: Trễ do tàu bay chặng trước tăng mạnh từ sáng đến tối")
            st.plotly_chart(fig_dom, width="stretch")

    else:
        airline_opts = airlines_df.sort_values("total_flights", ascending=False)
        airline_label_map = {
            r["op_carrier"]: f"{r['op_carrier']} — {r['airline_name']}"
            for _, r in airline_opts.iterrows()
        }
        selected_airlines = st.multiselect(
            "Lọc theo Hãng hàng không (để trống = hiển thị 12 hãng sản lượng cao nhất)",
            options=list(airline_label_map.keys()),
            default=[],
            format_func=lambda k: airline_label_map[k],
            placeholder="Chọn một hoặc nhiều hãng để đối chiếu...",
        )

        if selected_airlines:
            al_view = airlines_df[airlines_df["op_carrier"].isin(selected_airlines)].sort_values("pct_delayed_15")
            chart_title = f"Tỷ lệ trễ ≥ 15 phút của {len(al_view)} hãng hàng không đã chọn"
        else:
            al_view = airlines_df.nlargest(12, "total_flights").sort_values("pct_delayed_15")
            chart_title = "Tỷ lệ trễ ≥ 15 phút của 12 hãng bay có sản lượng cao nhất"

        st.markdown(
            '<p class="afda-insight"><strong>So sánh các hãng bay:</strong> Delta (DL) và Alaska (AS) giữ tỷ lệ trễ thấp nhất (~13.5%–15.1%), '
            'trong khi JetBlue (B6) và ExpressJet (EV) có mức trễ trên 22%.</p>',
            unsafe_allow_html=True,
        )

        fig_al = px.bar(
            al_view,
            x="pct_delayed_15",
            y="airline_name",
            orientation="h",
            text=[f"{v:.1f}%" for v in al_view["pct_delayed_15"]],
            color="pct_severe_event",
            color_continuous_scale=HEAT_SCALE,
            hover_data={"total_flights": ":,", "pct_cancelled": ":.2f", "airline_name": False},
            title=chart_title,
            labels={
                "pct_delayed_15": "Tỷ lệ trễ ≥ 15p (%)",
                "airline_name": "Hãng hàng không",
                "pct_severe_event": "Sự cố nặng (%)",
                "total_flights": "Tổng chuyến bay",
                "pct_cancelled": "Tỷ lệ hủy (%)",
            },
        )
        fig_al.update_traces(textposition="outside")
        fig_al.update_xaxes(range=[0, max(float(al_view["pct_delayed_15"].max()) + 5.0, 29.0)])
        style_plotly(fig_al, height=max(320, 32 * len(al_view) + 70))
        st.plotly_chart(fig_al, width="stretch")

        with st.expander("Xem bảng chi tiết chỉ số vận hành theo hãng"):
            al_tbl = format_display_cols(
                al_view.sort_values("total_flights", ascending=False)[[
                    "op_carrier",
                    "airline_name",
                    "total_flights",
                    "pct_delayed_15",
                    "pct_severe_event",
                    "pct_cancelled",
                    "avg_arr_delay",
                ]].rename(columns={
                    "op_carrier": "Mã hãng",
                    "airline_name": "Tên hãng hàng không",
                    "total_flights": "Tổng chuyến bay",
                    "pct_delayed_15": "Tỷ lệ trễ ≥ 15p (%)",
                    "pct_severe_event": "Sự cố nặng (%)",
                    "pct_cancelled": "Tỷ lệ hủy (%)",
                    "avg_arr_delay": "Trễ đến TB (phút)",
                }),
                int_cols=("Tổng chuyến bay",),
                pct_cols=("Tỷ lệ trễ ≥ 15p (%)", "Sự cố nặng (%)", "Tỷ lệ hủy (%)"),
                float_cols=("Trễ đến TB (phút)",),
            )
            st.dataframe(al_tbl, width="stretch", hide_index=True)

        cancel_mo = cancel_f.groupby(["month", "cancellation_reason"], as_index=False)["cancelled_flights"].sum()
        cancel_mo["Lý do"] = cancel_mo["cancellation_reason"].map(lambda x: REASON_VI_MAP.get(x, x))
        fig_cm = px.bar(
            cancel_mo,
            x="month",
            y="cancelled_flights",
            color="Lý do",
            color_discrete_sequence=[PALETTE["navy"], PALETTE["blue"], PALETTE["amber"], PALETTE["red"], PALETTE["muted"]],
            title="Mùa vụ hủy chuyến theo tháng (Cao điểm bão tuyết Tháng 1–3)",
            labels={"month": "Tháng", "cancelled_flights": "Số chuyến hủy", "Lý do": "Nguyên nhân hủy"},
        )
        fig_cm.update_xaxes(dtick=1)
        style_plotly(fig_cm, height=340)
        st.plotly_chart(fig_cm, width="stretch")


def render_tab_predict(
    airlines_df: pd.DataFrame,
    airports_df: pd.DataFrame,
    routes_df: pd.DataFrame,
    bundle: dict,
    v1_bundle: dict | None = None,
) -> None:
    """Render Tab 3: Live Demo theo 2 kịch bản (Kịch bản 1: Lập lịch V1; Kịch bản 2: Cảnh báo sớm 2–4h V2)."""
    is_v2_ready = bundle.get("delay15", {}).get("model_version") == "v2_operational"

    scenario_opts = []
    if is_v2_ready:
        scenario_opts.append("v2_op")
    if v1_bundle is not None or not is_v2_ready:
        scenario_opts.append("v1_sched")

    scenario_labels = {
        "v2_op": "Kịch bản 2: Cảnh báo sớm vận hành (2–4h trước giờ bay · ML V2)",
        "v1_sched": "Kịch bản 1: Lập kế hoạch khi mua vé (Trước chuyến bay · ML V1)",
    }
    scenario_mode = st.radio(
        "Chế độ dự báo theo vòng đời chuyến bay",
        options=scenario_opts,
        format_func=lambda k: scenario_labels[k],
        horizontal=True,
    )

    if scenario_mode == "v2_op":
        active_bundle = bundle
        st.markdown(
            '<p class="afda-insight"><strong>Kịch bản 2 (OCC & Hành khách cận giờ bay):</strong> Kết hợp lịch bay với tín hiệu tắc nghẽn '
            'thực tế tại sân bay đi/đến và hãng bay trong cửa sổ <strong>2–4 giờ trước khởi hành</strong> để cảnh báo sớm sự cố nghiêm trọng.</p>',
            unsafe_allow_html=True,
        )
    else:
        active_bundle = v1_bundle if v1_bundle is not None else bundle
        st.markdown(
            '<p class="afda-insight"><strong>Kịch bản 1 (Lập kế hoạch trước chuyến bay):</strong> Chỉ dùng thông tin lịch trình tĩnh '
            'để so sánh hãng hàng không và chọn khung giờ bay an toàn nhất ngay từ lúc đặt vé.</p>',
            unsafe_allow_html=True,
        )

    defaults = {
        "demo_carrier": "UA",
        "demo_origin": "ORD",
        "demo_dest": "EWR",
        "demo_month": 7,
        "demo_dow": 5,
        "demo_hour": 18,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

    carrier_opts = sorted(
        airlines_df[["op_carrier", "airline_name"]].drop_duplicates().to_dict("records"),
        key=lambda x: x["op_carrier"],
    )
    carrier_labels = {r["op_carrier"]: f"{r['op_carrier']} — {r['airline_name']}" for r in carrier_opts}
    carrier_keys = list(carrier_labels.keys())

    ap_opts = airports_df[airports_df["total_flights"] >= 10000].sort_values("total_flights", ascending=False)
    ap_labels = {
        r["origin"]: f"{r['origin']} — {r['city']}, {r['state']}" if pd.notna(r["city"]) else str(r["origin"])
        for _, r in ap_opts.iterrows()
    }
    ap_codes = list(ap_labels.keys())

    col_in, col_out = st.columns([1.08, 1.62], gap="large")

    op_state_delay: dict[str, float] | None = None
    op_state_severe: dict[str, float] | None = None

    with col_in:
        st.subheader("Thông tin chuyến bay")
        b1, b2 = st.columns(2)
        with b1:
            if st.button("Mẫu ít rủi ro (06h sáng)", width="stretch"):
                st.session_state.update({
                    "demo_carrier": "DL" if "DL" in carrier_keys else carrier_keys[0],
                    "demo_origin": "ATL" if "ATL" in ap_codes else ap_codes[0],
                    "demo_dest": "LAX" if "LAX" in ap_codes else ap_codes[1],
                    "demo_month": 9,
                    "demo_dow": 2,
                    "demo_hour": 6,
                    "demo_op_preset": "normal",
                })
                st.rerun()
        with b2:
            if st.button("Mẫu cao điểm (18h tối)", width="stretch"):
                st.session_state.update({
                    "demo_carrier": "UA" if "UA" in carrier_keys else carrier_keys[0],
                    "demo_origin": "ORD" if "ORD" in ap_codes else ap_codes[0],
                    "demo_dest": "EWR" if "EWR" in ap_codes else ap_codes[1],
                    "demo_month": 7,
                    "demo_dow": 5,
                    "demo_hour": 18,
                    "demo_op_preset": "moderate" if scenario_mode == "v2_op" else "normal",
                })
                st.rerun()

        carrier = st.selectbox("Hãng hàng không", options=carrier_keys, format_func=lambda k: carrier_labels[k], key="demo_carrier")
        origin = st.selectbox("Sân bay đi", options=ap_codes, format_func=lambda k: ap_labels[k], key="demo_origin")
        dest = st.selectbox("Sân bay đến", options=ap_codes, format_func=lambda k: ap_labels[k], key="demo_dest")

        c_m, c_d = st.columns(2)
        with c_m:
            month = st.selectbox("Tháng bay", options=list(range(1, 13)), key="demo_month")
        with c_d:
            dow = st.selectbox("Ngày trong tuần", options=list(DOW_LABELS.keys()), format_func=lambda k: DOW_LABELS[k], key="demo_dow")
        dep_hour = st.slider("Giờ khởi hành dự kiến", 0, 23, key="demo_hour", format="%02d:00")

        if scenario_mode == "v2_op":
            if "demo_op_preset" not in st.session_state:
                st.session_state["demo_op_preset"] = "normal"
            op_opts = ["normal", "moderate", "severe", "custom"]
            op_opt_labels = {
                "normal": OP_SCENARIOS["normal"]["label"],
                "moderate": OP_SCENARIOS["moderate"]["label"],
                "severe": OP_SCENARIOS["severe"]["label"],
                "custom": "Tùy chỉnh chỉ số sân bay 2–4h gần nhất",
            }
            op_preset = st.selectbox(
                "Tình trạng sân bay & hãng 2–4h gần nhất",
                options=op_opts,
                format_func=lambda k: op_opt_labels[k],
                key="demo_op_preset",
            )
            if op_preset != "custom":
                op_state_delay = get_op_state_from_preset(active_bundle, "delay15", op_preset)
                op_state_severe = get_op_state_from_preset(active_bundle, "severe", op_preset)
                st.caption(OP_SCENARIOS[op_preset]["description"])
            else:
                base_d = get_op_state_from_preset(active_bundle, "delay15", "normal")
                base_s = get_op_state_from_preset(active_bundle, "severe", "normal")
                sl1, sl2 = st.columns(2)
                with sl1:
                    lag_orig_del = st.slider("Trễ ≥15p tại sân bay đi (%)", 0, 90, 30, step=5) / 100.0
                    lag_orig_can = st.slider("Tỷ lệ hủy tại sân bay đi (%)", 0, 40, 3, step=1) / 100.0
                with sl2:
                    lag_orig_avg = st.slider("Trễ khởi hành TB (phút)", -5, 120, 20, step=5)
                    lag_dest_del = st.slider("Đến trễ tại sân bay đích (%)", 0, 90, 25, step=5) / 100.0
                custom_override = {
                    "origin_lag_delay_rate_2_4h": lag_orig_del,
                    "origin_lag_avg_dep_delay_2_4h": float(lag_orig_avg),
                    "origin_lag_cancel_rate_2_4h": lag_orig_can,
                    "origin_lag_severe_rate_2_4h": min(0.95, lag_orig_can + lag_orig_del * 0.45),
                    "dest_lag_arr_delay_rate_2_4h": lag_dest_del,
                    "carrier_lag_delay_rate_2_4h": round((lag_orig_del + lag_dest_del) * 0.45, 4),
                    "carrier_lag_cancel_rate_2_4h": round(lag_orig_can * 0.7, 4),
                }
                op_state_delay = {**base_d, **custom_override}
                op_state_severe = {**base_s, **custom_override}

        matched_route = routes_df[(routes_df["origin"] == origin) & (routes_df["dest"] == dest)]
        default_dist = float(matched_route["avg_distance"].iloc[0]) if len(matched_route) > 0 else 1000.0
        default_elapsed = round(default_dist / 7.5 + 45.0, 0)

        with st.expander("Tùy chỉnh khoảng cách & thời gian bay"):
            distance = st.number_input("Khoảng cách bay (dặm)", min_value=50.0, max_value=6000.0, value=default_dist, step=25.0)
            elapsed = st.number_input("Thời gian bay dự kiến (phút)", min_value=30.0, max_value=800.0, value=default_elapsed, step=5.0)

    with col_out:
        if origin == dest:
            st.warning("Sân bay đi và sân bay đến đang trùng nhau. Hãy chọn 2 sân bay khác nhau để xem dự báo.")
        else:
            delay_res = predict_flight(
                active_bundle, "delay15", carrier, origin, dest, month, dow, dep_hour, distance, elapsed, op_state=op_state_delay
            )
            severe_res = predict_flight(
                active_bundle, "severe", carrier, origin, dest, month, dow, dep_hour, distance, elapsed, op_state=op_state_severe
            )

            mode_badge = "ML V2 (Vận hành 2–4h)" if scenario_mode == "v2_op" else "ML V1 (Lịch bay tĩnh)"
            st.subheader(f"Kết quả dự báo: {origin} → {dest} ({carrier}, {dep_hour:02d}:00) · {mode_badge}")
            r1, r2 = st.columns(2)
            with r1:
                render_risk_card("Nguy cơ trễ từ 15 phút trở lên", delay_res)
            with r2:
                render_risk_card("Nguy cơ sự cố nghiêm trọng (Hủy / ≥ 60p)", severe_res)

            curve_delay = predict_24h_curve(
                active_bundle, "delay15", carrier, origin, dest, month, dow, distance, elapsed, op_state=op_state_delay
            )
            curve_severe = predict_24h_curve(
                active_bundle, "severe", carrier, origin, dest, month, dow, distance, elapsed, op_state=op_state_severe
            )
            best_hour = min(curve_delay, key=lambda x: x["probability"])

            st.markdown("##### Khuyến nghị")
            for rec in build_recommendations(delay_res, severe_res, best_hour, dep_hour):
                st.write(f"- {rec}")

            curve_df = pd.DataFrame({
                "Giờ khởi hành": [c["dep_hour"] for c in curve_delay],
                "Trễ ≥ 15p (%)": [c["probability_pct"] for c in curve_delay],
                "Sự cố nghiêm trọng (%)": [c["probability_pct"] for c in curve_severe],
            })
            fig_curve = px.line(
                curve_df,
                x="Giờ khởi hành",
                y=["Trễ ≥ 15p (%)", "Sự cố nghiêm trọng (%)"],
                markers=True,
                color_discrete_sequence=[PALETTE["navy"], PALETTE["red"]],
                title="Biến động rủi ro theo 24 khung giờ trong ngày",
                labels={"value": "Điểm rủi ro (%)", "variable": "Chỉ số", "Giờ khởi hành": "Giờ khởi hành (00h–23h)"},
            )
            fig_curve.add_vline(x=dep_hour, line_dash="dash", line_color=PALETTE["red"], annotation_text=f"Đang chọn ({dep_hour:02d}h)")
            fig_curve.add_vline(
                x=best_hour["dep_hour"],
                line_dash="dot",
                line_color=PALETTE["emerald"],
                annotation_text=f"Thấp nhất ({best_hour['dep_hour']:02d}h)",
                annotation_position="bottom right" if best_hour["dep_hour"] == dep_hour else "top right",
            )
            fig_curve.update_xaxes(dtick=2)
            style_plotly(fig_curve, height=320, top_legend=True)
            st.plotly_chart(fig_curve, width="stretch")

            with st.expander("Vì sao mô hình đưa ra mức dự báo này? (Chỉ số lịch sử & Tín hiệu 2–4h)"):
                f_d, f_s = delay_res["factors"], severe_res["factors"]
                explain_rows = [
                    {"Yếu tố đầu vào": "Tắc nghẽn tại sân bay đi theo giờ (lịch sử)", "Tỷ lệ trễ ≥ 15p": f"{f_d['origin_hour_rate']*100:.2f}%", "Tỷ lệ sự cố nặng": f"{f_s['origin_hour_rate']*100:.2f}%"},
                    {"Yếu tố đầu vào": "Lịch sử tuyến bay (2016–2017)", "Tỷ lệ trễ ≥ 15p": f"{f_d['route_rate']*100:.2f}%", "Tỷ lệ sự cố nặng": f"{f_s['route_rate']*100:.2f}%"},
                    {"Yếu tố đầu vào": "Lịch sử hãng hàng không (2016–2017)", "Tỷ lệ trễ ≥ 15p": f"{f_d['carrier_rate']*100:.2f}%", "Tỷ lệ sự cố nặng": f"{f_s['carrier_rate']*100:.2f}%"},
                    {"Yếu tố đầu vào": "Sân bay đi (trung bình lịch sử)", "Tỷ lệ trễ ≥ 15p": f"{f_d['origin_rate']*100:.2f}%", "Tỷ lệ sự cố nặng": f"{f_s['origin_rate']*100:.2f}%"},
                    {"Yếu tố đầu vào": "Sân bay đến (trung bình lịch sử)", "Tỷ lệ trễ ≥ 15p": f"{f_d['dest_rate']*100:.2f}%", "Tỷ lệ sự cố nặng": f"{f_s['dest_rate']*100:.2f}%"},
                    {"Yếu tố đầu vào": "Trung bình toàn hệ thống", "Tỷ lệ trễ ≥ 15p": f"{f_d['global_prior']*100:.2f}%", "Tỷ lệ sự cố nặng": f"{f_s['global_prior']*100:.2f}%"},
                ]
                if scenario_mode == "v2_op" and "origin_lag_delay_rate_2_4h" in f_d:
                    explain_rows = [
                        {"Yếu tố đầu vào": "[Vận hành 2–4h] Tỷ lệ trễ tại sân bay đi", "Tỷ lệ trễ ≥ 15p": f"{f_d['origin_lag_delay_rate_2_4h']*100:.1f}%", "Tỷ lệ sự cố nặng": f"{f_s['origin_lag_delay_rate_2_4h']*100:.1f}%"},
                        {"Yếu tố đầu vào": "[Vận hành 2–4h] Trễ khởi hành TB sân bay đi", "Tỷ lệ trễ ≥ 15p": f"{f_d['origin_lag_avg_dep_delay_2_4h']:.1f} phút", "Tỷ lệ sự cố nặng": f"{f_s['origin_lag_avg_dep_delay_2_4h']:.1f} phút"},
                        {"Yếu tố đầu vào": "[Vận hành 2–4h] Tỷ lệ hủy chuyến sân bay đi", "Tỷ lệ trễ ≥ 15p": f"{f_d['origin_lag_cancel_rate_2_4h']*100:.2f}%", "Tỷ lệ sự cố nặng": f"{f_s['origin_lag_cancel_rate_2_4h']*100:.2f}%"},
                        {"Yếu tố đầu vào": "[Vận hành 2–4h] Tỷ lệ đến trễ sân bay đích", "Tỷ lệ trễ ≥ 15p": f"{f_d['dest_lag_arr_delay_rate_2_4h']*100:.1f}%", "Tỷ lệ sự cố nặng": f"{f_s['dest_lag_arr_delay_rate_2_4h']*100:.1f}%"},
                    ] + explain_rows
                st.dataframe(pd.DataFrame(explain_rows), width="stretch", hide_index=True)


def render_tab_models_perf(
    metrics: dict,
    routes_df: pd.DataFrame,
    benchmark_df: pd.DataFrame | None,
    v1_metrics: dict | None = None,
) -> None:
    """Render Tab 4: Hiệu năng Spark/HDFS, đối chứng V1→V2, mô hình MLlib và Top tuyến bay."""
    is_v2_metrics = metrics.get("delay15", {}).get("model_version") == "v2_operational"
    d_best_key = metrics["delay15"]["best_model"]
    s_best_key = metrics["severe"]["best_model"]
    d_best = metrics["delay15"]["models"][d_best_key]
    s_best = metrics["severe"]["models"][s_best_key]

    if is_v2_metrics and v1_metrics is not None:
        v1_d = v1_metrics["delay15"]["models"][v1_metrics["delay15"]["best_model"]]
        v1_s = v1_metrics["severe"]["models"][v1_metrics["severe"]["best_model"]]
        mid_label = "Nâng cấp ROC-AUC (V1 → ML V2)"
        mid_val = f"{d_best['roc_auc']:.3f} / {s_best['roc_auc']:.3f}"
        mid_sub = (
            f"delay15 +{d_best['roc_auc'] - v1_d['roc_auc']:.3f} · "
            f"severe +{s_best['roc_auc'] - v1_s['roc_auc']:.3f} trên Test 2018"
        )
    else:
        mid_label = "Phân chia theo thời gian (Anti-Leakage)"
        mid_val = "16–17 → 2018"
        mid_sub = "Chỉ dùng đặc trưng trước giờ bay"

    st.markdown(
        f"""
        <div class="afda-kpi-row" style="grid-template-columns: repeat(3, minmax(0, 1fr));">
          <div class="afda-kpi">
            <div class="afda-kpi-label">Nén lưu trữ HDFS (CSV → Parquet)</div>
            <div class="afda-kpi-val">7.1 GB → 1.4 GB</div>
            <div class="afda-kpi-sub">Giảm ~5 lần dung lượng gốc</div>
          </div>
          <div class="afda-kpi">
            <div class="afda-kpi-label">{mid_label}</div>
            <div class="afda-kpi-val">{mid_val}</div>
            <div class="afda-kpi-sub">{mid_sub}</div>
          </div>
          <div class="afda-kpi">
            <div class="afda-kpi-label">Tốc độ suy luận Live Demo</div>
            <div class="afda-kpi-val">&lt; 5 ms</div>
            <div class="afda-kpi-sub">Tính trực tiếp từ trọng số MLlib</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if is_v2_metrics and v1_metrics is not None:
        st.subheader("Đối chứng Nâng cấp V1 (Lịch bay tĩnh) → V2 (Vận hành 2–4h trước giờ bay)")
        st.markdown(
            '<p class="afda-insight">So sánh mô hình tốt nhất của <strong>ML V1</strong> (68 chiều lịch bay tĩnh) '
            'với <strong>ML V2</strong> (bổ sung mật độ khai thác & tín hiệu Domino 2–4h trước giờ bay) trên cùng tập Test 2018.</p>',
            unsafe_allow_html=True,
        )
        ablation_rows = []
        ablation_plot = []
        metric_specs = [
            ("roc_auc", "ROC-AUC"),
            ("pr_auc", "PR-AUC"),
            ("recall", "Recall"),
            ("f1", "F1-Score"),
        ]
        for t_key, t_label in (("delay15", "Trễ ≥ 15 phút"), ("severe", "Sự cố nghiêm trọng")):
            v1_m_key = v1_metrics[t_key]["best_model"]
            v2_m_key = metrics[t_key]["best_model"]
            v1_m = v1_metrics[t_key]["models"][v1_m_key]
            v2_m = metrics[t_key]["models"][v2_m_key]
            for m_field, m_label in metric_specs:
                val1 = float(v1_m[m_field])
                val2 = float(v2_m[m_field])
                ablation_rows.append({
                    "Bài toán": t_label,
                    "Chỉ số": m_label,
                    "V1 Best": round(val1, 4),
                    "V2 Best": round(val2, 4),
                    "Cải thiện (Δ)": f"+{val2 - val1:.4f}" if val2 >= val1 else f"{val2 - val1:.4f}",
                })
                ablation_plot.extend([
                    {"Bài toán": t_label, "Chỉ số": m_label, "Phiên bản": "V1 (Lịch bay tĩnh)", "Giá trị": val1},
                    {"Bài toán": t_label, "Chỉ số": m_label, "Phiên bản": "V2 (Vận hành 2–4h)", "Giá trị": val2},
                ])

        ab_df = pd.DataFrame(ablation_plot)
        c_ab1, c_ab2 = st.columns(2)
        for col_obj, t_label in ((c_ab1, "Trễ ≥ 15 phút"), (c_ab2, "Sự cố nghiêm trọng")):
            with col_obj:
                sub_ab = ab_df[ab_df["Bài toán"] == t_label]
                fig_ab = px.bar(
                    sub_ab,
                    x="Chỉ số",
                    y="Giá trị",
                    color="Phiên bản",
                    barmode="group",
                    text=[f"{v:.3f}" for v in sub_ab["Giá trị"]],
                    color_discrete_sequence=[PALETTE["slate"], PALETTE["navy"]],
                    title=f"V1 vs V2 — {t_label}",
                    labels={"Giá trị": "Điểm đánh giá"},
                )
                fig_ab.update_traces(textposition="outside")
                fig_ab.update_yaxes(range=[0, min(1.05, max(float(sub_ab["Giá trị"].max()) * 1.18, 0.5))])
                style_plotly(fig_ab, height=330, top_legend=True)
                st.plotly_chart(fig_ab, width="stretch")

        with st.expander("Xem bảng đối chứng chi tiết V1 Best vs V2 Best"):
            st.dataframe(pd.DataFrame(ablation_rows), width="stretch", hide_index=True)

    st.subheader("Đối chiếu mô hình Spark MLlib trên tập kiểm thử năm 2018")
    rows_tbl = []
    for target_key, info in metrics.items():
        for model_key, m in info["models"].items():
            rows_tbl.append({
                "Bài toán": "Trễ ≥ 15 phút (delay15)" if target_key == "delay15" else "Sự cố nghiêm trọng (severe)",
                "Mô hình": MODEL_LABELS.get(model_key, model_key),
                "ROC-AUC": m["roc_auc"],
                "PR-AUC": m["pr_auc"],
                "F1-Score": m["f1"],
                "Recall": m["recall"],
                "Precision": m["precision"],
                "Accuracy": m["accuracy"],
                "Thời gian (s)": m["train_eval_sec"],
            })
    st.dataframe(pd.DataFrame(rows_tbl), width="stretch", hide_index=True)

    sel_target = st.radio(
        "Bài toán phân tích chi tiết",
        options=["delay15", "severe"],
        format_func=lambda x: "Dự đoán trễ ≥ 15 phút" if x == "delay15" else "Dự đoán sự cố nghiêm trọng (Hủy / ≥ 60p)",
        horizontal=True,
    )

    col_m1, col_m2 = st.columns(2)
    with col_m1:
        top_feats = metrics[sel_target].get("gbt_top_features") or metrics[sel_target].get("rf_top_features") or []
        if top_feats:
            fi_df = pd.DataFrame(top_feats[:10]).copy()
            fi_df["Yếu tố"] = fi_df["feature"].map(translate_feature)
            fi_df = fi_df.sort_values("importance")
            fig_fi = px.bar(
                fi_df,
                x="importance",
                y="Yếu tố",
                orientation="h",
                color_discrete_sequence=[PALETTE["navy"]],
                title="Top 10 yếu tố ảnh hưởng mạnh nhất",
                labels={"importance": "Mức độ quan trọng", "Yếu tố": ""},
            )
            style_plotly(fig_fi, height=370)
            st.plotly_chart(fig_fi, width="stretch")

    with col_m2:
        avail_models = list(metrics[sel_target]["models"].keys())
        best_key = metrics[sel_target].get("best_model")
        default_idx = avail_models.index(best_key) if best_key in avail_models else 0
        sel_cm_model = st.selectbox(
            "Mô hình xem ma trận nhầm lẫn",
            options=avail_models,
            index=default_idx,
            format_func=lambda k: MODEL_LABELS.get(k, k),
        )
        cm = metrics[sel_target]["models"][sel_cm_model]["confusion_matrix"]
        cm_mat = [[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]]
        fig_cm = px.imshow(
            cm_mat,
            text_auto=",",
            x=["Dự đoán: Không", "Dự đoán: Có"],
            y=["Thực tế: Không", "Thực tế: Có"],
            color_continuous_scale=NAVY_SCALE,
            labels={"color": "Số chuyến"},
            title=f"Ma trận nhầm lẫn trên Test 2018 ({MODEL_LABELS.get(sel_cm_model, sel_cm_model)})",
        )
        style_plotly(fig_cm, height=370)
        st.plotly_chart(fig_cm, width="stretch")

    # Phase B optional: Benchmark results (Parquet vs CSV vs Pandas)
    st.subheader("Benchmark hiệu năng lưu trữ và xử lý phân tán")
    if benchmark_df is None:
        st.caption(
            "Chưa có tệp `exports/analytics/benchmark_results.csv`. "
            "Biểu đồ và bảng đối chiếu Spark Parquet, Spark CSV và Pandas sẽ tự động hiển thị sau khi chạy `04_benchmark.py`."
        )
    else:
        bm = benchmark_df.copy()
        bm["Phương án"] = bm["method"].map(lambda x: BENCH_METHOD_VI.get(str(x), str(x)))
        bm["Tác vụ"] = bm["task_name"].map(lambda x: BENCH_TASK_VI.get(str(x), str(x)))
        bm["Nhãn chạy"] = bm["Phương án"] + " (" + bm["dataset_scope"].astype(str) + ")"

        fig_bm = px.bar(
            bm,
            x="Tác vụ",
            y="elapsed_sec",
            color="Nhãn chạy",
            barmode="group",
            text=[f"{v:.2f}s" for v in bm["elapsed_sec"]],
            color_discrete_sequence=[PALETTE["navy"], PALETTE["blue"], PALETTE["amber"], PALETTE["red"], PALETTE["slate"]],
            title="Thời gian thực thi theo phương án và tác vụ (thấp hơn là nhanh hơn)",
            labels={"elapsed_sec": "Thời gian (giây)", "Tác vụ": "Tác vụ kiểm thử", "Nhãn chạy": "Phương án & Phạm vi"},
        )
        fig_bm.update_traces(textposition="outside")
        fig_bm.update_yaxes(range=[0, max(float(bm["elapsed_sec"].max()) * 1.18, 1.0)])
        style_plotly(fig_bm, height=360, top_legend=True)
        st.plotly_chart(fig_bm, width="stretch")

        bm_tbl = format_display_cols(
            bm[[
                "Phương án",
                "dataset_scope",
                "Tác vụ",
                "elapsed_sec",
                "storage_gb",
                "notes",
            ]].rename(columns={
                "dataset_scope": "Phạm vi dữ liệu",
                "elapsed_sec": "Thời gian (giây)",
                "storage_gb": "Dung lượng (GB)",
                "notes": "Ghi chú thực nghiệm",
            }),
            float_cols=("Thời gian (giây)", "Dung lượng (GB)"),
        )
        st.dataframe(bm_tbl, width="stretch", hide_index=True)

    with st.expander("Xem Top 15 tuyến bay có tỷ lệ sự cố nghiêm trọng cao nhất (≥ 10,000 chuyến)"):
        top_r = routes_df[routes_df["total_flights"] >= 10000].nlargest(15, "pct_severe_event").copy()
        top_r["Tuyến bay"] = top_r["origin"] + " → " + top_r["dest"]
        top_r_tbl = format_display_cols(
            top_r[[
                "Tuyến bay",
                "origin_city",
                "dest_city",
                "total_flights",
                "pct_delayed_15",
                "pct_severe_event",
                "pct_cancelled",
                "avg_arr_delay",
            ]].rename(columns={
                "origin_city": "Thành phố đi",
                "dest_city": "Thành phố đến",
                "total_flights": "Tổng chuyến bay",
                "pct_delayed_15": "Tỷ lệ trễ ≥ 15p (%)",
                "pct_severe_event": "Sự cố nặng (%)",
                "pct_cancelled": "Tỷ lệ hủy (%)",
                "avg_arr_delay": "Trễ đến TB (phút)",
            }),
            int_cols=("Tổng chuyến bay",),
            pct_cols=("Tỷ lệ trễ ≥ 15p (%)", "Sự cố nặng (%)", "Tỷ lệ hủy (%)"),
            float_cols=("Trễ đến TB (phút)",),
        )
        st.dataframe(top_r_tbl, width="stretch", hide_index=True)


def main():
    st.title("AFDA — Phân tích & Dự báo Trễ Chuyến Bay (2009–2018)")
    st.markdown(
        '<p class="afda-subtitle">Phân tích 61,556,964 chuyến bay nội địa Hoa Kỳ trên cụm Hadoop HDFS và Apache Spark 4.2.1.</p>',
        unsafe_allow_html=True,
    )

    try:
        data = load_analytics_data()
        metrics, bundle = load_model_artifacts()
        v1_metrics, v1_bundle = load_v1_baseline_artifacts()
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.stop()

    domino_df = load_optional_csv("domino_hourly")
    extreme_df = load_optional_csv("extreme_days")
    clusters_df = load_optional_csv("airport_clusters")
    benchmark_df = load_optional_csv("benchmark_results")

    kpi_df = data["kpi_yearly"]
    causes_df = data["delay_causes_yearly"]
    airports_df = data["airport_stats"]
    airlines_df = data["airline_stats"]
    heatmap_df = data["time_heatmap"]
    routes_df = data["top_routes"]
    cancel_df = data["cancellation_reasons"]

    with st.sidebar:
        st.subheader("Bộ lọc dữ liệu")
        year_min, year_max = int(kpi_df["year"].min()), int(kpi_df["year"].max())
        year_range = st.slider("Khoảng năm phân tích", year_min, year_max, (year_min, year_max))
        min_airport_flights = st.select_slider(
            "Ngưỡng chuyến bay tối thiểu của sân bay",
            options=[1000, 10000, 50000, 100000, 500000],
            value=50000,
            format_func=lambda x: f"{x:,} chuyến",
        )
        st.divider()
        st.caption(
            "Dữ liệu sạch lưu tại HDFS `/data/clean/flights/` (1.4 GB Parquet từ 7.1 GB CSV gốc). "
            "Mô hình MLlib huấn luyện trên 2016–2017 và kiểm thử trên 2018."
        )

    kpi_f = kpi_df[(kpi_df["year"] >= year_range[0]) & (kpi_df["year"] <= year_range[1])]
    causes_f = causes_df[(causes_df["year"] >= year_range[0]) & (causes_df["year"] <= year_range[1])]
    cancel_f = cancel_df[(cancel_df["year"] >= year_range[0]) & (cancel_df["year"] <= year_range[1])]

    tab1, tab2, tab3, tab4 = st.tabs([
        "Toàn cảnh",
        "Nguyên nhân & Giờ bay",
        "Dự báo chuyến bay",
        "Hiệu năng & Mô hình",
    ])

    with tab1:
        render_tab_overview(kpi_f, airports_df, clusters_df, extreme_df, year_range, min_airport_flights)
    with tab2:
        render_tab_causes(causes_f, heatmap_df, airlines_df, cancel_f, domino_df, year_range)
    with tab3:
        render_tab_predict(airlines_df, airports_df, routes_df, bundle, v1_bundle)
    with tab4:
        render_tab_models_perf(metrics, routes_df, benchmark_df, v1_metrics)


if __name__ == "__main__":
    main()
