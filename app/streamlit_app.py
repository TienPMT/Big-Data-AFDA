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

from predictor import build_recommendations, load_inference_bundle, predict_24h_curve, predict_flight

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

FEATURE_VI_MAP = {
    "origin_hour_rate": "Tắc nghẽn sân bay đi theo giờ",
    "route_rate": "Tỷ lệ trễ lịch sử của tuyến bay",
    "carrier_rate": "Tỷ lệ trễ lịch sử của hãng bay",
    "origin_rate": "Mức độ trễ chung của sân bay đi",
    "dest_rate": "Mức độ trễ chung của sân bay đến",
    "hour_rate": "Mức độ trễ theo khung giờ chung",
    "month_cos": "Tính mùa vụ theo tháng (chu kỳ cos)",
    "month_sin": "Tính mùa vụ theo tháng (chu kỳ sin)",
    "hour_sin": "Chu kỳ giờ khởi hành (sin)",
    "hour_cos": "Chu kỳ giờ khởi hành (cos)",
    "is_weekend": "Chuyến bay cuối tuần",
    "distance": "Khoảng cách đường bay",
    "crs_elapsed_time": "Thời gian bay theo lịch trình",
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


def style_plotly(fig: go.Figure, height: int = 380) -> go.Figure:
    """Apply clean Swiss-style aviation theme to Plotly figures."""
    fig.update_layout(
        height=height,
        font=dict(family="Fira Sans, sans-serif", color="#0F172A", size=12),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=16, r=16, t=42, b=24),
        title=dict(font=dict(size=15, color="#0F2942")),
        hoverlabel=dict(bgcolor="#FFFFFF", bordercolor="#CBD5E1", font=dict(color="#0F172A")),
    )
    fig.update_xaxes(showgrid=False, linecolor="#CBD5E1")
    fig.update_yaxes(gridcolor="#F1F5F9", zeroline=False)
    return fig


def translate_feature(raw_name: str) -> str:
    if raw_name in FEATURE_VI_MAP:
        return FEATURE_VI_MAP[raw_name]
    if raw_name.startswith("month_str="):
        return f"Tháng {raw_name.split('=', 1)[1]}"
    if raw_name.startswith("dow_str="):
        d = int(raw_name.split("=", 1)[1])
        return DOW_LABELS.get(d, raw_name)
    if raw_name.startswith("hour_str="):
        return f"Khung {int(raw_name.split('=', 1)[1]):02d}:00"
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
def load_model_artifacts() -> tuple[dict, dict]:
    metrics_path = MODELS_DIR / "metrics.json"
    bundle_path = MODELS_DIR / "inference_bundle.json"
    if not metrics_path.exists() or not bundle_path.exists():
        raise FileNotFoundError(f"Thiếu dữ liệu mô hình trong {MODELS_DIR}. Hãy chạy spark/jobs/03_model.py trước.")
    with open(metrics_path, "r", encoding="utf-8") as f:
        metrics = json.load(f)
    return metrics, load_inference_bundle(bundle_path)


def main():
    st.title("AFDA — Phân tích & Dự báo Trễ Chuyến Bay (2009–2018)")
    st.markdown(
        '<p class="afda-subtitle">Phân tích 61,556,964 chuyến bay nội địa Hoa Kỳ trên cụm Hadoop HDFS và Apache Spark 4.2.1.</p>',
        unsafe_allow_html=True,
    )

    try:
        data = load_analytics_data()
        metrics, bundle = load_model_artifacts()
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.stop()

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

    # ==================== TAB 1: TOÀN CẢNH ====================
    with tab1:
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

        ap_map = airports_df[
            (airports_df["total_flights"] >= min_airport_flights)
            & airports_df["latitude"].notna()
            & airports_df["longitude"].notna()
        ].copy()

        map_metric = st.radio(
            "Chỉ số hiển thị trên bản đồ sân bay",
            options=["pct_delayed_15", "pct_severe_event"],
            format_func=lambda x: "Tỷ lệ trễ ≥ 15 phút (%)" if x == "pct_delayed_15" else "Tỷ lệ sự cố nghiêm trọng (%)",
            horizontal=True,
        )

        fig_geo = px.scatter_geo(
            ap_map,
            lat="latitude",
            lon="longitude",
            size="total_flights",
            color=map_metric,
            hover_name="airport_name",
            hover_data={
                "origin": True,
                "city": True,
                "state": True,
                "total_flights": ":,",
                "pct_delayed_15": ":.2f",
                "pct_severe_event": ":.2f",
                "latitude": False,
                "longitude": False,
            },
            color_continuous_scale=HEAT_SCALE,
            size_max=34,
            scope="usa",
            title=f"Bản đồ mức độ rủi ro tại {len(ap_map)} sân bay chính (≥ {min_airport_flights:,} chuyến)",
        )
        fig_geo.update_geos(
            bgcolor="rgba(0,0,0,0)",
            landcolor="#F1F5F9",
            lakecolor="#FFFFFF",
            subunitcolor="#CBD5E1",
            countrycolor="#94A3B8",
        )
        style_plotly(fig_geo, height=450)
        fig_geo.update_layout(margin=dict(l=0, r=0, t=40, b=0))
        st.plotly_chart(fig_geo, width="stretch")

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
            )
        )
        fig_trend.add_trace(
            go.Scatter(
                x=kpi_f["year"],
                y=kpi_f["pct_severe_event"],
                name="Sự cố nghiêm trọng (%)",
                mode="lines+markers",
                line=dict(color=PALETTE["red"], width=2.5),
            )
        )
        fig_trend.update_xaxes(dtick=1)
        fig_trend.update_yaxes(title_text="Tỷ lệ (%)", range=[0, max(kpi_f["pct_delayed_15"].max() + 5, 25)])
        style_plotly(fig_trend, height=320)
        fig_trend.update_layout(title="Diễn biến tỷ lệ trễ và sự cố nghiêm trọng theo năm", legend=dict(orientation="h", y=1.15))
        st.plotly_chart(fig_trend, width="stretch")

        with st.expander("Xem bảng xếp hạng Top 15 sân bay bận rộn và trễ nhiều nhất"):
            c_ap1, c_ap2 = st.columns(2)
            with c_ap1:
                st.caption("Top 15 sân bay có sản lượng cao nhất")
                st.dataframe(
                    ap_map.nlargest(15, "total_flights")[["origin", "city", "state", "total_flights", "pct_delayed_15", "pct_severe_event"]],
                    width="stretch",
                    hide_index=True,
                )
            with c_ap2:
                st.caption("Top 15 sân bay có tỷ lệ trễ ≥ 15p cao nhất")
                st.dataframe(
                    ap_map.nlargest(15, "pct_delayed_15")[["origin", "city", "state", "total_flights", "pct_delayed_15", "pct_severe_event"]],
                    width="stretch",
                    hide_index=True,
                )

    # ==================== TAB 2: NGUYÊN NHÂN & GIỜ BAY ====================
    with tab2:
        view_mode = st.radio(
            "Chế độ xem",
            options=["causes_hours", "airlines_seasons"],
            format_func=lambda x: "5 nguyên nhân & Khung giờ bay" if x == "causes_hours" else "So sánh hãng bay & Mùa vụ hủy chuyến",
            horizontal=True,
            label_visibility="collapsed",
        )

        if view_mode == "causes_hours":
            cause_totals = []
            for col, label in CAUSE_ITEMS:
                cause_totals.append({"Nguyên nhân": label, "Phút": float(causes_f[col].sum())})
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
            )
            fig_c.update_traces(textposition="outside")
            fig_c.update_xaxes(range=[0, max(c_df["Tỷ trọng (%)"].max() + 8, 48)])
            style_plotly(fig_c, height=300)
            st.plotly_chart(fig_c, width="stretch")

            hm_pivot = heatmap_df.pivot(index="day_of_week", columns="dep_hour", values="pct_delayed_15")
            hm_pivot.index = [DOW_LABELS.get(int(i), str(i)) for i in hm_pivot.index]
            fig_hm = px.imshow(
                hm_pivot,
                aspect="auto",
                color_continuous_scale=HEAT_SCALE,
                labels={"x": "Giờ khởi hành dự kiến (00h–23h)", "y": "Ngày trong tuần", "color": "% Trễ ≥15p"},
                title="Tỷ lệ trễ theo Thứ × Giờ khởi hành (Khung 05h–08h sáng ổn định nhất; tắc nghẽn dồn vào 17h–21h)",
            )
            style_plotly(fig_hm, height=350)
            st.plotly_chart(fig_hm, width="stretch")

        else:
            top12 = airlines_df.nlargest(12, "total_flights").sort_values("pct_delayed_15")
            st.markdown(
                '<p class="afda-insight"><strong>So sánh 12 hãng lớn nhất:</strong> Delta (DL) và Alaska (AS) giữ tỷ lệ trễ thấp nhất (~13.5%–15.1%), '
                'trong khi JetBlue (B6) và ExpressJet (EV) có mức trễ trên 22%.</p>',
                unsafe_allow_html=True,
            )

            fig_al = px.bar(
                top12,
                x="pct_delayed_15",
                y="airline_name",
                orientation="h",
                text=[f"{v:.1f}%" for v in top12["pct_delayed_15"]],
                color="pct_severe_event",
                color_continuous_scale=HEAT_SCALE,
                hover_data={"total_flights": ":,", "pct_cancelled": ":.2f", "airline_name": False},
                title="Tỷ lệ trễ ≥ 15 phút của 12 hãng bay có sản lượng cao nhất",
                labels={"pct_delayed_15": "Tỷ lệ trễ ≥ 15p (%)", "airline_name": "Hãng hàng không", "pct_severe_event": "% Nghiêm trọng"},
            )
            fig_al.update_traces(textposition="outside")
            fig_al.update_xaxes(range=[0, 29])
            style_plotly(fig_al, height=400)
            st.plotly_chart(fig_al, width="stretch")

            cancel_mo = cancel_f.groupby(["month", "cancellation_reason"], as_index=False)["cancelled_flights"].sum()
            reason_vi = {
                "Carrier": "Nội bộ hãng (A)",
                "Weather": "Thời tiết (B)",
                "National Air System (NAS)": "Không lưu NAS (C)",
                "Security": "An ninh (D)",
                "Unknown": "Khác",
            }
            cancel_mo["Lý do"] = cancel_mo["cancellation_reason"].map(reason_vi).fillna(cancel_mo["cancellation_reason"])
            fig_cm = px.bar(
                cancel_mo,
                x="month",
                y="cancelled_flights",
                color="Lý do",
                color_discrete_sequence=[PALETTE["navy"], PALETTE["blue"], PALETTE["amber"], PALETTE["red"], PALETTE["muted"]],
                title="Mùa vụ hủy chuyến theo tháng (Cao điểm bão tuyết Tháng 1–3)",
                labels={"month": "Tháng", "cancelled_flights": "Số chuyến hủy"},
            )
            fig_cm.update_xaxes(dtick=1)
            style_plotly(fig_cm, height=340)
            st.plotly_chart(fig_cm, width="stretch")

    # ==================== TAB 3: DỰ BÁO CHUYẾN BAY (LIVE DEMO) ====================
    with tab3:
        st.markdown(
            '<p class="afda-insight">Chọn thông tin chuyến bay trước giờ khởi hành để hệ thống dự báo xác suất trễ và gợi ý khung giờ ít rủi ro hơn.</p>',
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

        col_in, col_out = st.columns([1.05, 1.65], gap="large")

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

            matched_route = routes_df[(routes_df["origin"] == origin) & (routes_df["dest"] == dest)]
            default_dist = float(matched_route["avg_distance"].iloc[0]) if len(matched_route) > 0 else 1000.0
            default_elapsed = round(default_dist / 7.5 + 45.0, 0)

            with st.expander("Tùy chỉnh khoảng cách & thời gian bay"):
                distance = st.number_input("Khoảng cách bay (dặm)", min_value=50.0, max_value=6000.0, value=default_dist, step=25.0)
                elapsed = st.number_input("Thời gian bay dự kiến (phút)", min_value=30.0, max_value=800.0, value=default_elapsed, step=5.0)

        with col_out:
            if origin == dest:
                st.warning("Sân bay đi và sân bay đến đang trùng nhau. Hãy chọn 2 sân bay khác nhau.")
                st.stop()

            delay_res = predict_flight(bundle, "delay15", carrier, origin, dest, month, dow, dep_hour, distance, elapsed)
            severe_res = predict_flight(bundle, "severe", carrier, origin, dest, month, dow, dep_hour, distance, elapsed)

            st.subheader(f"Kết quả dự báo: {origin} → {dest} ({carrier}, {dep_hour:02d}:00)")
            r1, r2 = st.columns(2)
            with r1:
                render_risk_card("Nguy cơ trễ từ 15 phút trở lên", delay_res)
            with r2:
                render_risk_card("Nguy cơ sự cố nghiêm trọng (Hủy / ≥ 60p)", severe_res)

            curve_delay = predict_24h_curve(bundle, "delay15", carrier, origin, dest, month, dow, distance, elapsed)
            curve_severe = predict_24h_curve(bundle, "severe", carrier, origin, dest, month, dow, distance, elapsed)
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
                labels={"value": "Điểm rủi ro (%)", "variable": "Chỉ số"},
            )
            fig_curve.add_vline(x=dep_hour, line_dash="dash", line_color=PALETTE["red"], annotation_text=f"Đang chọn ({dep_hour:02d}h)")
            fig_curve.add_vline(x=best_hour["dep_hour"], line_dash="dot", line_color=PALETTE["emerald"], annotation_text=f"Thấp nhất ({best_hour['dep_hour']:02d}h)")
            fig_curve.update_xaxes(dtick=2)
            style_plotly(fig_curve, height=300)
            fig_curve.update_layout(legend=dict(orientation="h", y=1.15))
            st.plotly_chart(fig_curve, width="stretch")

            with st.expander("Vì sao mô hình đưa ra mức dự báo này? (Chỉ số lịch sử 2016–2017)"):
                f_d, f_s = delay_res["factors"], severe_res["factors"]
                explain_df = pd.DataFrame([
                    {"Yếu tố lịch sử": "Tắc nghẽn tại sân bay đi theo giờ", "Tỷ lệ trễ ≥ 15p": f"{f_d['origin_hour_rate']*100:.2f}%", "Tỷ lệ sự cố nặng": f"{f_s['origin_hour_rate']*100:.2f}%"},
                    {"Yếu tố lịch sử": "Lịch sử tuyến bay", "Tỷ lệ trễ ≥ 15p": f"{f_d['route_rate']*100:.2f}%", "Tỷ lệ sự cố nặng": f"{f_s['route_rate']*100:.2f}%"},
                    {"Yếu tố lịch sử": "Lịch sử hãng hàng không", "Tỷ lệ trễ ≥ 15p": f"{f_d['carrier_rate']*100:.2f}%", "Tỷ lệ sự cố nặng": f"{f_s['carrier_rate']*100:.2f}%"},
                    {"Yếu tố lịch sử": "Sân bay đi", "Tỷ lệ trễ ≥ 15p": f"{f_d['origin_rate']*100:.2f}%", "Tỷ lệ sự cố nặng": f"{f_s['origin_rate']*100:.2f}%"},
                    {"Yếu tố lịch sử": "Sân bay đến", "Tỷ lệ trễ ≥ 15p": f"{f_d['dest_rate']*100:.2f}%", "Tỷ lệ sự cố nặng": f"{f_s['dest_rate']*100:.2f}%"},
                    {"Yếu tố lịch sử": "Trung bình toàn hệ thống", "Tỷ lệ trễ ≥ 15p": f"{f_d['global_prior']*100:.2f}%", "Tỷ lệ sự cố nặng": f"{f_s['global_prior']*100:.2f}%"},
                ])
                st.dataframe(explain_df, width="stretch", hide_index=True)

    # ==================== TAB 4: HIỆU NĂNG & MÔ HÌNH ====================
    with tab4:
        st.markdown(
            """
            <div class="afda-kpi-row" style="grid-template-columns: repeat(3, minmax(0, 1fr));">
              <div class="afda-kpi">
                <div class="afda-kpi-label">Nén lưu trữ HDFS (CSV → Parquet)</div>
                <div class="afda-kpi-val">7.1 GB → 1.4 GB</div>
                <div class="afda-kpi-sub">Giảm ~5 lần dung lượng gốc</div>
              </div>
              <div class="afda-kpi">
                <div class="afda-kpi-label">Phân chia theo thời gian (Anti-Leakage)</div>
                <div class="afda-kpi-val">16–17 → 2018</div>
                <div class="afda-kpi-sub">Chỉ dùng đặc trưng trước giờ bay</div>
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

        st.subheader("Đối chiếu mô hình Spark MLlib trên tập kiểm thử năm 2018")
        MODEL_LABELS = {
            "logistic_regression": "Logistic Regression",
            "random_forest": "Random Forest",
            "gbt": "GBTClassifier",
        }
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
                title=f"Ma trận nhầm lẫn trên Test 2018 ({MODEL_LABELS.get(sel_cm_model, sel_cm_model)})",
            )
            style_plotly(fig_cm, height=370)
            st.plotly_chart(fig_cm, width="stretch")

        with st.expander("Xem Top 15 tuyến bay có tỷ lệ sự cố nghiêm trọng cao nhất (≥ 10,000 chuyến)"):
            top_r = routes_df[routes_df["total_flights"] >= 10000].nlargest(15, "pct_severe_event").copy()
            top_r["Tuyến bay"] = top_r["origin"] + " → " + top_r["dest"]
            st.dataframe(
                top_r[["Tuyến bay", "origin_city", "dest_city", "total_flights", "pct_delayed_15", "pct_severe_event", "pct_cancelled", "avg_arr_delay"]],
                width="stretch",
                hide_index=True,
            )


if __name__ == "__main__":
    main()
