"""AFDA — Airline Flight Delay Analysis Dashboard (Block 5 MVP).

Chạy từ thư mục gốc AFDA:
  streamlit run app/streamlit_app.py --server.port 8501
"""
import json
from pathlib import Path
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from predictor import build_recommendations, load_inference_bundle, predict_24h_curve, predict_flight

BASE_DIR = Path(__file__).resolve().parent.parent
EXPORTS_DIR = BASE_DIR / "exports"
ANALYTICS_DIR = EXPORTS_DIR / "analytics"
MODELS_DIR = EXPORTS_DIR / "models"

DOW_LABELS = {
    1: "Thứ 2",
    2: "Thứ 3",
    3: "Thứ 4",
    4: "Thứ 5",
    5: "Thứ 6",
    6: "Thứ 7",
    7: "Chủ nhật",
}

CAUSE_LABELS = {
    "pct_late_aircraft": "Máy bay đến trễ (LateAircraft)",
    "pct_carrier": "Nội bộ hãng (Carrier)",
    "pct_nas": "Không lưu (NAS)",
    "pct_weather": "Thời tiết (Weather)",
    "pct_security": "An ninh (Security)",
}


st.set_page_config(
    page_title="AFDA — Phân tích & Dự báo Trễ Chuyến Bay (2009–2018)",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded",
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
            raise FileNotFoundError(f"Thiếu file {path}. Hãy chạy spark/jobs/02_aggregate.py trước.")
        data[name] = pd.read_csv(path)
    return data


@st.cache_data
def load_model_artifacts() -> tuple[dict, dict]:
    metrics_path = MODELS_DIR / "metrics.json"
    bundle_path = MODELS_DIR / "inference_bundle.json"
    if not metrics_path.exists() or not bundle_path.exists():
        raise FileNotFoundError(f"Thiếu metrics.json hoặc inference_bundle.json trong {MODELS_DIR}. Hãy chạy 03_model.py.")
    with open(metrics_path, "r", encoding="utf-8") as f:
        metrics = json.load(f)
    bundle = load_inference_bundle(bundle_path)
    return metrics, bundle


def build_gauge(title: str, prob: float, risk_level: str, risk_color: str) -> go.Figure:
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=round(prob * 100.0, 1),
            number={"suffix": "%", "font": {"size": 34}},
            title={"text": f"{title}<br><span style='font-size:14px;color:{risk_color}'>Mức rủi ro: {risk_level}</span>"},
            gauge={
                "axis": {"range": [0, 100], "ticksuffix": "%"},
                "bar": {"color": risk_color},
                "steps": [
                    {"range": [0, 40], "color": "#e8f5e9"},
                    {"range": [40, 60], "color": "#fff3e0"},
                    {"range": [60, 100], "color": "#ffebee"},
                ],
                "threshold": {"line": {"color": "#333", "width": 3}, "thickness": 0.75, "value": 50},
            },
        )
    )
    fig.update_layout(height=270, margin=dict(l=20, r=20, t=55, b=15))
    return fig


def main():
    st.title("✈️ AFDA — Hệ thống Phân tích & Dự báo Trễ Chuyến Bay (2009–2018)")
    st.caption(
        "Đề tài 7 (Môn Dữ liệu lớn — HUIT) | Lưu trữ phân tán: **Hadoop HDFS** · Xử lý & MLlib: **Apache Spark 4.2.1** · Trực quan hóa: **Streamlit + Plotly**"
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

    # Sidebar
    with st.sidebar:
        st.header("⚙️ Bộ lọc & Thông tin cụm")
        year_min, year_max = int(kpi_df["year"].min()), int(kpi_df["year"].max())
        year_range = st.slider("Khoảng năm phân tích", year_min, year_max, (year_min, year_max))
        min_airport_flights = st.select_slider(
            "Sản lượng sân bay tối thiểu (10 năm)",
            options=[1000, 10000, 50000, 100000, 500000],
            value=50000,
            format_func=lambda x: f"{x:,} chuyến",
        )
        st.divider()
        st.markdown(
            "**Tóm tắt hạ tầng Big Data:**\n"
            "- Tổng dữ liệu sạch: **61,556,964** dòng\n"
            "- Raw CSV (HDFS): **7.1 GB**\n"
            "- Clean Parquet (HDFS): **1.4 GB** (*giảm ~5x*)\n"
            "- Time-based ML Split: Train `2016–2017` / Test `2018`"
        )

    kpi_f = kpi_df[(kpi_df["year"] >= year_range[0]) & (kpi_df["year"] <= year_range[1])]
    causes_f = causes_df[(causes_df["year"] >= year_range[0]) & (causes_df["year"] <= year_range[1])]
    cancel_f = cancel_df[(cancel_df["year"] >= year_range[0]) & (cancel_df["year"] <= year_range[1])]

    tab1, tab2, tab3, tab4 = st.tabs([
        "🗺️ 1. Tổng quan & Bản đồ sân bay",
        "🕒 2. Nguyên nhân Delay & Khung giờ",
        "🤖 3. Sự kiện nghiêm trọng & Spark MLlib",
        "🎯 4. Live Demo Dự đoán",
    ])

    # ================= TAB 1: OVERVIEW & GEO MAP =================
    with tab1:
        tot_flights = int(kpi_f["total_flights"].sum())
        tot_cancelled = int(kpi_f["cancelled_flights"].sum())
        tot_delayed = int(kpi_f["delayed_15_flights"].sum())
        tot_severe = int(kpi_f["severe_event_flights"].sum())
        non_cancelled = max(tot_flights - tot_cancelled, 1)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Tổng số chuyến bay", f"{tot_flights:,}")
        c2.metric("Tỷ lệ trễ ≥ 15 phút", f"{tot_delayed * 100 / non_cancelled:.2f}%", f"{tot_delayed:,} chuyến")
        c3.metric("Tỷ lệ hủy chuyến", f"{tot_cancelled * 100 / max(tot_flights, 1):.2f}%", f"{tot_cancelled:,} chuyến")
        c4.metric("Sự kiện nghiêm trọng (Hủy / ≥60p)", f"{tot_severe * 100 / max(tot_flights, 1):.2f}%", f"{tot_severe:,} chuyến")

        st.subheader(f"Xu hướng vận hành hàng không giai đoạn {year_range[0]}–{year_range[1]}")
        fig_trend = make_subplots(specs=[[{"secondary_y": True}]])
        fig_trend.add_trace(
            go.Bar(x=kpi_f["year"], y=kpi_f["total_flights"], name="Tổng chuyến bay", marker_color="#90caf9", opacity=0.65),
            secondary_y=False,
        )
        fig_trend.add_trace(
            go.Scatter(x=kpi_f["year"], y=kpi_f["pct_delayed_15"], name="% Trễ ≥ 15p", mode="lines+markers", line=dict(color="#ef6c00", width=3)),
            secondary_y=True,
        )
        fig_trend.add_trace(
            go.Scatter(x=kpi_f["year"], y=kpi_f["pct_severe_event"], name="% Sự cố nghiêm trọng", mode="lines+markers", line=dict(color="#c62828", width=2.5)),
            secondary_y=True,
        )
        fig_trend.add_trace(
            go.Scatter(x=kpi_f["year"], y=kpi_f["pct_cancelled"], name="% Hủy chuyến", mode="lines+markers", line=dict(color="#5e35b1", dash="dot")),
            secondary_y=True,
        )
        fig_trend.update_yaxes(title_text="Số chuyến bay", secondary_y=False)
        fig_trend.update_yaxes(title_text="Tỷ lệ (%)", secondary_y=True)
        fig_trend.update_layout(height=380, legend=dict(orientation="h", y=1.12))
        st.plotly_chart(fig_trend, use_container_width=True)

        st.subheader("Bản đồ phân bố sân bay Hoa Kỳ (Broadcast Join `airports.csv`)")
        map_metric = st.selectbox(
            "Chỉ số hiển thị màu trên bản đồ",
            options=["pct_delayed_15", "pct_severe_event", "pct_cancelled", "avg_arr_delay"],
            format_func=lambda x: {
                "pct_delayed_15": "Tỷ lệ trễ ≥ 15 phút (%)",
                "pct_severe_event": "Tỷ lệ sự cố nghiêm trọng (%)",
                "pct_cancelled": "Tỷ lệ hủy chuyến (%)",
                "avg_arr_delay": "Thời gian trễ đến TB (phút)",
            }[x],
        )
        ap_map = airports_df[
            (airports_df["total_flights"] >= min_airport_flights)
            & airports_df["latitude"].notna()
            & airports_df["longitude"].notna()
        ].copy()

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
                "pct_cancelled": ":.2f",
                "latitude": False,
                "longitude": False,
            },
            color_continuous_scale="YlOrRd",
            size_max=34,
            scope="usa",
            title=f"Các sân bay có từ {min_airport_flights:,}+ chuyến bay ({len(ap_map)} sân bay)",
        )
        fig_geo.update_layout(height=470, margin=dict(l=0, r=0, t=40, b=0))
        st.plotly_chart(fig_geo, use_container_width=True)

        col_l, col_r = st.columns(2)
        with col_l:
            top_busy = ap_map.nlargest(15, "total_flights").sort_values("total_flights")
            fig_busy = px.bar(
                top_busy,
                x="total_flights",
                y="origin",
                color="pct_delayed_15",
                orientation="h",
                hover_data=["airport_name", "city", "state"],
                color_continuous_scale="OrRd",
                title="Top 15 sân bay bận rộn nhất",
                labels={"total_flights": "Tổng chuyến bay", "origin": "Sân bay", "pct_delayed_15": "% Trễ ≥15p"},
            )
            st.plotly_chart(fig_busy, use_container_width=True)

        with col_r:
            top_bad = ap_map.nlargest(15, "pct_delayed_15").sort_values("pct_delayed_15")
            fig_bad = px.bar(
                top_bad,
                x="pct_delayed_15",
                y="origin",
                color="pct_severe_event",
                orientation="h",
                hover_data=["airport_name", "city", "state", "total_flights"],
                color_continuous_scale="Reds",
                title="Top 15 sân bay có tỷ lệ trễ cao nhất",
                labels={"pct_delayed_15": "% Trễ ≥15p", "origin": "Sân bay", "pct_severe_event": "% Nghiêm trọng"},
            )
            st.plotly_chart(fig_bad, use_container_width=True)

    # ================= TAB 2: CAUSES & HEATMAP =================
    with tab2:
        st.subheader("Cơ cấu 5 nguyên nhân gây trễ chuyến (2009–2018)")
        col_c1, col_c2 = st.columns([2, 1])

        cause_cols_min = [
            ("late_aircraft_delay_min", "Máy bay đến trễ (LateAircraft)"),
            ("carrier_delay_min", "Nội bộ hãng (Carrier)"),
            ("nas_delay_min", "Không lưu (NAS)"),
            ("weather_delay_min", "Thời tiết (Weather)"),
            ("security_delay_min", "An ninh (Security)"),
        ]
        with col_c1:
            melt_df = causes_f.melt(
                id_vars=["year"],
                value_vars=list(CAUSE_LABELS.keys()),
                var_name="cause",
                value_name="pct",
            )
            melt_df["cause_label"] = melt_df["cause"].map(CAUSE_LABELS)
            fig_cause_yr = px.bar(
                melt_df,
                x="year",
                y="pct",
                color="cause_label",
                title="Tỷ trọng 5 nguyên nhân trễ theo từng năm (%)",
                labels={"year": "Năm", "pct": "Tỷ trọng (%)", "cause_label": "Nguyên nhân"},
            )
            fig_cause_yr.update_layout(height=390, legend=dict(orientation="h", y=-0.2))
            st.plotly_chart(fig_cause_yr, use_container_width=True)

        with col_c2:
            totals = [{"Nguyên nhân": label, "Tổng phút": float(causes_f[col].sum())} for col, label in cause_cols_min]
            fig_donut = px.pie(
                pd.DataFrame(totals),
                names="Nguyên nhân",
                values="Tổng phút",
                hole=0.45,
                title=f"Tổng hợp {year_range[0]}–{year_range[1]}",
            )
            fig_donut.update_layout(height=390, legend=dict(orientation="h", y=-0.15))
            st.plotly_chart(fig_donut, use_container_width=True)

        st.subheader("So sánh hiệu suất 23 hãng hàng không")
        fig_airlines = px.scatter(
            airlines_df,
            x="total_flights",
            y="pct_delayed_15",
            size="pct_severe_event",
            color="pct_late_aircraft_cause",
            text="op_carrier",
            hover_name="airline_name",
            hover_data={"total_flights": ":,", "pct_cancelled": ":.2f", "avg_arr_delay": ":.2f"},
            color_continuous_scale="Turbo",
            title="Sản lượng khai thác vs Tỷ lệ trễ ≥ 15p (Màu = % do LateAircraft)",
            labels={
                "total_flights": "Tổng chuyến bay (10 năm)",
                "pct_delayed_15": "Tỷ lệ trễ ≥ 15p (%)",
                "pct_late_aircraft_cause": "% LateAircraft",
            },
        )
        fig_airlines.update_traces(textposition="top center")
        fig_airlines.update_layout(height=420)
        st.plotly_chart(fig_airlines, use_container_width=True)

        st.subheader("Ma trận tắc nghẽn theo Thứ trong tuần × Giờ khởi hành")
        hm_metric = st.selectbox(
            "Chỉ số Heatmap",
            options=["pct_delayed_15", "pct_severe_event", "avg_arr_delay"],
            format_func=lambda x: {
                "pct_delayed_15": "Tỷ lệ trễ ≥ 15 phút (%)",
                "pct_severe_event": "Tỷ lệ sự cố nghiêm trọng (%)",
                "avg_arr_delay": "Độ trễ đến trung bình (phút)",
            }[x],
        )
        hm_pivot = heatmap_df.pivot(index="day_of_week", columns="dep_hour", values=hm_metric)
        hm_pivot.index = [DOW_LABELS.get(int(i), str(i)) for i in hm_pivot.index]
        fig_hm = px.imshow(
            hm_pivot,
            aspect="auto",
            color_continuous_scale="YlOrRd",
            labels={"x": "Giờ khởi hành dự kiến (0h–23h)", "y": "Thứ trong tuần", "color": hm_metric},
            title="Khung giờ sáng sớm (5h–8h) ít trễ nhất; tắc nghẽn dồn về cuối chiều (16h–21h)",
        )
        fig_hm.update_layout(height=360)
        st.plotly_chart(fig_hm, use_container_width=True)

    # ================= TAB 3: SEVERE EVENTS & MLLIB =================
    with tab3:
        st.subheader("Phân tích sự cố hủy chuyến theo mùa & nguyên nhân (A/B/C/D)")
        cancel_yr = cancel_f.groupby(["year", "cancellation_reason"], as_index=False)["cancelled_flights"].sum()
        col_s1, col_s2 = st.columns(2)
        with col_s1:
            fig_cancel_yr = px.bar(
                cancel_yr,
                x="year",
                y="cancelled_flights",
                color="cancellation_reason",
                title="Số chuyến hủy theo năm & mã lý do",
                labels={"year": "Năm", "cancelled_flights": "Số chuyến hủy", "cancellation_reason": "Lý do"},
            )
            st.plotly_chart(fig_cancel_yr, use_container_width=True)

        with col_s2:
            cancel_mo = cancel_f.groupby(["month", "cancellation_reason"], as_index=False)["cancelled_flights"].sum()
            fig_cancel_mo = px.bar(
                cancel_mo,
                x="month",
                y="cancelled_flights",
                color="cancellation_reason",
                title="Tính mùa vụ của sự cố hủy chuyến (bão tuyết T1–T3 & bão hè T6–T8)",
                labels={"month": "Tháng", "cancelled_flights": "Số chuyến hủy", "cancellation_reason": "Lý do"},
            )
            fig_cancel_mo.update_xaxes(dtick=1)
            st.plotly_chart(fig_cancel_mo, use_container_width=True)

        st.subheader("Top tuyến bay có tỷ lệ sự cố nghiêm trọng / trễ cao nhất")
        min_route_flights = st.slider("Sản lượng tuyến bay tối thiểu (10 năm)", 1000, 50000, 10000, step=1000)
        top_r = routes_df[routes_df["total_flights"] >= min_route_flights].nlargest(15, "pct_severe_event").copy()
        top_r["route"] = top_r["origin"] + " → " + top_r["dest"]
        st.dataframe(
            top_r[[
                "route", "origin_city", "dest_city", "total_flights",
                "pct_delayed_15", "pct_severe_event", "pct_cancelled", "avg_arr_delay", "avg_distance"
            ]],
            use_container_width=True,
            hide_index=True,
        )

        st.divider()
        st.subheader("Đánh giá mô hình Spark MLlib (Train 2016–2017 → Test 2018)")
        rows_tbl = []
        for target_key, info in metrics.items():
            for model_key, m in info["models"].items():
                rows_tbl.append({
                    "Bài toán": "Trễ ≥ 15p (delay15)" if target_key == "delay15" else "Sự cố nghiêm trọng (severe)",
                    "Mô hình": "Logistic Regression" if model_key == "logistic_regression" else "GBTClassifier",
                    "ROC-AUC": m["roc_auc"],
                    "PR-AUC": m["pr_auc"],
                    "F1-Score": m["f1"],
                    "Recall": m["recall"],
                    "Precision": m["precision"],
                    "Accuracy": m["accuracy"],
                    "Thời gian (s)": m["train_eval_sec"],
                })
        st.dataframe(pd.DataFrame(rows_tbl), use_container_width=True, hide_index=True)

        col_m1, col_m2 = st.columns(2)
        with col_m1:
            sel_target = st.selectbox(
                "Chọn bài toán để xem chi tiết",
                options=["delay15", "severe"],
                format_func=lambda x: "Bài toán 1: Dự đoán trễ ≥ 15p (delay15)" if x == "delay15" else "Bài toán 2: Sự kiện nghiêm trọng (severe)",
            )
            sel_model = st.radio(
                "Chọn mô hình",
                options=["logistic_regression", "gbt"],
                format_func=lambda x: "Logistic Regression" if x == "logistic_regression" else "GBTClassifier",
                horizontal=True,
            )
            cm = metrics[sel_target]["models"][sel_model]["confusion_matrix"]
            cm_mat = [[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]]
            fig_cm = px.imshow(
                cm_mat,
                text_auto=",",
                x=["Dự đoán: Không (0)", "Dự đoán: Có (1)"],
                y=["Thực tế: Không (0)", "Thực tế: Có (1)"],
                color_continuous_scale="Blues",
                title=f"Confusion Matrix trên Test 2018 ({sel_target} — {sel_model})",
            )
            st.plotly_chart(fig_cm, use_container_width=True)

        with col_m2:
            fi_df = pd.DataFrame(metrics[sel_target]["gbt_top_features"]).sort_values("importance")
            fig_fi = px.bar(
                fi_df,
                x="importance",
                y="feature",
                orientation="h",
                title=f"Top 15 đặc trưng quan trọng nhất ({sel_target} — GBT)",
                labels={"importance": "Mức độ quan trọng", "feature": "Đặc trưng (trước giờ bay)"},
            )
            fig_fi.update_layout(height=430)
            st.plotly_chart(fig_fi, use_container_width=True)

    # ================= TAB 4: LIVE PREDICTION DEMO =================
    with tab4:
        st.subheader("🎯 Live Demo: Dự báo rủi ro trễ & sự cố nghiêm trọng trước giờ bay")
        st.caption("Mô hình chạy suy luận trực tiếp bằng trọng số Spark MLlib (`LogisticRegression`) chỉ từ thông tin trước khi cất cánh (Anti-Leakage).")

        carrier_opts = sorted(
            airlines_df[["op_carrier", "airline_name"]].drop_duplicates().to_dict("records"),
            key=lambda x: x["op_carrier"],
        )
        carrier_labels = {r["op_carrier"]: f"{r['op_carrier']} — {r['airline_name']}" for r in carrier_opts}

        ap_opts = airports_df[airports_df["total_flights"] >= 10000].sort_values("total_flights", ascending=False)
        ap_labels = {
            r["origin"]: f"{r['origin']} — {r['city']}, {r['state']}" if pd.notna(r["city"]) else str(r["origin"])
            for _, r in ap_opts.iterrows()
        }
        ap_codes = list(ap_labels.keys())

        col_f1, col_f2, col_f3 = st.columns(3)
        with col_f1:
            carrier = st.selectbox("Hãng hàng không", options=list(carrier_labels.keys()), format_func=lambda k: carrier_labels[k], index=list(carrier_labels.keys()).index("UA") if "UA" in carrier_labels else 0)
            origin = st.selectbox("Sân bay đi (Origin)", options=ap_codes, format_func=lambda k: ap_labels[k], index=ap_codes.index("ORD") if "ORD" in ap_codes else 0)
        with col_f2:
            dest = st.selectbox("Sân bay đến (Dest)", options=ap_codes, format_func=lambda k: ap_labels[k], index=ap_codes.index("EWR") if "EWR" in ap_codes else min(1, len(ap_codes) - 1))
            month = st.selectbox("Tháng bay", options=list(range(1, 13)), index=6)
        with col_f3:
            dow = st.selectbox("Thứ trong tuần", options=list(DOW_LABELS.keys()), format_func=lambda k: DOW_LABELS[k], index=4)
            dep_hour = st.slider("Giờ khởi hành dự kiến", 0, 23, 18)

        if origin == dest:
            st.warning("Sân bay đi và sân bay đến đang trùng nhau. Vui lòng chọn 2 sân bay khác nhau.")
            st.stop()

        matched_route = routes_df[(routes_df["origin"] == origin) & (routes_df["dest"] == dest)]
        default_dist = float(matched_route["avg_distance"].iloc[0]) if len(matched_route) > 0 else 1000.0
        default_elapsed = round(default_dist / 7.5 + 45.0, 0)

        col_d1, col_d2 = st.columns(2)
        with col_d1:
            distance = st.number_input("Khoảng cách bay (dặm)", min_value=50.0, max_value=6000.0, value=default_dist, step=25.0)
        with col_d2:
            elapsed = st.number_input("Thời gian bay dự kiến (phút)", min_value=30.0, max_value=800.0, value=default_elapsed, step=5.0)

        delay_res = predict_flight(bundle, "delay15", carrier, origin, dest, month, dow, dep_hour, distance, elapsed)
        severe_res = predict_flight(bundle, "severe", carrier, origin, dest, month, dow, dep_hour, distance, elapsed)

        g1, g2 = st.columns(2)
        with g1:
            st.plotly_chart(
                build_gauge("Nguy cơ Trễ ≥ 15 phút (delay15)", delay_res["probability"], delay_res["risk_level"], delay_res["risk_color"]),
                use_container_width=True,
            )
        with g2:
            st.plotly_chart(
                build_gauge("Nguy cơ Sự cố Nghiêm trọng (Hủy / ≥60p)", severe_res["probability"], severe_res["risk_level"], severe_res["risk_color"]),
                use_container_width=True,
            )

        curve_delay = predict_24h_curve(bundle, "delay15", carrier, origin, dest, month, dow, distance, elapsed)
        curve_severe = predict_24h_curve(bundle, "severe", carrier, origin, dest, month, dow, distance, elapsed)
        best_hour = min(curve_delay, key=lambda x: x["probability"])

        st.subheader("Khuyến nghị hành động")
        for rec in build_recommendations(delay_res, severe_res, best_hour, dep_hour):
            st.info(rec)

        curve_df = pd.DataFrame({
            "Giờ bay": [c["dep_hour"] for c in curve_delay],
            "Trễ ≥ 15p (%)": [c["probability_pct"] for c in curve_delay],
            "Sự cố nghiêm trọng (%)": [c["probability_pct"] for c in curve_severe],
        })
        fig_curve = px.line(
            curve_df,
            x="Giờ bay",
            y=["Trễ ≥ 15p (%)", "Sự cố nghiêm trọng (%)"],
            markers=True,
            title=f"So sánh rủi ro theo 24 khung giờ cho tuyến {origin} → {dest} ({carrier})",
            labels={"value": "Điểm rủi ro (%)", "variable": "Chỉ số"},
        )
        fig_curve.add_vline(x=dep_hour, line_dash="dash", line_color="red", annotation_text=f"Giờ đã chọn ({dep_hour:02d}h)")
        fig_curve.add_vline(x=best_hour["dep_hour"], line_dash="dot", line_color="green", annotation_text=f"Tối ưu ({best_hour['dep_hour']:02d}h)")
        fig_curve.update_xaxes(dtick=1)
        fig_curve.update_layout(height=340)
        st.plotly_chart(fig_curve, use_container_width=True)

        with st.expander("Xem chi tiết các chỉ số lịch sử (2016–2017) đầu vào của mô hình"):
            f_d = delay_res["factors"]
            f_s = severe_res["factors"]
            explain_df = pd.DataFrame([
                {"Yếu tố": "Sân bay đi × Giờ bay (origin_hour_rate)", "Tỷ lệ trễ ≥15p": f"{f_d['origin_hour_rate']*100:.2f}%", "Tỷ lệ sự cố nặng": f"{f_s['origin_hour_rate']*100:.2f}%"},
                {"Yếu tố": "Tuyến bay (route_rate)", "Tỷ lệ trễ ≥15p": f"{f_d['route_rate']*100:.2f}%", "Tỷ lệ sự cố nặng": f"{f_s['route_rate']*100:.2f}%"},
                {"Yếu tố": "Hãng hàng không (carrier_rate)", "Tỷ lệ trễ ≥15p": f"{f_d['carrier_rate']*100:.2f}%", "Tỷ lệ sự cố nặng": f"{f_s['carrier_rate']*100:.2f}%"},
                {"Yếu tố": "Sân bay đi (origin_rate)", "Tỷ lệ trễ ≥15p": f"{f_d['origin_rate']*100:.2f}%", "Tỷ lệ sự cố nặng": f"{f_s['origin_rate']*100:.2f}%"},
                {"Yếu tố": "Sân bay đến (dest_rate)", "Tỷ lệ trễ ≥15p": f"{f_d['dest_rate']*100:.2f}%", "Tỷ lệ sự cố nặng": f"{f_s['dest_rate']*100:.2f}%"},
                {"Yếu tố": "Khung giờ chung (hour_rate)", "Tỷ lệ trễ ≥15p": f"{f_d['hour_rate']*100:.2f}%", "Tỷ lệ sự cố nặng": f"{f_s['hour_rate']*100:.2f}%"},
                {"Yếu tố": "Trung bình toàn hệ thống (global_prior)", "Tỷ lệ trễ ≥15p": f"{f_d['global_prior']*100:.2f}%", "Tỷ lệ sự cố nặng": f"{f_s['global_prior']*100:.2f}%"},
            ])
            st.dataframe(explain_df, use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
