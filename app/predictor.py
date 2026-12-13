"""Spark MLlib lightweight inference engine for Streamlit Live Demo (<5 ms per prediction).

Supports both ML V1 (static pre-schedule 68 dims) and ML V2 Operational (enriched + 2–4h lag).
"""
import json
import math
from pathlib import Path
from typing import Any

OP_SCENARIOS: dict[str, dict[str, Any]] = {
    "normal": {
        "label": "Bình thường (Ổn định 2–4h gần nhất)",
        "description": "Sân bay và hãng bay vận hành đúng lịch trình, trễ dây chuyền ở mức trung bình lịch sử.",
        "origin_lag_delay_rate_2_4h": None,
        "origin_lag_avg_dep_delay_2_4h": None,
        "origin_lag_cancel_rate_2_4h": None,
        "origin_lag_severe_rate_2_4h": None,
        "dest_lag_arr_delay_rate_2_4h": None,
        "carrier_lag_delay_rate_2_4h": None,
        "carrier_lag_cancel_rate_2_4h": None,
        "sched_vol_mult": 1.0,
    },
    "moderate": {
        "label": "Ùn ứ nhẹ (Dồn chuyến 2–4h gần nhất)",
        "description": "Khoảng 35% chuyến bay 2–4h vừa qua bị trễ >= 15p, trễ khởi hành trung bình ~24 phút.",
        "origin_lag_delay_rate_2_4h": 0.35,
        "origin_lag_avg_dep_delay_2_4h": 24.0,
        "origin_lag_cancel_rate_2_4h": 0.03,
        "origin_lag_severe_rate_2_4h": 0.14,
        "dest_lag_arr_delay_rate_2_4h": 0.32,
        "carrier_lag_delay_rate_2_4h": 0.30,
        "carrier_lag_cancel_rate_2_4h": 0.025,
        "sched_vol_mult": 1.25,
    },
    "severe": {
        "label": "Đang bão / Trễ nặng (Gián đoạn 2–4h gần nhất)",
        "description": "Khoảng 65% chuyến trễ >= 15p, trễ khởi hành TB ~55 phút, tỷ lệ hủy tại sân bay ~12%.",
        "origin_lag_delay_rate_2_4h": 0.65,
        "origin_lag_avg_dep_delay_2_4h": 55.0,
        "origin_lag_cancel_rate_2_4h": 0.12,
        "origin_lag_severe_rate_2_4h": 0.38,
        "dest_lag_arr_delay_rate_2_4h": 0.55,
        "carrier_lag_delay_rate_2_4h": 0.50,
        "carrier_lag_cancel_rate_2_4h": 0.08,
        "sched_vol_mult": 1.4,
    },
}


def load_inference_bundle(path: str | Path) -> dict[str, Any]:
    """Load exported Spark MLlib LogisticRegression coefficients and lookup tables."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def get_op_state_from_preset(bundle: dict[str, Any], target: str, preset_key: str) -> dict[str, float]:
    """Build concrete V2 operational 2–4h lag feature values from a named preset."""
    cfg = bundle[target]
    defaults = dict(cfg.get("op_defaults", {}))
    preset = OP_SCENARIOS.get(preset_key, OP_SCENARIOS["normal"])
    base_orig_vol = float(defaults.get("origin_sched_vol", 8.0))
    base_dest_vol = float(defaults.get("dest_sched_vol", 8.0))
    mult = float(preset.get("sched_vol_mult", 1.0))

    out = {
        "origin_sched_vol": round(base_orig_vol * mult, 2),
        "dest_sched_vol": round(base_dest_vol * mult, 2),
    }
    for key in (
        "origin_lag_delay_rate_2_4h",
        "origin_lag_avg_dep_delay_2_4h",
        "origin_lag_cancel_rate_2_4h",
        "origin_lag_severe_rate_2_4h",
        "dest_lag_arr_delay_rate_2_4h",
        "carrier_lag_delay_rate_2_4h",
        "carrier_lag_cancel_rate_2_4h",
    ):
        val = preset.get(key)
        out[key] = float(val) if val is not None else float(defaults.get(key, 0.0))
    return out


def _classify_risk(prob: float) -> tuple[str, str]:
    if prob < 0.40:
        return "Thấp", "green"
    if prob < 0.60:
        return "Trung bình", "orange"
    return "Cao", "red"


def predict_flight(
    bundle: dict[str, Any],
    target: str,
    carrier: str,
    origin: str,
    dest: str,
    month: int,
    dow: int,
    dep_hour: int,
    distance: float | None = None,
    elapsed: float | None = None,
    op_state: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Compute exact balanced-weighted Spark LogisticRegression probability sigmoid(w*x + b)."""
    cfg = bundle[target]
    prior = float(cfg["global_prior"])
    lookups = cfg["lookups"]
    op_defaults = cfg.get("op_defaults", {})

    dist_val = float(distance) if distance and distance > 0 else float(cfg["mean_distance"])
    elapsed_val = float(elapsed) if elapsed and elapsed > 0 else float(cfg["mean_elapsed_time"])
    arr_hour = int((int(dep_hour) + round(elapsed_val / 60.0)) % 24)

    cat_inputs = {
        "op_carrier": str(carrier).strip().upper(),
        "month_str": str(int(month)),
        "dow_str": str(int(dow)),
        "hour_str": str(int(dep_hour)),
    }

    vec: list[float] = []
    for col in cfg["cat_cols"]:
        labels = cfg["indexer_labels"][col]
        onehot = [0.0] * len(labels)
        val = cat_inputs[col]
        if val in labels:
            onehot[labels.index(val)] = 1.0
        vec.extend(onehot)

    origin_code = str(origin).strip().upper()
    dest_code = str(dest).strip().upper()
    carrier_code = cat_inputs["op_carrier"]
    route_key = f"{origin_code}-{dest_code}"
    oh_key = f"{origin_code}-{int(dep_hour)}"

    origin_rate = float(lookups["origin_rate"].get(origin_code, prior))
    dest_rate = float(lookups["dest_rate"].get(dest_code, prior))
    carrier_rate = float(lookups["carrier_rate"].get(carrier_code, prior))
    route_rate = float(lookups["route_rate"].get(route_key, prior))
    hour_rate = float(lookups["hour_rate"].get(str(int(dep_hour)), prior))
    origin_hour_rate = float(lookups["origin_hour_rate"].get(oh_key, prior))

    # Optional V2 enriched historical lookups
    dest_hour_rate = float(lookups.get("dest_hour_rate", {}).get(f"{dest_code}-{arr_hour}", prior))
    origin_month_rate = float(lookups.get("origin_month_rate", {}).get(f"{origin_code}-{int(month)}", prior))
    dest_month_rate = float(lookups.get("dest_month_rate", {}).get(f"{dest_code}-{int(month)}", prior))
    carrier_origin_rate = float(lookups.get("carrier_origin_rate", {}).get(f"{carrier_code}-{origin_code}", prior))
    carrier_hour_rate = float(lookups.get("carrier_hour_rate", {}).get(f"{carrier_code}-{int(dep_hour)}", prior))

    # Operational V2 values (fallback cleanly to op_defaults)
    op_merged = dict(op_defaults)
    if op_state:
        op_merged.update(op_state)

    pi2 = 2.0 * math.pi
    num_map = {
        "distance": dist_val,
        "crs_elapsed_time": elapsed_val,
        "is_weekend": 1.0 if int(dow) in (6, 7) else 0.0,
        "month_sin": math.sin(int(month) * pi2 / 12.0),
        "month_cos": math.cos(int(month) * pi2 / 12.0),
        "hour_sin": math.sin(int(dep_hour) * pi2 / 24.0),
        "hour_cos": math.cos(int(dep_hour) * pi2 / 24.0),
        "origin_rate": origin_rate,
        "dest_rate": dest_rate,
        "carrier_rate": carrier_rate,
        "route_rate": route_rate,
        "hour_rate": hour_rate,
        "origin_hour_rate": origin_hour_rate,
        # V2 pre-schedule enriched
        "arr_hour_sin": math.sin(arr_hour * pi2 / 24.0),
        "arr_hour_cos": math.cos(arr_hour * pi2 / 24.0),
        "dest_hour_rate": dest_hour_rate,
        "origin_month_rate": origin_month_rate,
        "dest_month_rate": dest_month_rate,
        "carrier_origin_rate": carrier_origin_rate,
        "carrier_hour_rate": carrier_hour_rate,
        "origin_sched_vol": float(op_merged.get("origin_sched_vol", 8.0)),
        "dest_sched_vol": float(op_merged.get("dest_sched_vol", 8.0)),
        # V2 operational 2–4h lag
        "origin_lag_delay_rate_2_4h": float(op_merged.get("origin_lag_delay_rate_2_4h", prior)),
        "origin_lag_avg_dep_delay_2_4h": float(op_merged.get("origin_lag_avg_dep_delay_2_4h", 9.0)),
        "origin_lag_cancel_rate_2_4h": float(op_merged.get("origin_lag_cancel_rate_2_4h", 0.015)),
        "origin_lag_severe_rate_2_4h": float(op_merged.get("origin_lag_severe_rate_2_4h", prior)),
        "dest_lag_arr_delay_rate_2_4h": float(op_merged.get("dest_lag_arr_delay_rate_2_4h", prior)),
        "carrier_lag_delay_rate_2_4h": float(op_merged.get("carrier_lag_delay_rate_2_4h", prior)),
        "carrier_lag_cancel_rate_2_4h": float(op_merged.get("carrier_lag_cancel_rate_2_4h", 0.015)),
    }
    for col in cfg["numeric_cols"]:
        vec.append(num_map[col])

    coeffs = cfg["lr_coefficients"]
    if len(vec) != len(coeffs):
        raise ValueError(f"Feature vector dim {len(vec)} != model coefficients {len(coeffs)}")

    z = float(cfg["lr_intercept"]) + sum(w * x for w, x in zip(coeffs, vec))
    prob = 1.0 / (1.0 + math.exp(-max(min(z, 35.0), -35.0)))
    risk_level, risk_color = _classify_risk(prob)

    factors: dict[str, float] = {
        "global_prior": round(prior, 4),
        "origin_rate": round(origin_rate, 4),
        "dest_rate": round(dest_rate, 4),
        "carrier_rate": round(carrier_rate, 4),
        "route_rate": round(route_rate, 4),
        "hour_rate": round(hour_rate, 4),
        "origin_hour_rate": round(origin_hour_rate, 4),
    }
    if cfg.get("model_version") == "v2_operational":
        factors.update({
            "dest_hour_rate": round(dest_hour_rate, 4),
            "origin_month_rate": round(origin_month_rate, 4),
            "origin_lag_delay_rate_2_4h": round(num_map["origin_lag_delay_rate_2_4h"], 4),
            "origin_lag_avg_dep_delay_2_4h": round(num_map["origin_lag_avg_dep_delay_2_4h"], 2),
            "origin_lag_cancel_rate_2_4h": round(num_map["origin_lag_cancel_rate_2_4h"], 4),
            "dest_lag_arr_delay_rate_2_4h": round(num_map["dest_lag_arr_delay_rate_2_4h"], 4),
            "carrier_lag_delay_rate_2_4h": round(num_map["carrier_lag_delay_rate_2_4h"], 4),
        })

    return {
        "target": target,
        "model_version": cfg.get("model_version", "v1_baseline"),
        "probability": round(prob, 4),
        "risk_level": risk_level,
        "risk_color": risk_color,
        "factors": factors,
    }


def predict_24h_curve(
    bundle: dict[str, Any],
    target: str,
    carrier: str,
    origin: str,
    dest: str,
    month: int,
    dow: int,
    distance: float | None = None,
    elapsed: float | None = None,
    op_state: dict[str, float] | None = None,
) -> list[dict[str, Any]]:
    """Evaluate predicted risk across all 24 departure hours (0..23)."""
    curve = []
    for h in range(24):
        res = predict_flight(
            bundle, target, carrier, origin, dest, month, dow, h, distance, elapsed, op_state=op_state
        )
        curve.append({
            "dep_hour": h,
            "probability": res["probability"],
            "probability_pct": round(res["probability"] * 100.0, 1),
            "risk_level": res["risk_level"],
        })
    return curve


def build_recommendations(
    delay_res: dict[str, Any],
    severe_res: dict[str, Any],
    best_hour: dict[str, Any],
    chosen_hour: int,
) -> list[str]:
    """Generate actionable recommendations for passengers and airline operations."""
    recs: list[str] = []
    d_prob = delay_res["probability"]
    s_prob = severe_res["probability"]
    factors = delay_res["factors"]

    if s_prob >= 0.60:
        recs.append(
            f"Cảnh báo cao ({s_prob * 100:.1f}%): Rủi ro trễ nặng >= 60 phút hoặc hủy chuyến cao. "
            "OCC nên chuẩn bị phương án tàu bay dự phòng / đổi slot; hành khách nên tránh nối chuyến sát giờ (chừa >= 2–3 giờ)."
        )
    elif d_prob >= 0.60:
        recs.append(
            f"Nguy cơ trễ >= 15 phút ở mức Cao ({d_prob * 100:.1f}%). "
            "Nên ưu tiên chuyến sớm hơn hoặc theo dõi sát tàu bay quay đầu chặng trước (LateAircraft)."
        )
    elif d_prob < 0.40 and s_prob < 0.40:
        recs.append(
            f"Mức rủi ro Thấp (delay15: {d_prob * 100:.1f}%, sự cố nghiêm trọng: {s_prob * 100:.1f}%). "
            "Khung giờ và tuyến bay hiện tại có độ ổn định tốt."
        )
    else:
        recs.append(
            f"Mức rủi ro Trung bình (delay15: {d_prob * 100:.1f}%, sự cố nghiêm trọng: {s_prob * 100:.1f}%). "
            "Theo dõi thông báo trạng thái tàu bay chặng trước khoảng 2–3 giờ trước giờ khởi hành."
        )

    lag_del = factors.get("origin_lag_delay_rate_2_4h")
    lag_can = factors.get("origin_lag_cancel_rate_2_4h")
    if lag_del is not None and (lag_del >= 0.30 or (lag_can is not None and lag_can >= 0.05)):
        recs.append(
            f"Cảnh báo vận hành Domino 2–4h gần nhất: Sân bay đi đang ghi nhận {lag_del * 100:.1f}% chuyến trễ "
            f"(hủy {float(lag_can or 0.0) * 100:.1f}%). Dây chuyền quay đầu đang tắc nghẽn — cần kích hoạt cảnh báo sớm cho hành khách."
        )

    if best_hour["dep_hour"] != chosen_hour and (d_prob - best_hour["probability"]) >= 0.05:
        recs.append(
            f"Gợi ý tối ưu giờ bay: Khung {best_hour['dep_hour']:02d}:00 có điểm rủi ro trễ thấp nhất "
            f"({best_hour['probability_pct']:.1f}% so với {d_prob * 100:.1f}% ở khung {chosen_hour:02d}:00)."
        )

    if factors["origin_hour_rate"] > factors["global_prior"] * 1.25:
        recs.append(
            f"Tắc nghẽn lịch sử tại sân bay đi theo khung giờ ({factors['origin_hour_rate'] * 100:.1f}% vs "
            f"trung bình hệ thống {factors['global_prior'] * 100:.1f}%): Cần dự phòng thời gian quay đầu tàu bay ở khung giờ này."
        )

    return recs
