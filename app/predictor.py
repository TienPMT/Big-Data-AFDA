"""Spark MLlib lightweight inference engine for Streamlit Live Demo (<5 ms per prediction)."""
import json
import math
from pathlib import Path
from typing import Any


def load_inference_bundle(path: str | Path) -> dict[str, Any]:
    """Load exported Spark MLlib LogisticRegression coefficients and lookup tables."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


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
) -> dict[str, Any]:
    """Compute exact balanced-weighted Spark LogisticRegression probability sigmoid(w*x + b)."""
    cfg = bundle[target]
    prior = float(cfg["global_prior"])
    lookups = cfg["lookups"]

    dist_val = float(distance) if distance and distance > 0 else float(cfg["mean_distance"])
    elapsed_val = float(elapsed) if elapsed and elapsed > 0 else float(cfg["mean_elapsed_time"])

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
    }
    for col in cfg["numeric_cols"]:
        vec.append(num_map[col])

    coeffs = cfg["lr_coefficients"]
    if len(vec) != len(coeffs):
        raise ValueError(f"Feature vector dim {len(vec)} != model coefficients {len(coeffs)}")

    z = float(cfg["lr_intercept"]) + sum(w * x for w, x in zip(coeffs, vec))
    prob = 1.0 / (1.0 + math.exp(-max(min(z, 35.0), -35.0)))
    risk_level, risk_color = _classify_risk(prob)

    return {
        "target": target,
        "probability": round(prob, 4),
        "risk_level": risk_level,
        "risk_color": risk_color,
        "factors": {
            "global_prior": round(prior, 4),
            "origin_rate": round(origin_rate, 4),
            "dest_rate": round(dest_rate, 4),
            "carrier_rate": round(carrier_rate, 4),
            "route_rate": round(route_rate, 4),
            "hour_rate": round(hour_rate, 4),
            "origin_hour_rate": round(origin_hour_rate, 4),
        },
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
) -> list[dict[str, Any]]:
    """Evaluate predicted risk across all 24 departure hours (0..23)."""
    curve = []
    for h in range(24):
        res = predict_flight(bundle, target, carrier, origin, dest, month, dow, h, distance, elapsed)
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
            "Hành khách nên tránh nối chuyến sát giờ (nên chừa ít nhất 2–3 giờ) hoặc ưu tiên đặt khung giờ khác."
        )
    elif d_prob >= 0.60:
        recs.append(
            f"Nguy cơ trễ >= 15 phút ở mức Cao ({d_prob * 100:.1f}%). "
            "Nên chọn chuyến sớm hơn trong ngày để tránh hiệu ứng dây chuyền máy bay đến trễ (LateAircraft)."
        )
    elif d_prob < 0.40 and s_prob < 0.40:
        recs.append(
            f"Mức rủi ro Thấp (delay15: {d_prob * 100:.1f}%, sự cố nghiêm trọng: {s_prob * 100:.1f}%). "
            "Đây là lựa chọn khung giờ và tuyến bay khá ổn định."
        )
    else:
        recs.append(
            f"Mức rủi ro Trung bình (delay15: {d_prob * 100:.1f}%, sự cố nghiêm trọng: {s_prob * 100:.1f}%). "
            "Theo dõi thông báo trạng thái tàu bay chặng trước khoảng 2–3 giờ trước giờ khởi hành."
        )

    if best_hour["dep_hour"] != chosen_hour and (d_prob - best_hour["probability"]) >= 0.05:
        recs.append(
            f"Gợi ý tối ưu giờ bay: Khung {best_hour['dep_hour']:02d}:00 có điểm rủi ro trễ thấp nhất "
            f"({best_hour['probability_pct']:.1f}% so với {d_prob * 100:.1f}% ở khung {chosen_hour:02d}:00)."
        )

    if factors["origin_hour_rate"] > factors["global_prior"] * 1.25:
        recs.append(
            f"Tắc nghẽn tại sân bay đi theo khung giờ ({factors['origin_hour_rate'] * 100:.1f}% lịch sử vs "
            f"trung bình hệ thống {factors['global_prior'] * 100:.1f}%): Hãng bay cần dự phòng slot quay đầu tàu bay ở khung giờ này."
        )

    return recs
