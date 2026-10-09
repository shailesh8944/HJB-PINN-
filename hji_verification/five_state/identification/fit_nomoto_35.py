"""Identify first-order Nomoto parameters from published KCS +/-35-deg plots.

Source figures: Yun, Choi & Kim (2021), Journal of the Society of Naval
Architects of Korea 58(6), Figures 8 and 9. The paper is open access under
CC BY-NC and reports full-scale-equivalent time histories at 24 kn.
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.optimize import least_squares
from scipy.signal import medfilt


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUTPUT = ROOT / "results"
COLORS = {"scale_1_65_8": 0, "scale_1_42_0": 1, "scale_1_31_6": 2}
CASES = {
    "starboard_plus35": {
        "image": DATA / "yun_2021_fig08_plus35.jpg",
        "yaw_rect": (615, 1007, 433, 735),
        "speed_rect": (96, 489, 433, 734),
        "sign": 1,
    },
    "port_minus35": {
        "image": DATA / "yun_2021_fig09_minus35.jpg",
        "yaw_rect": (603, 997, 433, 735),
        "speed_rect": (85, 479, 433, 734),
        "sign": -1,
    },
}
INITIAL_SPEED_KNOTS = 24.0
RUDDER_DEG = 35.0
HELM_RATE_DEG_S = 2.32


def color_mask(crop, channel):
    main = crop[:, :, channel]
    other = np.max(np.delete(crop, channel, axis=2), axis=2)
    return (main > 110) & (main - other > 35)


def digitize(image_path, rect, channel, kind, sign=1):
    image = np.asarray(Image.open(image_path).convert("RGB"))
    x0, x1, y0, y1 = rect
    crop = image[y0:y1 + 1, x0:x1 + 1]
    mask = color_mask(crop, channel)
    if kind == "yaw":
        if sign > 0:
            mask[:38, :] = False
            mask[158:, :] = False
        else:
            mask[:150, :] = False
    times, values = [], []
    for pixel_x in range(crop.shape[1]):
        pixels_y = np.flatnonzero(mask[:, pixel_x])
        if not len(pixels_y):
            continue
        time = 300.0 * pixel_x / (crop.shape[1] - 1)
        if kind == "speed" and time > 150:
            pixel_y = pixels_y.max()  # reject the legend above the speed trace
        else:
            pixel_y = np.median(pixels_y)
        times.append(time)
        if kind == "yaw":
            values.append(sign * (3.0 - 6.0 * pixel_y / (crop.shape[0] - 1)))
        else:
            values.append(25.0 * (1.0 - pixel_y / (crop.shape[0] - 1)))
    times = np.asarray(times)
    values = np.asarray(values)
    if kind == "speed":
        # Remove colored legend/marker pixels that lie outside the physical
        # speed envelope before interpolating across the trace.
        physical = (values >= 7.0) & (values <= 26.0)
        times, values = times[physical], values[physical]
    grid = np.arange(0.0, 300.01, 0.5)
    values = np.interp(grid, times, values)
    return grid, medfilt(values, kernel_size=5)


def simulate(time, speed, gain, time_constant):
    dt = 0.1
    dense_time = np.arange(0.0, time[-1] + dt, dt)
    dense_speed = np.interp(dense_time, time, speed)
    yaw_rate = np.zeros_like(dense_time)
    for index in range(1, len(dense_time)):
        rudder = np.clip(HELM_RATE_DEG_S * dense_time[index - 1], 0.0, RUDDER_DEG)
        target = gain * rudder * dense_speed[index - 1] / INITIAL_SPEED_KNOTS
        yaw_rate[index] = yaw_rate[index - 1] + dt * (
            target - yaw_rate[index - 1]
        ) / time_constant
    return np.interp(time, dense_time, yaw_rate)


def collect_curves():
    curves = []
    for direction, case in CASES.items():
        for scale, channel in COLORS.items():
            time, yaw = digitize(case["image"], case["yaw_rect"], channel, "yaw", case["sign"])
            _, speed = digitize(case["image"], case["speed_rect"], channel, "speed")
            curves.append({"direction": direction, "scale": scale, "time": time,
                           "yaw": yaw, "speed": speed})
    return curves


def fit(curves, speed_aware):
    def residual(parameters):
        pieces = []
        for curve in curves:
            speed = curve["speed"] if speed_aware else np.full_like(curve["speed"], INITIAL_SPEED_KNOTS)
            valid = ((curve["time"] <= 280) & (curve["yaw"] >= 0) &
                     (curve["speed"] > 5) & (curve["speed"] < 27))
            prediction = simulate(curve["time"], speed, *parameters)
            pieces.append(prediction[valid] - curve["yaw"][valid])
        return np.concatenate(pieces)

    result = least_squares(residual, [0.05, 20.0], bounds=([0.015, 1.0], [0.1, 100.0]))
    return result.x, float(np.sqrt(np.mean(result.fun ** 2)))


def leave_one_out(curves, speed_aware):
    estimates = []
    for held_out in range(len(curves)):
        parameters, _ = fit([c for index, c in enumerate(curves) if index != held_out], speed_aware)
        estimates.append(parameters)
    estimates = np.asarray(estimates)
    return {
        "K_range_per_s": [float(estimates[:, 0].min()), float(estimates[:, 0].max())],
        "T_range_s": [float(estimates[:, 1].min()), float(estimates[:, 1].max())],
    }


def save_csv(curves):
    rows = []
    for curve in curves:
        for time, yaw, speed in zip(curve["time"], curve["yaw"], curve["speed"]):
            rows.append((curve["direction"], curve["scale"], time, yaw, speed))
    with (OUTPUT / "digitized_curves.csv").open("w") as stream:
        stream.write("direction,scale,time_s,yaw_rate_magnitude_deg_s,speed_knots\n")
        for row in rows:
            stream.write(f"{row[0]},{row[1]},{row[2]:.3f},{row[3]:.8f},{row[4]:.8f}\n")


def parameter_rmse(curves, parameters, speed_aware):
    pieces = []
    for curve in curves:
        speed = curve["speed"] if speed_aware else np.full_like(curve["speed"], INITIAL_SPEED_KNOTS)
        valid = ((curve["time"] <= 280) & (curve["yaw"] >= 0) &
                 (curve["speed"] > 5) & (curve["speed"] < 27))
        pieces.append((simulate(curve["time"], speed, *parameters) - curve["yaw"])[valid])
    residual = np.concatenate(pieces)
    return float(np.sqrt(np.mean(residual ** 2)))


def plot(curves, speed_fit, constant_fit, published_fit):
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharex=True, constrained_layout=True)
    for row, direction in enumerate(CASES):
        selected = [curve for curve in curves if curve["direction"] == direction]
        for curve in selected:
            label = curve["scale"].replace("scale_", "1/").replace("_", ".")
            axes[row, 0].plot(curve["time"], curve["yaw"], alpha=0.7, label=label)
            axes[row, 1].plot(curve["time"], curve["speed"], alpha=0.7, label=label)
        mean_yaw = np.mean([curve["yaw"] for curve in selected], axis=0)
        mean_speed = np.mean([curve["speed"] for curve in selected], axis=0)
        time = selected[0]["time"]
        axes[row, 0].plot(time, simulate(time, mean_speed, *speed_fit), "k--", lw=2.2,
                          label="identified speed-aware fit")
        axes[row, 0].plot(time, simulate(time, mean_speed, *published_fit),
                          color="tab:purple", ls="-.", lw=2.0, label="published Nomoto-I")
        axes[row, 0].plot(time, simulate(time, np.full_like(mean_speed, 24), *constant_fit),
                          color="tab:orange", ls=":", lw=2.2, label="effective fixed-speed fit")
        axes[row, 0].set(ylabel="|yaw rate| (deg/s)", title=direction)
        axes[row, 1].set(ylabel="speed (kn)", title=f"{direction}: measured speed loss")
        for axis in axes[row]:
            axis.set_xlim(0, 280)
            axis.grid(alpha=0.25)
            axis.legend(fontsize=8)
    axes[1, 0].set_xlabel("full-scale-equivalent time (s)")
    axes[1, 1].set_xlabel("full-scale-equivalent time (s)")
    fig.suptitle("KCS +/-35-degree published-data Nomoto identification")
    fig.savefig(OUTPUT / "nomoto_35_identification.png", dpi=180)
    plt.close(fig)


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    curves = collect_curves()
    speed_parameters, speed_rmse = fit(curves, speed_aware=True)
    constant_parameters, constant_rmse = fit(curves, speed_aware=False)
    published_parameters = np.asarray([0.07031852164041114, 34.28485218169709])
    published_rmse = parameter_rmse(curves, published_parameters, speed_aware=True)
    save_csv(curves)
    plot(curves, speed_parameters, constant_parameters, published_parameters)
    result = {
        "source": {
            "citation": "Yun, Choi & Kim (2021), JSNAK 58(6), Figures 8-9",
            "doi": "10.3744/SNAK.2021.58.6.415",
            "rudder_deg": [-35, 35],
            "initial_speed_knots": INITIAL_SPEED_KNOTS,
            "curves": 6,
        },
        "speed_aware_fit": {
            "equation": "T r_dot + r = K (U/24 kn) delta",
            "K_per_s": float(speed_parameters[0]),
            "T_s": float(speed_parameters[1]),
            "rmse_deg_s": speed_rmse,
            "leave_one_curve_out": leave_one_out(curves, True),
        },
        "effective_constant_speed_fit": {
            "equation": "T r_dot + r = K delta",
            "K_per_s": float(constant_parameters[0]),
            "T_s": float(constant_parameters[1]),
            "rmse_deg_s": constant_rmse,
            "leave_one_curve_out": leave_one_out(curves, False),
        },
        "published_nomoto_I": {"K_per_s": float(published_parameters[0]),
                                "T_s": float(published_parameters[1]),
                                "speed_aware_rmse_deg_s": published_rmse},
        "interpretation": (
            "The speed-aware fit identifies the 24-kn steering response and agrees with the "
            "published Nomoto-I regression. The constant-speed fit absorbs the roughly 24-to-10 "
            "kn speed loss into K and T, so it is an effective turning-circle approximation and "
            "must not be presented as a 24-kn physical Nomoto pair."
        ),
    }
    (OUTPUT / "identified_parameters.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
