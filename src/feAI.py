import numpy as np


def estimate_height_from_formants(f1_hz: float, f2_hz: float, f3_hz: float) -> dict:
    """Compute vocal tract length (VTL) from F1-F3 and map to a rough height estimate."""
    c = 35000.0  # speed of sound in warm vocal tract (cm/s)
    harmonics = np.array([1.0, 3.0, 5.0])  # odd-harmonic open-closed tube modes
    formants = np.array([f1_hz, f2_hz, f3_hz], dtype=float)

    # Least-squares fit for slope = c / (4 * L)
    slope = float(np.dot(harmonics, formants) / np.dot(harmonics, harmonics))
    vtl_cm = c / (4.0 * slope)

    # Toy baseline calibration around 16.5 cm -> 170 cm
    height_cm = 170.0 + (vtl_cm - 16.5) * 4.5

    total_inches = height_cm / 2.54
    feet = int(total_inches // 12)
    inches = total_inches % 12

    return {
        "vtl_cm": round(vtl_cm, 2),
        "height_cm": round(height_cm, 1),
        "height_ft_in": f"{feet}'{inches:.1f}\"",
    }


clips = [
    ("Azure-F", 453.98, 1552.37, 2657.41),
    ("Clip 2",  679.80, 1687.10, 2737.40),
    ("Clip 3",  551.80, 1218.90, 2893.10),
    ("Clip 4",  620.70, 1646.80, 2786.60),
    ("Clip 5",  585.90, 1639.10, 2841.90),
    ("Clip 6",  623.20, 1673.90, 2491.60),
    ("Clip 7",  698.80, 1737.10, 2891.30),
]

for name, f1, f2, f3 in clips:
    res = estimate_height_from_formants(f1, f2, f3)
    print(
        f"{name:8s} | VTL: {res['vtl_cm']:5.2f} cm "
        f"| Height: {res['height_cm']:5.1f} cm ({res['height_ft_in']})"
    )