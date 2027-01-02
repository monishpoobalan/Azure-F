import parselmouth
import numpy as np
from pathlib import Path

def extract_formants(audio_path):
    sound = parselmouth.Sound(str(audio_path))
    print("Sampling rate:", sound.sampling_frequency, "Hz")
    print("Duration:", sound.duration, "seconds")

    formants = sound.to_formant_burg(
        time_step=0.01,
        max_number_of_formants=5,
        maximum_formant=5000,
        window_length=0.03,
        pre_emphasis_from=50
    )
    pitch = sound.to_pitch(
        time_step=0.01,
        pitch_floor=75,
        pitch_ceiling=600
    )
    f1_values = []
    f2_values = []
    f3_values = []
    frames = []

    for t in np.arange(0.05, sound.duration, 0.01):
        f0 = pitch.get_value_at_time(t)
        if np.isnan(f0):
            continue
        f1 = formants.get_value_at_time(1, t)
        f2 = formants.get_value_at_time(2, t)
        f3 = formants.get_value_at_time(3, t)

        if (not np.isnan(f1) and 150<= f1 <= 1200
            and not np.isnan(f2) and 500 <= f2 <= 3500
            and not np.isnan(f3) and 1200 <= f3 <= 5000
        ):
            f1_values.append(f1)
            f2_values.append(f2)
            f3_values.append(f3)
            frames.append([t, f1, f2, f3])
    changes = np.diff(np.array(frames)[:, 1:], axis=0)

    trajectory_features = {
        "F1_change_mean": np.mean(np.abs(changes[:, 0])),
        "F2_change_mean": np.mean(np.abs(changes[:, 1])),
        "F3_change_mean": np.mean(np.abs(changes[:, 2]))
    }

    print("\nTrajectory Features")
    for name, value in trajectory_features.items():
        print(f"{name}: {value:.2f} Hz")
    print("Valid F1 frames:", len(f1_values))
    print("Valid F2 frames:", len(f2_values))
    print("Valid F3 frames:", len(f3_values))
    total_frames = len(np.arange(0.05, sound.duration, 0.01))
    print("Total frames:", total_frames)
    print("Voiced frame percentage:", round(len(f1_values) / total_frames * 100, 2), "%")
    print("Stored trajectory frames:", len(frames))
    print("First frame:", frames[0])
    print("Last frame:", frames[-1])
    return{
        "F1_mean": np.mean(f1_values),
        "F1_std": np.std(f1_values),
        "F1_median": np.median(f1_values),
        "F2_mean": np.mean(f2_values),
        "F2_std": np.std(f2_values),
        "F2_median": np.median(f2_values),
        "F3_mean": np.mean(f3_values),
        "F3_std": np.std(f3_values),
        "F3_median": np.median(f3_values),
        "F1_change_mean": trajectory_features["F1_change_mean"],
        "F2_change_mean": trajectory_features["F2_change_mean"],
        "F3_change_mean": trajectory_features["F3_change_mean"]
    }
if __name__ == "__main__":
    BASE_DIR = Path(__file__).resolve().parent.parent
    audio_path = BASE_DIR / "dataset" / "audio" / "sample10.wav"
    features = extract_formants(audio_path)
    print("\nAzure-F | Formant Analysis")
    print("-------------------------")
    for name, value in features.items():
        print(f"{name}: {value:.2f} Hz")