import parselmouth
import numpy as np
from pathlib import Path

def extract_formants(audio_path):
    sound = parselmouth.Sound(str(audio_path))

    formants = sound.to_formant_burg(
        time_step=0.01,
        max_number_of_formants=5,
        maximum_formant=5000,
        window_length=0.03,
        pre_emphasis_from=50
    )
    f1_values = []
    f2_values = []
    f3_values = []

    for t in np.arange(0.05, sound.duration, 0.01):
        f1 = formants.get_value_at_time(1, t)
        f2 = formants.get_value_at_time(2, t)
        f3 = formants.get_value_at_time(3, t)

        if not np.isnan(f1):
            f1_values.append(f1)
        if not np.isnan(f2):
            f2_values.append(f2)
        if not np.isnan(f3):
            f3_values.append(f3)
    return{
        "F1": np.mean(f1_values),
        "F2": np.mean(f2_values),
        "F3": np.mean(f3_values)
    }
if __name__ == "__main__":
    BASE_DIR = Path(__file__).resolve().parent.parent
    audio_path = BASE_DIR / "dataset" / "audio" / "sample8.wav"
    features = extract_formants(audio_path)
    print("\nAzure-F | Formant Analysis")
    print("-------------------------")
    for name, value in features.items():
        print(f"{name}: {value:.2f} Hz")