from collections import defaultdict
from pathlib import Path
import numpy as np
import parselmouth
from parselmouth.praat import call


def estimate_height_from_formants(f1_hz: float, f2_hz: float, f3_hz: float) -> dict:
    """Compute vocal tract length (VTL) from F1-F3 and map to a rough height estimate."""
    c = 35000.0
    harmonics = np.array([1.0, 3.0, 5.0])
    formants = np.array([f1_hz, f2_hz, f3_hz], dtype=float)

    slope = float(np.dot(harmonics, formants) / np.dot(harmonics, harmonics))
    vtl_cm = c / (4.0 * slope)

    height_cm = 170.0 + (vtl_cm - 16.5) * 4.5
    total_inches = height_cm / 2.54
    feet = int(total_inches // 12)
    inches = total_inches % 12

    return {
        "vtl_cm": round(vtl_cm, 2),
        "height_cm": round(height_cm, 1),
        "height_ft_in": f"{feet}'{inches:.1f}\"",
    }


def speaker_key(name: str) -> str:
    """Group 'Monish##1', 'Monish##2' -> 'Monish' (also supports single '#' fallback)."""
    if "##" in name:
        return name.split("##", 1)[0].strip()
    if "#" in name:
        return name.split("#", 1)[0].strip()
    return name.strip()


def extract_formant_medians(wav_path: Path, max_formant: float = 5500.0) -> tuple[float, float, float]:
    """Extract voiced-frame median F1, F2, and F3 from a .wav file."""
    snd = parselmouth.Sound(str(wav_path))
    pitch = snd.to_pitch(time_step=0.01)
    formants = snd.to_formant_burg(
        time_step=0.01,
        max_number_of_formants=5,
        maximum_formant=max_formant,
    )

    f1, f2, f3 = [], [], []
    for t in pitch.ts():
        f0 = pitch.get_value_at_time(t)
        if f0 is None or f0 <= 50.0:
            continue
        v1 = formants.get_value_at_time(1, t)
        v2 = formants.get_value_at_time(2, t)
        v3 = formants.get_value_at_time(3, t)
        if all(v is not None and np.isfinite(v) and v > 0 for v in (v1, v2, v3)):
            f1.append(v1)
            f2.append(v2)
            f3.append(v3)

    if not f1:
        raise ValueError(f"No voiced formant frames found in {wav_path}")

    return float(np.median(f1)), float(np.median(f2)), float(np.median(f3))


def flag_possible_ai_voice(wav_path: Path, f1_med: float, f2_med: float, f3_med: float) -> dict:
    """Heuristic pre-check for likely synthetic/TTS clips (not forensic proof)."""
    snd = parselmouth.Sound(str(wav_path))
    pitch = snd.to_pitch(time_step=0.01)
    f0 = np.array([pitch.get_value_at_time(t) or np.nan for t in pitch.ts()])
    f0_v = f0[np.isfinite(f0) & (f0 > 50.0)]

    jitter_local = np.nan
    try:
        point_process = call(snd, "To PointProcess (periodic, cc)", 75.0, 600.0)
        jitter_local = float(call(point_process, "Get jitter (local)", 0.0, 0.0, 0.0001, 0.02, 1.3))
    except Exception:
        pass

    samples = snd.values[0] if snd.n_channels > 0 else np.array([])
    rms = float(np.sqrt(np.mean(samples**2))) if samples.size else 0.0
    quiet_ratio = float(np.mean(np.abs(samples) < 1e-4)) if samples.size else 0.0
    f0_std = float(np.std(f0_v)) if f0_v.size > 1 else np.nan

    c = 35000.0
    harmonics = np.array([1.0, 3.0, 5.0])
    slope = float(np.dot(harmonics, [f1_med, f2_med, f3_med]) / np.dot(harmonics, harmonics))
    vtl_cm = c / (4.0 * slope)

    reasons = []
    if (f1_med > 750.0 and f3_med > 2900.0) or (f2_med > 2050.0 and f3_med > 3100.0):
        reasons.append("high_formant_profile")
    if vtl_cm < 13.8:
        reasons.append("very_short_vtl")
    if np.isfinite(jitter_local) and jitter_local < 0.006:
        reasons.append("low_jitter")
    if np.isfinite(f0_std) and f0_std < 15.0 and len(f0_v) > 50:
        reasons.append("flat_pitch_std")
    if quiet_ratio > 0.35 and rms > 0.02:
        reasons.append("digital_silence_floor")

    return {
        "flag": "POSSIBLE_AI" if len(reasons) >= 2 else ("REVIEW" if reasons else "LIKELY_HUMAN"),
        "reasons": reasons,
        "vtl_cm": round(vtl_cm, 2),
        "jitter_local": round(jitter_local, 5) if np.isfinite(jitter_local) else None,
        "f0_std_hz": round(f0_std, 1) if np.isfinite(f0_std) else None,
        "quiet_ratio": round(quiet_ratio, 4),
    }


def pick_path(mode: str) -> Path | None:
    """Prompt for a path in terminal; press Enter to open a GUI picker if available."""
    raw = input(f"Enter {mode} path (or press Enter for dialog): ").strip().strip('"')
    if raw:
        return Path(raw).expanduser().resolve()

    try:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        if mode == "file":
            selected = filedialog.askopenfilename(filetypes=[("WAV files", "*.wav"), ("All files", "*.*")])
        else:
            selected = filedialog.askdirectory()
        root.destroy()
        return Path(selected).resolve() if selected else None
    except Exception:
        return None


def confirm_append_flagged(wav_name: str, check: dict, interactive: bool = True) -> bool:
    """Prompt before appending a clip flagged for review or possible AI synthesis."""
    reasons = ", ".join(check["reasons"]) if check["reasons"] else "none"
    print(
        f"  [FLAG: {check['flag']}] {wav_name} | reasons: {reasons} "
        f"| jitter: {check['jitter_local']} | f0_std: {check['f0_std_hz']}"
    )
    if not interactive:
        return True
    ans = input("  Append anyway? (y/N): ").strip().lower()
    return ans in ("y", "yes")


def _next_label_index(clips: list[tuple], speaker: str) -> int:
    count = sum(1 for name, *_ in clips if speaker_key(name).lower() == speaker.lower())
    return count + 1


def _import_wav(
    wav: Path,
    clips: list[tuple],
    speaker_override: str | None = None,
    interactive_flags: bool = True,
) -> None:
    f1, f2, f3 = extract_formant_medians(wav)
    check = flag_possible_ai_voice(wav, f1, f2, f3)

    if interactive_flags:
        print(
            f"[DIAG] {wav.name} | F1/F2/F3: {f1:.1f}/{f2:.1f}/{f3:.1f} Hz "
            f"| vtl_cm: {check['vtl_cm']} | jitter_local: {check['jitter_local']} "
            f"| f0_std_hz: {check['f0_std_hz']} | quiet_ratio: {check['quiet_ratio']} "
            f"| flag: {check['flag']}"
        )

    if check["flag"] != "LIKELY_HUMAN":
        if not confirm_append_flagged(wav.name, check, interactive=interactive_flags):
            print(f"Skipped {wav.name} (flagged {check['flag']}).")
            return

    if speaker_override:
        idx = _next_label_index(clips, speaker_override)
        label = f"{speaker_override}##{idx}"
    else:
        label = wav.stem

    clips.append((label, f1, f2, f3))
    print(f"Added: {label} ({f1:.1f}, {f2:.1f}, {f3:.1f} Hz) [{check['flag']}]")


def cluster_person_folder(
    clips: list[tuple],
    folder: Path,
    speaker_name: str,
    recursive: bool = True,
    interactive_flags: bool = False,
) -> None:
    """Cluster all .wav samples inside one person's folder under Speaker##1, Speaker##2, ..."""
    pattern = "**/*.wav" if recursive else "*.wav"
    wav_files = sorted(folder.glob(pattern))
    if not wav_files:
        print(f"No .wav files found in {folder}")
        return

    print(f"\nClustering {len(wav_files)} WAV file(s) from '{folder}' as '{speaker_name}'...")
    for wav in wav_files:
        try:
            _import_wav(
                wav,
                clips,
                speaker_override=speaker_name,
                interactive_flags=interactive_flags,
            )
        except Exception as exc:
            print(f"Skipped {wav.name}: {exc}")


def add_audio_to_clips(clips: list[tuple], choice: str, recursive: bool = False) -> None:
    """Append extracted (name, F1, F2, F3) entries to `clips` in place."""
    if choice == "1":
        path = pick_path("file")
        if not path or not path.is_file():
            print("Invalid or cancelled file.")
            return
        _import_wav(path, clips)

    elif choice == "2":
        folder = pick_path("directory")
        if not folder or not folder.is_dir():
            print("Invalid or cancelled directory.")
            return
        pattern = "**/*.wav" if recursive else "*.wav"
        wav_files = sorted(folder.glob(pattern))
        if not wav_files:
            print(f"No .wav files found in {folder}")
            return
        for wav in wav_files:
            try:
                _import_wav(wav, clips)
            except Exception as exc:
                print(f"Skipped {wav.name}: {exc}")

    elif choice == "3":
        folder = pick_path("person folder")
        if not folder or not folder.is_dir():
            print("Invalid or cancelled person folder.")
            return
        default_name = folder.name.strip()
        speaker_name = input(f"Speaker name [{default_name}]: ").strip() or default_name
        quiet_batch = input("Auto-keep flagged clips in batch? (Y/n): ").strip().lower() != "n"
        cluster_person_folder(
            clips=clips,
            folder=folder,
            speaker_name=speaker_name,
            recursive=recursive,
            interactive_flags=not quiet_batch,
        )

    else:
        print("Skipping new audio import.")


def print_results(clips: list[tuple]) -> None:
    """Print raw clip table."""
    if not clips:
        print("\nNo clips in dataset.")
        return
    print("\nClip Label       | F1 / F2 / F3 (Hz)         | VTL (cm)  | Height")
    print("-" * 76)
    for name, f1, f2, f3 in clips:
        res = estimate_height_from_formants(f1, f2, f3)
        print(
            f"{name[:16]:16s} | {f1:6.1f} / {f2:6.1f} / {f3:6.1f} | "
            f"{res['vtl_cm']:5.2f} cm  | {res['height_cm']:5.1f} cm ({res['height_ft_in']})"
        )


def summarize_by_speaker(
    clips: list[tuple],
    skip_prefix: str = "ai_sampl",
    spread_warn_cm: float = 1.0,
) -> None:
    """Group clips by Speaker##N and print clean averaged/median speaker summary."""
    if not clips:
        return

    grouped: dict[str, list[tuple[float, float, float, float]]] = defaultdict(list)
    for name, f1, f2, f3 in clips:
        key = speaker_key(name)
        if key.lower().startswith(skip_prefix.lower()):
            continue
        vtl_cm = estimate_height_from_formants(f1, f2, f3)["vtl_cm"]
        grouped[key].append((f1, f2, f3, vtl_cm))

    if not grouped:
        print("\nNo non-AI speaker clusters to summarize.")
        return

    print("\nClustered Speaker Summary (Mess-Free)")
    print("Speaker      | Takes | Avg F1/F2/F3 (Hz)       | Avg VTL | Med VTL | Spread | Avg Height | Status")
    print("-" * 104)
    for key in sorted(grouped):
        arr = np.array(grouped[key], dtype=float)
        avg_f1, avg_f2, avg_f3 = np.mean(arr[:, :3], axis=0)
        vtls = arr[:, 3]

        avg_vtl = float(np.mean(vtls))
        med_vtl = float(np.median(vtls))
        spread = float(vtls.max() - vtls.min())

        avg_cm = 170.0 + (avg_vtl - 16.5) * 4.5
        total_in = avg_cm / 2.54
        ft, inch = int(total_in // 12), total_in % 12
        status = "WIDE SPREAD" if spread > spread_warn_cm else "OK"

        print(
            f"{key:12s} | {len(vtls):5d} | "
            f"{avg_f1:5.1f}/{avg_f2:6.1f}/{avg_f3:6.1f} | "
            f"{avg_vtl:7.2f} | {med_vtl:7.2f} | {spread:6.2f} | "
            f"{avg_cm:5.1f} ({ft}'{inch:4.1f}\") | {status}"
        )


def main() -> None:
    clips: list[tuple] = []

    while True:
        print("\nAdd audio to dataset:")
        print("  1 = Single .wav file")
        print("  2 = Flat folder of mixed .wav files")
        print("  3 = Cluster one person's folder (auto-labels Speaker##1, Speaker##2...)")
        print("  Enter / done = Finish & print summary")
        choice = input("Choice: ").strip().lower()

        if choice in ("", "done", "q", "quit"):
            break

        recursive = False
        if choice in ("2", "3"):
            recursive = input("Include subfolders? (Y/n): ").strip().lower() != "n"

        add_audio_to_clips(clips, choice=choice, recursive=recursive)

    print_results(clips)
    summarize_by_speaker(clips)


if __name__ == "__main__":
    main()