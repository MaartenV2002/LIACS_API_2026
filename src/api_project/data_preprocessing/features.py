import librosa
import numpy as np


def extract_features(
    audio: np.ndarray,
    sample_rate: int,
    n_mfcc: int = 20,
) -> np.ndarray:
    features = []

    # MFCCs
    # https://en.wikipedia.org/wiki/Mel-frequency_cepstrum
    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=sample_rate,
        n_mfcc=n_mfcc,
    )
    features.extend(np.mean(mfcc, axis=1))
    features.extend(np.std(mfcc, axis=1))

    # Spectral centroid
    # Audio waveform -> short frames (size + hop) -> FFT -> calculate weighted mean of frequencies for every frame
    # -> Summarize these by averaging these values across all frames -> also calculate the standard deviation of these values across all frames (shows how much it changes)
    centroid = librosa.feature.spectral_centroid(
        y=audio,
        sr=sample_rate,
    )
    features.extend([
        np.mean(centroid),
        np.std(centroid),
    ])

    # Spectral bandwidth
    # Calculate spectral centroid for every frame
    # -> measure how spread out the frequencies are around the centroid for every frame: bandwidth
    # -> Summarize these bandwidth values by taking the mean across all frames
    # -> Also calculate the standard deviation across all frames
    bandwidth = librosa.feature.spectral_bandwidth(
        y=audio,
        sr=sample_rate,
    )
    features.extend([
        np.mean(bandwidth),
        np.std(bandwidth),
    ])

    # Spectral rolloff
    # Audio waveform -> short frames (size + hop) -> FFT -> calculate the cumulative spectral energy for every frame
    # -> Find the frequency (start from bottom) where the cumulative energy reaches 85% of the total energy (librosa default)
    # -> Summarize these rolloff frequencies by taking the mean across all frames
    # -> Also calculate the standard deviation across all frames
    rolloff = librosa.feature.spectral_rolloff(
        y=audio,
        sr=sample_rate,
    )
    features.extend([
        np.mean(rolloff),
        np.std(rolloff),
    ])

    # Zero-crossing rate
    # Audio waveform -> short frames (size + hop) -> count how many times the waveform changes sign for every frame
    # -> divide by total number of samples in the frame to get the rate
    # -> Summarize these rates by taking the mean across all frames
    # -> Also calculate the standard deviation across all frames
    zcr = librosa.feature.zero_crossing_rate(audio)
    features.extend([
        np.mean(zcr),
        np.std(zcr),
    ])

    # RMS energy
    # Audio waveform -> short frames (size + hop) -> square every sample in each frame -> take the mean of these squared values for every frame
    # -> take the square root of these mean values -> RMS energy for every frame
    # -> Summarize these RMS energy values by taking the mean across all frames
    # -> Also calculate the standard deviation across all frames
    rms = librosa.feature.rms(y=audio)
    features.extend([
        np.mean(rms),
        np.std(rms),
    ])

    return np.asarray(features, dtype=np.float32)


def get_feature_names(n_mfcc: int = 20) -> list[str]:
    """To be used when explaining the model with SHAP"""
    return (
        [f"MFCC {i} mean" for i in range(1, n_mfcc + 1)]
        + [f"MFCC {i} std" for i in range(1, n_mfcc + 1)]
        + [
            "Spectral centroid mean",
            "Spectral centroid std",
            "Spectral bandwidth mean",
            "Spectral bandwidth std",
            "Spectral rolloff mean",
            "Spectral rolloff std",
            "Zero-crossing rate mean",
            "Zero-crossing rate std",
            "RMS energy mean",
            "RMS energy std",
        ]
    )