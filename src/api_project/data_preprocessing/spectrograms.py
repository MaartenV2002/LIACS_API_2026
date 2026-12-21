import librosa
import numpy as np


def extract_log_mel_spectrogram(
    audio: np.ndarray,
    sample_rate: int,
    n_mels: int = 128,
    n_fft: int = 1024,
    hop_length: int = 256,
) -> np.ndarray:
    # Convert waveform to mel power spectrogram
    mel_spectrogram = librosa.feature.melspectrogram(
        y=audio,
        sr=sample_rate,
        n_mels=n_mels,
        n_fft=n_fft,
        hop_length=hop_length,
        power=2.0,
    )

    # Convert power values to decibels
    log_mel = librosa.power_to_db(
        mel_spectrogram,
        ref=1.0,
    )

    return log_mel.astype(np.float32)
