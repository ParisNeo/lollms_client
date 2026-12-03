
"""Speaker-discriminative acoustic feature extraction and clustering.

This module turns raw audio into lightweight, purely NumPy speaker embeddings
and clusters them into speakers. It avoids heavyweight biometric deps
(speakerlib / pyannote) so it runs anywhere torch/numpy is installed.

Design notes
------------
Whisper's encoder hidden states are optimised for *speech content*, not
*speaker identity*: pooled across time they carry little voice-specific
information, and a hard cosine threshold on them mislabels voices. The
features below target identity directly:

* **MFCC statistics** — cepstral means + std across time capture vocal-tract
  resonances (formants) which are the main speaker cue.
* **Spectral shape** — centroid, bandwidth, rolloff, flux, flatness summarise
  timbre and articulation.
* **Pitch (F0) statistics** — mean/median/std of an autocorrelation pitch
  estimate; pitch is a strong, cheap gender/identity discriminator.
* **Energy dynamics** — loudness mean/std encode vocal-fold drive.

Every embedding is L2-normalised so a plain dot product is a cosine
similarity. Reference (enrolment) samples and runtime segments use the exact
same pipeline, so a simple argmax over reference similarities gives the
speaker name.
"""

from __future__ import annotations

from typing import List, Optional, Sequence

import numpy as np

# Number of MFCC coefficients kept (excluding C0, which is energy-dominated).
_N_MFCC = 20
_N_MELS = 40
_FRAME_LEN = 400   # 25 ms at 16 kHz
_HOP_LEN = 160     # 10 ms at 16 kHz
_F0_MIN = 60.0     # Hz
_F0_MAX = 400.0    # Hz


def _hz_to_mel(hz: np.ndarray | float) -> np.ndarray | float:
    return 2595.0 * np.log10(1.0 + np.asarray(hz) / 700.0)


def _mel_to_hz(mel: np.ndarray | float) -> np.ndarray | float:
    return 700.0 * (10.0 ** (np.asarray(mel) / 2595.0) - 1.0)


def _mel_filterbank(n_mels: int, n_fft_bins: int, sample_rate: int) -> np.ndarray:
    """Triangular Mel filterbank matrix of shape (n_mels, n_fft_bins)."""
    low_mel = _hz_to_mel(0.0)
    high_mel = _hz_to_mel(sample_rate / 2.0)
    mel_points = np.linspace(low_mel, high_mel, n_mels + 2)
    hz_points = _mel_to_hz(mel_points)
    bin_points = np.floor((n_fft_bins + 1) * hz_points / sample_rate).astype(int)
    bin_points = np.clip(bin_points, 0, n_fft_bins)
    fb = np.zeros((n_mels, n_fft_bins), dtype=np.float64)
    for m in range(1, n_mels + 1):
        left, center, right = bin_points[m - 1], bin_points[m], bin_points[m + 1]
        if center > left:
            fb[m - 1, left:center] = (np.arange(left, center) - left) / (center - left)
        if right > center:
            fb[m - 1, center:right] = (right - np.arange(center, right)) / (right - center)
    return fb


def _frame_signal(audio: np.ndarray, frame_len: int, hop_len: int) -> np.ndarray:
    """Splits a 1-D signal into overlapping frames -> (n_frames, frame_len)."""
    if audio.size < frame_len:
        padded = np.zeros(frame_len, dtype=audio.dtype)
        padded[: audio.size] = audio
        return padded[np.newaxis, :]
    n_frames = 1 + (audio.size - frame_len) // hop_len
    frames = np.lib.stride_tricks.as_strided(
        audio,
        shape=(n_frames, frame_len),
        strides=(audio.strides[0] * hop_len, audio.strides[0]),
    )
    return frames.copy()


def _mfcc_from_audio(
    audio: np.ndarray, sample_rate: int, n_mfcc: int = _N_MFCC, n_mels: int = _N_MELS
) -> np.ndarray:
    """Computes a (n_frames, n_mfcc) MFCC matrix (numpy only)."""
    frames = _frame_signal(audio.astype(np.float64), _FRAME_LEN, _HOP_LEN)
    # Pre-emphasis + Hamming window.
    frames = np.append(frames[:, 0][:, None], frames[:, 1:] - 0.97 * frames[:, :-1], axis=1)
    window = np.hamming(_FRAME_LEN)
    windowed = frames * window

    n_fft = 512
    mag = np.abs(np.fft.rfft(windowed, n=n_fft, axis=1)) ** 2
    fb = _mel_filterbank(n_mels, mag.shape[1], sample_rate)
    mel_energy = mag @ fb.T
    log_mel = np.log(mel_energy + 1e-10)
    # DCT-II (orthonormal) to obtain cepstral coefficients.
    dct_mat = _dct_matrix(n_mels, n_mfcc + 1)
    mfcc = log_mel @ dct_mat.T
    # Drop C0 (overall loudness) and keep the rest.
    return mfcc[:, 1:]


def _dct_matrix(n_in: int, n_out: int) -> np.ndarray:
    """Orthonormal DCT-II matrix of shape (n_out, n_in)."""
    k = np.arange(n_out)[:, None]
    n = np.arange(n_in)[None, :]
    mat = np.cos(np.pi * k * (2 * n + 1) / (2.0 * n_in)) * np.sqrt(2.0 / n_in)
    mat[0, :] *= np.sqrt(0.5)
    return mat


def _estimate_f0(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    """Returns per-frame F0 (Hz) via autocorrelation; 0 for unvoiced frames."""
    frames = _frame_signal(audio.astype(np.float64), _FRAME_LEN, _HOP_LEN)
    lag_min = int(sample_rate / _F0_MAX)
    lag_max = int(sample_rate / _F0_MIN)
    f0 = np.zeros(frames.shape[0], dtype=np.float64)
    for i, frame in enumerate(frames):
        frame = frame - frame.mean()
        if np.sqrt(np.mean(frame ** 2)) < 1e-4:
            continue
        corr = np.correlate(frame, frame, mode="full")[len(frame) - 1:]
        if lag_max >= corr.size:
            continue
        window = corr[lag_min:lag_max]
        peak = int(np.argmax(window)) + lag_min
        if corr[peak] > 0.3 * corr[0]:
            f0[i] = sample_rate / peak
    return f0


def compute_speaker_embedding(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    """Builds an L2-normalised speaker embedding from a mono waveform.

    Args:
        audio: 1-D float32 waveform.
        sample_rate: Sampling rate in Hz (expected ~16 kHz).

    Returns:
        1-D float32 embedding vector (fixed length, unit norm).
    """
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    audio = audio.astype(np.float32)
    if audio.size < sample_rate // 4 or np.sqrt(np.mean(audio ** 2)) < 1e-5:
        return np.zeros(_embedding_dim(), dtype=np.float32)

    mfcc = _mfcc_from_audio(audio, sample_rate)
    mfcc_mean = mfcc.mean(axis=0)
    mfcc_std = mfcc.std(axis=0)

    # Spectral shape statistics.
    frames = _frame_signal(audio.astype(np.float64), _FRAME_LEN, _HOP_LEN)
    mag = np.abs(np.fft.rfft(frames * np.hamming(_FRAME_LEN), n=512, axis=1))
    freqs = np.linspace(0, sample_rate / 2.0, mag.shape[1])
    power = mag ** 2
    total = power.sum(axis=1) + 1e-10
    centroid = (power @ freqs) / total
    bandwidth = np.sqrt(np.maximum((power @ (freqs ** 2)) / total - centroid ** 2, 0.0))
    cumulative = np.cumsum(power, axis=1)
    rolloff = freqs[np.argmax(cumulative >= 0.85 * total[:, None], axis=1)]
    flatness = np.exp(np.mean(np.log(power + 1e-10), axis=1)) / (np.mean(power, axis=1) + 1e-10)
    spectral_stats = np.array([
        centroid.mean(), centroid.std(),
        bandwidth.mean(), bandwidth.std(),
        rolloff.mean(), rolloff.std(),
        flatness.mean(), flatness.std(),
    ])

    # Pitch statistics.
    f0 = _estimate_f0(audio, sample_rate)
    voiced = f0[f0 > 0]
    if voiced.size:
        pitch_stats = np.array([voiced.mean(), voiced.std(), np.median(voiced)])
    else:
        pitch_stats = np.zeros(3)

    # Energy dynamics.
    rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1))
    energy_stats = np.array([rms.mean(), rms.std()])

    # Fuse, but weight speaker-discriminative cues (MFCC, pitch) higher.
    embedding = np.concatenate([
        mfcc_mean * 2.0,
        mfcc_std,
        spectral_stats * 0.5,
        pitch_stats,
        energy_stats,
    ]).astype(np.float32)
    norm = float(np.linalg.norm(embedding))
    if norm > 1e-8:
        embedding /= norm
    return embedding


def _embedding_dim() -> int:
    """Returns the fixed dimensionality of :func:`compute_speaker_embedding`."""
    # MFCC mean (20) + std (20) + spectral (8) + pitch (3) + energy (2).
    return 2 * _N_MFCC + 8 + 3 + 2


def cluster_speaker_embeddings(
    embeddings: Sequence[np.ndarray], threshold: float = 0.72
) -> List[int]:
    """Clusters speaker embeddings via agglomerative (average-linkage) merging.

    Unlike greedy online clustering, this computes a full cosine-similarity
    matrix and repeatedly merges the two closest clusters whose similarity
    exceeds ``threshold``. This is order-independent and far less prone to
    splitting one voice into several speakers.

    Args:
        embeddings: List of unit-norm embedding vectors.
        threshold: Minimum average cosine similarity to merge two clusters.

    Returns:
        A list of cluster labels (0..K-1), aligned with ``embeddings``.
    """
    n = len(embeddings)
    if n == 0:
        return []
    if n == 1:
        return [0]

    matrix = np.vstack([np.asarray(e, dtype=np.float64) for e in embeddings])
    sim = matrix @ matrix.T

    # Each sample starts as its own cluster; `clusters[i]` is the member set.
    clusters: List[List[int]] = [[i] for i in range(n)]
    active = list(range(n))

    while len(active) > 1:
        best_pair = None
        best_sim = -np.inf
        for ai in range(len(active)):
            for bi in range(ai + 1, len(active)):
                ca, cb = clusters[active[ai]], clusters[active[bi]]
                avg = float(sim[np.ix_(ca, cb)].mean())
                if avg > best_sim:
                    best_sim = avg
                    best_pair = (active[ai], active[bi])
        if best_pair is None or best_sim < threshold:
            break
        left, right = best_pair
        clusters[left].extend(clusters[right])
        clusters[right] = []
        active.remove(right)

    # Relabel by order of first appearance for deterministic, readable output.
    labels = [0] * n
    ordered_clusters = sorted(
        [sorted(c) for c in clusters if c], key=lambda members: members[0]
    )
    for label, members in enumerate(ordered_clusters):
        for idx in members:
            labels[idx] = label
    return labels


def match_clusters_to_references(
    embeddings: Sequence[np.ndarray],
    labels: Sequence[int],
    references: dict[str, np.ndarray],
    confidence_floor: float = 0.35,
) -> dict[int, str]:
    """Assigns speaker names to clusters using enrolment voice samples.

    Each cluster's *mean* embedding is compared (cosine) against every
    reference embedding; a cluster is labelled with its argmax reference
    provided the similarity clears ``confidence_floor``. A reference name is
    assigned to at most one cluster (the most confident one) so two voices are
    never merged into the same name.

    Args:
        embeddings: Per-segment embeddings.
        labels: Cluster label per segment.
        references: Mapping of speaker name -> unit-norm reference embedding.
        confidence_floor: Minimum cosine similarity to accept a name.

    Returns:
        Mapping of cluster label -> speaker name (only for confident matches).
    """
    if not references or not labels:
        return {}

    cluster_members: dict[int, List[int]] = {}
    for idx, label in enumerate(labels):
        cluster_members.setdefault(int(label), []).append(idx)

    ref_names = list(references.keys())
    ref_matrix = np.vstack([references[name] for name in ref_names])

    # Compute best (cluster, name) pairs with their score, then greedily
    # assign highest-scoring pairs to avoid duplicate names.
    scored_pairs: List[tuple[float, int, str]] = []
    for c_label, members in cluster_members.items():
        mean_emb = np.mean([embeddings[i] for i in members], axis=0)
        norm = float(np.linalg.norm(mean_emb))
        if norm < 1e-8:
            continue
        mean_emb /= norm
        sims = ref_matrix @ mean_emb
        best_idx = int(np.argmax(sims))
        best_sim = float(sims[best_idx])
        if best_sim >= confidence_floor:
            scored_pairs.append((best_sim, c_label, ref_names[best_idx]))

    scored_pairs.sort(reverse=True)
    assignment: dict[int, str] = {}
    used_names: set[str] = set()
    for _sim, c_label, name in scored_pairs:
        if name in used_names:
            continue
        assignment[c_label] = name
        used_names.add(name)
    return assignment
