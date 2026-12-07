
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


def _centered_cosine_similarity(matrix: np.ndarray) -> np.ndarray:
    """Cosine similarity after removing the shared (global-mean) component.

    Speaker embeddings share a large common component (every human voice has
    similar formant/spectral structure), so raw cosine similarities between
    *different* speakers are inflated (often 0.75-0.90) and a fixed threshold
    collapses all voices into one cluster. Centering each dimension by its
    cross-segment mean cancels that common direction so the residual similarity
    reflects *speaker-discriminative* differences.
    """
    centered = matrix - matrix.mean(axis=0, keepdims=True)
    norms = np.linalg.norm(centered, axis=1, keepdims=True)
    # A segment whose centered vector collapses to zero (degenerate) is left as
    # a zero row -> zero similarity with everything -> it forms its own cluster.
    safe_norms = np.where(norms > 1e-8, norms, 1.0)
    normalized = centered / safe_norms
    return normalized @ normalized.T


def _adaptive_threshold(sim: np.ndarray, floor: float, ceil: float) -> float:
    """Derives a data-driven merge cut from the similarity distribution.

    Takes the strict upper-triangle pairwise similarities, sorts them, and
    locates the single largest gap between consecutive values. That gap is the
    natural boundary between "same speaker" (high) and "different speaker"
    (low) similarities, making the cut robust to how tightly/loosely the
    embedding model packs a particular recording. The result is clamped to
    ``[floor, ceil]`` so pathological distributions cannot produce absurd cuts.
    """
    n = sim.shape[0]
    if n < 2:
        return floor
    upper = sim[np.triu_indices(n, k=1)]
    if upper.size == 0:
        return floor
    ordered = np.sort(upper)
    if ordered.size == 1:
        return float(np.clip(ordered[0], floor, ceil))
    gaps = np.diff(ordered)
    gap_idx = int(np.argmax(gaps))
    # Merge cut sits just below the higher side of the biggest gap.
    cut = float(ordered[gap_idx + 1] - gaps[gap_idx] / 2.0)
    return float(np.clip(cut, floor, ceil))


def _pairwise_average_similarity(sim: np.ndarray, a: List[int], b: List[int]) -> float:
    """Mean cross-cluster similarity between member sets ``a`` and ``b``."""
    return float(sim[np.ix_(a, b)].mean())


def cluster_speaker_embeddings(
    embeddings: Sequence[np.ndarray],
    threshold: Optional[float] = None,
    expected_speakers: Optional[int] = None,
) -> List[int]:
    """Clusters speaker embeddings into distinct voices (order-independent).

    Strategy
    --------
    1. **Center** the embeddings to cancel the common "human voice" component
       before measuring similarity (see :func:`_centered_cosine_similarity`).
    2. **Agglomerative average-linkage merging** over that centered cosine
       similarity, which is far less prone to splitting one voice than greedy
       online clustering.
    3. **Data-adaptive cut**: when ``threshold`` is None, the merge cut is
       derived from the largest gap in the similarity distribution rather than a
       fixed constant — this is what prevents all voices from collapsing into a
       single cluster when inter-speaker similarity is high.
    4. **Expected-count guard**: when the caller knows the number of speakers
       (e.g. from named ``participants``), merging stops exactly at that count
       so two speakers are never silently merged into one.

    Args:
        embeddings: List of unit-norm embedding vectors.
        threshold: Optional explicit merge cut on centered cosine similarity.
            When None, an adaptive threshold is computed per call.
        expected_speakers: Optional known speaker count. When provided and
            ``>= 1``, clustering stops merging once exactly this many clusters
            remain (a hard upper bound on how far to collapse).

    Returns:
        A list of cluster labels (0..K-1), aligned with ``embeddings`` and
        ordered by first appearance for deterministic, readable output.
    """
    n = len(embeddings)
    if n == 0:
        return []
    if n == 1:
        return [0]

    matrix = np.vstack([np.asarray(e, dtype=np.float64) for e in embeddings])
    sim = _centered_cosine_similarity(matrix)

    floor = 0.10
    ceil = 0.95
    cut = float(np.clip(threshold, floor, ceil)) if threshold is not None else _adaptive_threshold(sim, floor, ceil)

    # Each sample starts as its own cluster; `clusters[i]` is the member set.
    clusters: List[List[int]] = [[i] for i in range(n)]
    active = list(range(n))

    # Never merge below the known/expected number of speakers.
    known_count = (
        min(int(expected_speakers), n)
        if (expected_speakers is not None and expected_speakers >= 1)
        else None
    )

    while len(active) > 1:
        best_pair = None
        best_sim = -np.inf
        for ai in range(len(active)):
            for bi in range(ai + 1, len(active)):
                avg = _pairwise_average_similarity(sim, clusters[active[ai]], clusters[active[bi]])
                if avg > best_sim:
                    best_sim = avg
                    best_pair = (active[ai], active[bi])
        if best_pair is None:
            break
        # Hard stop: never collapse below the caller's known speaker count.
        if known_count is not None and len(active) <= known_count:
            break
        # Otherwise stop once the closest remaining pair no longer looks like
        # the same speaker (adaptive cut). When a known count is given we keep
        # merging to honour it regardless of the cut.
        if known_count is None and best_sim < cut:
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
