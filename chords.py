"""오디오 파일에서 박자 단위 코드 진행을 추정한다.

코드 인식은 사전학습된 딥러닝 모델 lv-chordia(ISMIR 2019, Jiang 외
"Large-Vocabulary Chord Transcription via Chord Structure Decomposition",
5개 신경망 앙상블 + HMM 디코딩)가 맡고, 박자는 librosa로 찾아
모델이 낸 코드 구간을 박자 격자에 맞춘다.
"""

import sys
from pathlib import Path

import numpy as np
import librosa

SR = 22050
HOP = 512
ANALYSIS_VERSION = 6

_PITCH = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}

# 모델의 코드 종류 → (3화음으로 줄인 표기, 자세한 표기, 조성 추정용 구성음)
_QUALITY = {
    "maj": ("", "", (0, 4, 7)),
    "min": ("m", "m", (0, 3, 7)),
    "aug": ("aug", "aug", (0, 4, 8)),
    "dim": ("dim", "dim", (0, 3, 6)),
    "sus4": ("sus4", "sus4", (0, 5, 7)),
    "sus2": ("sus2", "sus2", (0, 2, 7)),
    "sus4(b7)": ("sus4", "7sus4", (0, 5, 7, 10)),
    "7": ("", "7", (0, 4, 7, 10)),
    "maj7": ("", "maj7", (0, 4, 7, 11)),
    "min7": ("m", "m7", (0, 3, 7, 10)),
    "hdim7": ("dim", "m7b5", (0, 3, 6, 10)),
    "dim7": ("dim", "dim7", (0, 3, 6, 9)),
    "9": ("", "9", (0, 4, 7, 10, 2)),
    "maj9": ("", "maj9", (0, 4, 7, 11, 2)),
    "min9": ("m", "m9", (0, 3, 7, 10, 2)),
    "11": ("", "11", (0, 7, 10, 2, 5)),
    "13": ("", "13", (0, 4, 7, 10, 9)),
}
_BASS_INTERVAL = {"2": 2, "b3": 3, "3": 4, "5": 7, "b7": 10}

# Krumhansl-Kessler 조성 프로파일
_KS_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
_KS_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])


def _locate_weights():
    """lv-chordia가 가중치를 못 찾으면 학습 안 된 상태로 조용히 돌기 때문에 미리 확인한다."""
    import lv_chordia
    from lv_chordia.mir import common

    candidates = [
        Path(common.CACHE_DATA_PATH),
        Path(sys.prefix) / "share" / "lv-chordia" / "cache_data",
        Path(lv_chordia.__file__).parents[4] / "share" / "lv-chordia" / "cache_data",
    ]
    for path in candidates:
        if any(path.glob("*.sdict")):
            common.CACHE_DATA_PATH = str(path)
            return
    raise RuntimeError("코드 인식 모델의 가중치 파일을 찾을 수 없습니다. lv-chordia를 다시 설치해 주세요.")


def _parse_label(label):
    """'Bb:min7/b7' → (근음, 줄인 표기, 자세한 표기, 베이스음, 구성음). 코드 없음은 근음 -1."""
    if ":" not in label:
        return (-1, "", "", -1, ())
    root_name, rest = label.split(":", 1)
    root = (_PITCH[root_name[0]] + root_name.count("#") - root_name.count("b")) % 12
    quality, _, bass_degree = rest.partition("/")
    simple, detail, tones = _QUALITY.get(quality, ("", "", (0, 4, 7)))
    bass = (root + _BASS_INTERVAL[bass_degree]) % 12 if bass_degree in _BASS_INTERVAL else -1
    return (root, simple, detail, bass, tones)


def _estimate_key(profile):
    best = (-2.0, 0, "major")
    for tonic in range(12):
        for mode, ks in (("major", _KS_MAJOR), ("minor", _KS_MINOR)):
            r = np.corrcoef(profile, np.roll(ks, tonic))[0, 1]
            if r > best[0]:
                best = (r, tonic, mode)
    return {"tonic": best[1], "mode": best[2]}


def _beat_times(path):
    y, _ = librosa.load(path, sr=SR, mono=True)
    duration = len(y) / SR
    if duration < 5:
        raise ValueError("오디오가 너무 짧습니다.")
    tempo, frames = librosa.beat.beat_track(y=y, sr=SR, hop_length=HOP)
    tempo = float(np.atleast_1d(tempo)[0])
    times = librosa.frames_to_time(np.unique(frames), sr=SR, hop_length=HOP)
    times = times[times < duration - 0.05]
    if len(times) < 8:  # 박자를 못 잡은 경우 0.5초 격자로 대체
        times, tempo = np.arange(0, duration - 0.05, 0.5), 120.0
    return times, tempo, duration


def analyze(path, progress=lambda stage: None):
    path = str(path)
    progress("load")
    _locate_weights()
    from lv_chordia import chord_recognition

    progress("beats")
    times, tempo, duration = _beat_times(path)

    progress("chords")
    segments = [
        (seg["start_time"], seg["end_time"], _parse_label(seg["chord"]))
        for seg in chord_recognition(path)
    ]
    if not any(chord[0] >= 0 for _, _, chord in segments):
        raise ValueError("이 오디오에서는 코드를 찾지 못했습니다.")

    # 각 박에는 그 박과 가장 길게 겹치는 코드 구간을 붙인다
    edges = np.append(times, duration)
    profile = np.zeros(12)
    beats = []
    first = 0
    for i, start in enumerate(times):
        end = edges[i + 1]
        while first < len(segments) - 1 and segments[first][1] <= start:
            first += 1
        best, best_overlap = segments[first][2], 0.0
        for seg_start, seg_end, chord in segments[first:]:
            if seg_start >= end:
                break
            overlap = min(end, seg_end) - max(start, seg_start)
            if overlap > best_overlap:
                best, best_overlap = chord, overlap
        root, simple, detail, bass, tones = best
        if root >= 0:
            profile[root] += (end - start) * 0.5  # 근음에 가중치를 더 준다
            for interval in tones:
                profile[(root + interval) % 12] += end - start
        beats.append([round(float(start), 3), root, simple, detail, bass])

    return {
        "version": ANALYSIS_VERSION,
        "duration": round(duration, 2),
        "tempo": round(tempo, 1),
        "key": _estimate_key(profile),
        # [시작 시각(초), 근음(0=C, -1=없음), 3화음 표기, 자세한 표기, 베이스음(-1=근음과 같음)]
        "beats": beats,
    }
