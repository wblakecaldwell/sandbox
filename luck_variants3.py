"""Diagnose and fix a short, clipped "Pit" at the end of the sign-off, using only Kokoro's own controls:
speed, Misaki phoneme overrides, and synthesizing the name as its own pass (as the pipeline already does per line)."""
import sys
from pathlib import Path
import numpy as np
import soundfile as sf
sys.path.insert(0, str(Path.cwd() / "tools" / "video"))
import mastering

SR = 24000
OUT = Path(__file__).resolve().parent / "luck3"
OUT.mkdir(exist_ok=True)
from mlx_audio.tts.utils import load_model
km = load_model("mlx-community/Kokoro-82M-bf16")


def say(text, speed):
    return np.concatenate([np.asarray(r.audio, np.float32) for r in km.generate(text, voice="am_fenrir", speed=speed, lang_code="a")])


def two_pass(a, sa, b, sb, gap):
    x, y = say(a, sa), say(b, sb)
    trim = lambda z: mastering.trim_with_breath_margins(mastering.resample_mono(z, SR, mastering.SR), thresh_db=-52.0,
                                                        onset_ms=35.0, release_ms=120.0, fade_ms=15.0)
    return np.concatenate([trim(x), np.zeros(int(gap * mastering.SR), np.float32), trim(y)]), mastering.SR


VARIANTS = [
    ("K1", "two", ("Good luck,", 0.96, "Pit!!...", 0.75, 0.14)),
    ("K2", "two", ("Good luck,", 0.96, "Pit!...", 0.80, 0.14)),
    ("K3", "two", ("Good luck,", 0.92, "Pit!", 0.70, 0.18)),
    ("K4", "two", ("Good luck!", 0.96, "Pit!!...", 0.75, 0.20)),
]


def last_word_stats(y, sr):
    """Duration of the final word (after the last >=60 ms gap), its loud core, and how its ending decays."""
    hop = int(0.005 * sr)
    env = np.array([20 * np.log10(np.sqrt(np.mean(y[p:p + hop] ** 2)) + 1e-9) for p in range(0, len(y) - hop, hop)])
    pk = env.max()
    voiced = env > pk - 45
    idx = np.nonzero(voiced)[0]
    end = idx[-1]
    k = end
    gap = 0
    while k > 0:
        gap = gap + 1 if not voiced[k] else 0
        if gap * hop >= 0.06 * sr:
            break
        k -= 1
    start = k + gap
    core = int((env[start:end + 1] > pk - 20).sum())
    tail = env[max(start, end - 8):end + 1]
    return {"word_s": round((end - start) * hop / sr, 3), "core_s": round(core * hop / sr, 3),
            "last40ms_dB": [int(v - pk) for v in tail]}


for tag, kind, spec in VARIANTS:
    if kind == "name":
        raw = say(*spec)
        hop = int(0.005 * SR)
        env = np.array([20 * np.log10(np.sqrt(np.mean(raw[p:p + hop] ** 2)) + 1e-9) for p in range(0, len(raw) - hop, hop)])
        voiced = np.nonzero(env > env.max() - 45)[0]
        print(f"name {tag}: {spec[0]!r} speed {spec[1]}: array {len(raw) / SR:.2f}s, word {(voiced[-1] - voiced[0]) * hop / SR:.3f}s, "
              f"core {(env > env.max() - 20).sum() * hop / SR:.3f}s, last 20ms of array {env[-4:].max() - env.max():.0f} dB re peak, "
              f"silence after word {(len(env) - voiced[-1]) * hop / SR:.3f}s", flush=True)
        continue
    if kind == "single":
        raw = say(*spec)
        rsr = SR
        label = f"{spec[0]!r} speed {spec[1]}"
    else:
        raw, rsr = two_pass(*spec)
        label = f"{spec[0]!r}@{spec[1]} + {spec[4]:.2f}s + {spec[2]!r}@{spec[3]}"
    m = mastering.master_cue_48k(raw, rsr)
    sf.write(OUT / f"luck3_{tag}.wav", np.column_stack([m, m]), mastering.SR, subtype="PCM_16")
    print(f"luck3_{tag}: {label}\n   raw    {last_word_stats(raw, rsr)}\n   master {last_word_stats(m, mastering.SR)}", flush=True)
