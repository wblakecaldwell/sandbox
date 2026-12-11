"""Plain Kokoro (am_fenrir) takes of the sign-off line, mastered with the series chain. No pitch editing."""
import sys
from pathlib import Path
import numpy as np
import soundfile as sf
sys.path.insert(0, str(Path.cwd() / "tools" / "video"))
import mastering

VARIANTS = [
    ("A", "Good luck, Pit!", 1.0),
    ("B", "Good luck, Pit!", 0.92),
    ("C", "Good luck out there, Pit!", 1.0),
    ("D", "Good luck on Stage 2, Pit!".replace("2", "two"), 1.0),
    ("E", "Good luck, Pit. You've got this!", 1.0),
    ("F", "Go get 'em, Pit. Good luck!", 1.0),
    ("G", "Good luck, Pit. We're rooting for you!", 0.96),
    ("H", "Good luck, Pit... we're all rooting for you!", 0.96),
]
OUT = Path(__file__).resolve().parent / "luck"
OUT.mkdir(exist_ok=True)
from mlx_audio.tts.utils import load_model
km = load_model("mlx-community/Kokoro-82M-bf16")
for tag, text, speed in VARIANTS:
    segs = [np.asarray(r.audio, np.float32) for r in km.generate(text, voice="am_fenrir", speed=speed, lang_code="a")]
    y = mastering.master_cue_48k(np.concatenate(segs), 24000)
    name = f"luck_{tag}.wav"
    sf.write(OUT / name, np.column_stack([y, y]), mastering.SR, subtype="PCM_16")
    print(f"{name}: {text!r} speed {speed} ({len(y) / mastering.SR:.2f}s)")
