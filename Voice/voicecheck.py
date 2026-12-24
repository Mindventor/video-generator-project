import glob
import numpy as np
import pandas as pd
import librosa

rows = []
for f in sorted(glob.glob("*.wav")):
    y, sr = librosa.load(f, sr=None, mono=True)
    y, _ = librosa.effects.trim(y, top_db=35)
    f0, _, _ = librosa.pyin(y, fmin=65, fmax=600, sr=sr)
    f0 = f0[~np.isnan(f0)]
    if len(f0) == 0:
        print(f"{f}: no pitch detected")
        continue
    low, high = np.percentile(f0, [5, 95])
    rows.append({
        "file": f,
        "pitch_hz": np.median(f0),
        "range_semitones": 12 * np.log2(high / low),
        "loudness_db": 20 * np.log10(np.sqrt(np.mean(y**2)) + 1e-9),
        "brightness_hz": librosa.feature.spectral_centroid(y=y, sr=sr).mean(),
        "duration_s": len(y) / sr,
    })

print(pd.DataFrame(rows).round(1).to_string(index=False))