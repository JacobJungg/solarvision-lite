import numpy as np

def simple_suitability(area_px, rectangularity, shade_frac):
    size_norm = float(np.clip(np.sqrt(area_px / 4000.0), 0, 1))
    score = 0.5*size_norm + 0.3*rectangularity + 0.2*(1.0 - float(shade_frac))
    label = "YES" if score >= 0.65 else ("MAYBE" if score >= 0.50 else "NO")
    return score, label
