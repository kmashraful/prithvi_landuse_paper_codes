"""Tasseled-cap transformation for Landsat 8/9 OLI (Baig et al., 2014).

Components, in order: brightness, greenness, wetness, and the fourth to sixth components.
The coefficients apply to bands B2, B3, B4, B5, B6, B7; the HLS composite stores them as B4, B3, B2, B5, B6, B7.
"""
import numpy as np

_RAW_BAND_ORDER = ["B4", "B3", "B2", "B5", "B6", "B7"]
_OLI_STANDARD = ["B2", "B3", "B4", "B5", "B6", "B7"]
BAND_REORDER_IDX = [_RAW_BAND_ORDER.index(b) for b in _OLI_STANDARD]

TC_TABLE = [
    [0.3029, 0.2786, 0.4733, 0.5599, 0.5080, 0.1872],
    [-0.2941, -0.2430, -0.5424, 0.7276, 0.0713, -0.1608],
    [0.1511, 0.1973, 0.3283, 0.3407, -0.7117, -0.4559],
    [-0.8239, 0.0849, 0.4396, -0.0580, 0.2013, -0.2773],
    [-0.3294, 0.0557, 0.1056, 0.1855, -0.4349, 0.8085],
    [0.1079, -0.9023, 0.4119, 0.0575, -0.0259, 0.0252],
]
TC_COEFS = np.array(TC_TABLE, dtype=np.float32)

TC_COMPONENT_NAMES = ["B", "G", "W", "T4", "T5", "T6"]
PER_PIXEL_FEATURE_NAMES = TC_COMPONENT_NAMES + _OLI_STANDARD


def stable_sort_desc_by_brightness(tile):
    """Sort pixel rows by descending brightness (column 0); rows with missing brightness go last."""
    B = tile[:, 0]
    order = np.argsort(-B, kind="stable")
    return tile[order]
