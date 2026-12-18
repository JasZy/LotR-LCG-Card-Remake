"""LaMa inpainting via IOPaint, on the CPU. fill(img_bgr_uint8, mask_uint8_255) -> bgr uint8."""
import numpy as np

_model = None


def fill(img_bgr, mask):
    global _model
    from iopaint.model_manager import ModelManager
    from iopaint.schema import InpaintRequest
    if _model is None:
        _model = ModelManager(name="lama", device="cpu")
    rgb = np.ascontiguousarray(img_bgr[..., ::-1])
    out = _model(rgb, mask, InpaintRequest())  # IOPaint returns BGR
    return np.asarray(out).astype(np.uint8)
