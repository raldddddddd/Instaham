from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def predict_largest_mask(
    model,
    image_path: str | Path,
    imgsz: int = 640,
    conf: float = 0.25,
    device: int | str = 'cpu',
) -> tuple[np.ndarray | None, float]:
    results = model.predict(source=str(image_path), imgsz=imgsz, conf=conf, verbose=False, device=device)
    if not results:
        return None, 0.0
    result = results[0]
    if result.masks is None or len(result.masks.data) == 0:
        return None, 0.0
    masks = result.masks.data.detach().cpu().numpy()
    areas = masks.reshape(len(masks), -1).sum(axis=1)
    index = int(np.argmax(areas))
    mask = (masks[index] > 0.5).astype(np.uint8) * 255
    original_h, original_w = result.orig_shape
    mask = cv2.resize(mask, (original_w, original_h), interpolation=cv2.INTER_NEAREST)
    confidence = float(result.boxes.conf[index].item()) if result.boxes is not None and len(result.boxes.conf) > index else 0.0
    return mask, confidence
