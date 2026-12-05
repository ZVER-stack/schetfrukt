from __future__ import annotations

import math

import cv2
import numpy as np


def tighten_boxes(photo, boxes):
    """Refine each detector rectangle when the pixels support a nearby boundary."""
    if not boxes:
        return boxes
    rgb = np.asarray(photo)
    return [_tighten(rgb, box) for box in boxes]


def _tighten(rgb, box):
    x1, y1, x2, y2 = box['xyxy']
    box_width, box_height = x2 - x1, y2 - y1
    if min(box_width, box_height) < 25:
        return box

    image_height, image_width = rgb.shape[:2]
    left = max(0, math.floor(x1 - box_width * .10))
    top = max(0, math.floor(y1 - box_height * .10))
    right = min(image_width, math.ceil(x2 + box_width * .10))
    bottom = min(image_height, math.ceil(y2 + box_height * .10))
    crop = rgb[top:bottom, left:right]
    crop_height, crop_width = crop.shape[:2]
    scale = min(1, 180 / max(crop_width, crop_height))
    width, height = round(crop_width * scale), round(crop_height * scale)
    if min(width, height) < 15:
        return box
    scale_x, scale_y = width / crop_width, height / crop_height
    frame = cv2.resize(crop, (width, height), interpolation=cv2.INTER_AREA)
    frame = cv2.cvtColor(frame, cv2.COLOR_RGB2LAB)

    a, b, c, d = (round((x1-left)*scale_x), round((y1-top)*scale_y),
                  round((x2-left)*scale_x), round((y2-top)*scale_y))
    mask = np.full((height, width), cv2.GC_BGD, dtype=np.uint8)
    margin_x, margin_y = max(1, round((c-a)*.025)), max(1, round((d-b)*.025))
    mask[max(0,b-margin_y):min(height,d+margin_y), max(0,a-margin_x):min(width,c+margin_x)] = cv2.GC_PR_BGD
    if box['class'] == 'banana':
        mask[b:d,a:c] = cv2.GC_PR_FGD
    else:
        # The corners are more likely to contain shadows or adjacent fruit.
        center = ((a+c)//2, (b+d)//2)
        cv2.ellipse(mask, center, (max(1,(c-a)//2), max(1,(d-b)//2)),
                    0, 0, 360, cv2.GC_PR_FGD, thickness=-1)
        cv2.ellipse(mask, center, (max(1,(c-a)//7), max(1,(d-b)//7)),
                    0, 0, 360, cv2.GC_FGD, thickness=-1)
    if np.count_nonzero(mask == cv2.GC_BGD) < 36:
        return box

    background, foreground = (np.zeros((1, 65), dtype=np.float64) for _ in range(2))
    try:
        cv2.grabCut(frame, mask, None, background, foreground, 2, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        return box
    visible = ((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD)).astype(np.uint8)
    count, components, stats, _ = cv2.connectedComponentsWithStats(visible)
    if count <= 1:
        return box
    largest = 1 + int(np.argmax(stats[1:,cv2.CC_STAT_AREA]))
    area = stats[largest,cv2.CC_STAT_AREA]
    if area < .24 * (c-a) * (d-b) or area < .85 * np.count_nonzero(visible):
        return box

    ys, xs = np.where(components == largest)
    x_low, x_high = np.quantile(xs, (.003, .997))
    y_low, y_high = np.quantile(ys, (.003, .997))
    pad_x, pad_y = max(1, box_width * .01), max(1, box_height * .01)
    candidate = [max(0, left + x_low / scale_x - pad_x), max(0, top + y_low / scale_y - pad_y),
                 min(image_width, left + (x_high+1) / scale_x + pad_x),
                 min(image_height, top + (y_high+1) / scale_y + pad_y)]

    # Bound movement on each edge and keep stable edges of clipped fruit.
    for index, (old, new, side) in enumerate(zip((x1,y1,x2,y2), candidate, (box_width,box_height)*2)):
        limit = image_width if index % 2 == 0 else image_height
        if (index < 2 and old < 2) or (index >= 2 and limit - old < 2):
            candidate[index] = 0 if index < 2 else limit
        elif abs(new - old) > side * .16:
            return box
    new_width, new_height = candidate[2] - candidate[0], candidate[3] - candidate[1]
    if new_width * new_height < .73 * box_width * box_height:
        return box
    return {**box, 'xyxy': [round(float(value), 2) for value in candidate]}
