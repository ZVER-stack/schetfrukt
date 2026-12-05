"""Check a compact group of detections again at a closer scale."""
import cv2
import numpy as np
from PIL import Image

from detection_views import map_box, overlap


def focus_region(photo, boxes):
    width, height = photo.size
    anchors = [b['xyxy'] for b in boxes
               if .015 * width * height <= box_area(b) <= .28 * width * height
               and not shallow_edge_box(photo, b)
               and min(b['xyxy'][2] - b['xyxy'][0], b['xyxy'][3] - b['xyxy'][1])
               >= .12 * min(width, height)]
    if not anchors:
        return None
    x1 = min(b[0] for b in anchors)
    y1 = min(b[1] for b in anchors)
    x2 = max(b[2] for b in anchors)
    y2 = max(b[3] for b in anchors)
    short_side = min(width, height)
    view_width = min(width, round(max(short_side * .90, (x2 - x1) * 1.36)))
    view_height = min(height, round(max(short_side * .90, (y2 - y1) * 1.54)))
    if view_width * view_height > .76 * width * height:
        return None
    left = max(0, min(width - view_width, round((x1 + x2 - view_width) / 2)))
    top = max(0, min(height - view_height, round((y1 + y2 - view_height) / 2)))
    return left, top, left + view_width, top + view_height


def shallow_edge_box(photo, box):
    x1, y1, x2, y2 = box['xyxy']
    width, height = x2 - x1, y2 - y1
    return (height < .40 * width and (y1 < 2 or y2 > photo.height - 2)
            or width < .40 * height and (x1 < 2 or x2 > photo.width - 2))


def box_area(box):
    x1, y1, x2, y2 = box['xyxy']
    return (x2 - x1) * (y2 - y1)


def checked_boxes(detector, photo, region, *, rotate):
    settings = detector.settings
    crop = photo.crop(region)
    view = crop.transpose(Image.Transpose.ROTATE_90) if rotate else crop
    result = detector.model.predict(view, conf=max(settings.score_floor, .40),
                                    iou=settings.nms_iou, imgsz=settings.image_size, max_det=settings.max_det,
                                    device=detector.device, verbose=False, augment=False)[0]
    boxes = []
    for x1, y1, x2, y2, score, class_id in result.boxes.data.cpu().tolist():
        label = detector.classes.get(int(class_id))
        if label not in ('banana', 'pear'):
            continue
        coords = [crop.width - y2, x1, crop.width - y1, x2] if rotate else [x1, y1, x2, y2]
        mapped = map_box(coords, region, *photo.size, edge_margin=4)
        if mapped:
            boxes.append({'class': label, 'confidence': score, 'xyxy': mapped})

    checked = []
    for box, scores in zip(boxes, detector.refiner.probabilities(photo, boxes)):
        index, threshold = (1, .85) if box['class'] == 'banana' else (2, .78)
        if scores[index] >= threshold:
            checked.append(box)
    return checked


def recheck_group(detector, photo, boxes):
    bananas = [box for box in boxes if box['class'] == 'banana']
    if not bananas or len(bananas) >= 3:
        return boxes
    region = focus_region(photo, boxes)
    if region is None:
        return boxes

    matches = {}
    added = []
    focused = checked_boxes(detector, photo, region, rotate=True)
    for candidate in focused:
        similarity, index = max(((overlap(candidate, b)[0], i) for i, b in enumerate(boxes)
                                 if b['class'] == candidate['class'] and i not in matches), default=(0, -1))
        if similarity >= .50:
            matches[index] = candidate
        else:
            added.append(candidate)

    accepted = []
    matched_bananas = [boxes[i] for i in matches if boxes[i]['class'] == 'banana']
    for candidate in added:
        label = candidate['class']
        minimum_score = .52 if label == 'banana' else .55
        if candidate['confidence'] < max(detector.settings.confidence, minimum_score):
            continue
        if not .014 * photo.width * photo.height <= box_area(candidate) <= .18 * photo.width * photo.height:
            continue
        if label == 'banana' and not matched_bananas:
            continue
        if any(overlap(candidate, b)[0] >= .40 for b in boxes + accepted):
            continue
        if label == 'pear' and any(overlap(candidate, b)[1] >= .75 for b in boxes + accepted):
            continue
        accepted.append(candidate)

    new_bananas = [b for b in accepted if b['class'] == 'banana']
    occluded_group = len(new_bananas) >= 2 and len(bananas) == 1
    updated = list(boxes)
    for index, alternative in matches.items():
        prior = boxes[index]
        if (not occluded_group and prior['class'] == 'banana' and prior['confidence'] < .55
                and alternative['confidence'] >= prior['confidence'] + .12):
            # A close-up can include an end that the full-frame model cut off.
            updated[index] = {**prior, 'xyxy': alternative['xyxy']}
    if occluded_group:
        upright = [b for b in checked_boxes(detector, photo, region, rotate=False) if b['class'] == 'banana']
        for candidate in new_bananas:
            complete_one_side(candidate, upright, matched_bananas)
            extend_behind_banana(photo, candidate, matched_bananas)
    return updated + accepted


def complete_one_side(candidate, upright, anchors):
    for box in upright:
        _, containment = overlap(candidate, box)
        ratio = box_area(box) / box_area(candidate)
        if (containment >= .83 and 1.15 <= ratio <= 1.75
                and all(overlap(box, anchor)[0] < .35 for anchor in anchors)):
            candidate['xyxy'] = box['xyxy']
            return


def extend_behind_banana(photo, candidate, anchors):
    for anchor in anchors:
        iou, containment = overlap(anchor, candidate)
        if .12 <= iou <= .36 and containment >= .86:
            join_visible_fragment(photo, candidate, anchor)
            return


def join_visible_fragment(photo, candidate, front):
    """Extend an occluded box to a nearby yellow fragment across the foreground banana."""
    x1, y1, x2, y2 = candidate['xyxy']
    a1, _, a2, _ = front['xyxy']
    flip = x1 + x2 < a1 + a2
    if flip:
        x1, x2, a1, a2 = photo.width - x2, photo.width - x1, photo.width - a2, photo.width - a1
    width = a2 - a1
    end = round(x1 - .20 * width)
    start = max(0, round(end - .48 * width))
    top, bottom = int(y1), min(photo.height, round(y2))
    if end - start < 12 or bottom - top < 12:
        return
    left, right = (photo.width - end, photo.width - start) if flip else (start, end)
    rgb = np.asarray(photo.crop((left, top, right, bottom)))
    if flip:
        rgb = np.ascontiguousarray(rgb[:, ::-1])
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    yellow = (lab[:, :, 2] >= 150) & (hsv[:, :, 0] >= 12) & (hsv[:, :, 0] <= 44) & (hsv[:, :, 2] >= 58)
    _, _, stats, _ = cv2.connectedComponentsWithStats(yellow.astype(np.uint8))
    for x, y, w, h, area in sorted(stats[1:], key=lambda row: -row[4]):
        if (area >= .12 * box_area(candidate) and x + w >= end - start - 4 and x >= 4
                and h <= .65 * (y2 - y1) and top + y >= y1 + .2 * (y2 - y1)):
            edge = start + int(x)
            candidate['xyxy'][2 if flip else 0] = photo.width - edge if flip else edge
            return
