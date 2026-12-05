"""Recheck a plausible, unresolved banana proposal in a rotated close-up."""
from PIL import Image

from detection_views import map_box, overlap


def is_large_background(photo, box, scores):
    """Reject weak, edge-spanning detections that the crop classifier calls background."""
    if box['confidence'] >= .65 or scores[-1] < .50 or max(scores[:4]) > .18:
        return False
    x1, y1, x2, y2 = box['xyxy']
    edges = sum((x1 <= 2, y1 <= 2, x2 >= photo.width - 2, y2 >= photo.height - 2))
    return edges >= 2 and (x2 - x1) * (y2 - y1) >= .20 * photo.width * photo.height


def same_box(first, second):
    iou, containment = overlap(first, second)
    return iou >= .50 or containment >= .78


def recover_bananas(detector, photo, proposals):
    options = detector.settings
    bananas = [box for box in proposals if box['class'] == 'banana']
    weak_floor = max(options.score_floor, .33 * options.confidence)
    confirmed = [box for box in bananas if box['confidence'] >= options.confidence]
    seeds = [box for box in bananas
             if weak_floor <= box['confidence'] < options.confidence
             and all(side >= 24 for side in (box['xyxy'][2] - box['xyxy'][0],
                                            box['xyxy'][3] - box['xyxy'][1]))
             and not any(same_box(box, known) for known in confirmed)]
    for seed, scores in zip(seeds, detector.refiner.probabilities(photo, seeds)):
        if scores[1] >= .78:
            return (split_proposal(detector, photo, seed, confirmed, padding=(.10, .25))
                    or split_proposal(detector, photo, seed, confirmed, padding=(.25, .18)))
    return []


def split_proposal(detector, photo, seed, confirmed, *, padding):
    options = detector.settings
    x1, y1, x2, y2 = seed['xyxy']
    dx, dy = (x2 - x1) * padding[0], (y2 - y1) * padding[1]
    region = (max(0, int(x1 - dx)), max(0, int(y1 - dy)),
              min(photo.width, round(x2 + dx)), min(photo.height, round(y2 + dy)))
    crop = photo.crop(region)
    rotated = crop.transpose(Image.Transpose.ROTATE_270)
    floor = max(options.score_floor, .65 * options.confidence)
    result = detector.model.predict(rotated, conf=floor, iou=options.nms_iou,
                                    imgsz=options.image_size, max_det=options.max_det,
                                    device=detector.device, verbose=False, augment=False)[0]
    candidates = []
    for x1, y1, x2, y2, score, class_id in result.boxes.data.cpu().tolist():
        if detector.classes.get(int(class_id)) != 'banana':
            continue
        coords = map_box([y1, crop.height - x2, y2, crop.height - x1], region,
                         photo.width, photo.height, edge_margin=5)
        if coords is None:
            continue
        candidate = {'class': 'banana', 'confidence': score, 'xyxy': coords}
        if overlap(seed, candidate)[1] >= .75 and not any(same_box(candidate, b) for b in confirmed):
            candidates.append(candidate)

    recovered = []
    for box, scores in zip(candidates, detector.refiner.probabilities(photo, candidates)):
        if scores[1] < .85 or any(same_box(box, known) for known in recovered):
            continue
        confidence = .70 * box['confidence'] + .30 * scores[1]
        if confidence >= options.confidence:
            recovered.append({**box, 'confidence': confidence})
    # Agree on a split only when both proposed instances have separate support.
    return recovered if len(recovered) == 2 else []
