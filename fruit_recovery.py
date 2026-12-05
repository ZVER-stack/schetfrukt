"""Conservative proposals from the own-photo detector, checked by the crop head."""
from detection_views import overlap

CLASSES = ('apple', 'banana', 'pear', 'orange')


def reconcile(existing, proposals, probabilities, *, minimum=.55, margin=.15, max_det=100):
    result = [dict(box) for box in existing]
    for candidate, probs in sorted(zip(proposals, probabilities), key=lambda row: -row[0]['confidence']):
        order = sorted(range(len(probs)), key=lambda index: -probs[index])
        best, runner = order[:2]
        if best >= 4 or probs[best] < minimum or probs[best] - probs[runner] < margin or sum(probs[4:]) > .25:
            continue
        if candidate['confidence'] < .55 and (probs[best] < .85 or candidate['class'] != CLASSES[best]):
            continue
        item = {**candidate, 'class': CLASSES[best], 'confidence': min(candidate['confidence'], probs[best])}
        matches = [(index, overlap(item, box)) for index, box in enumerate(result)]
        matches = [(index, iou + ios * .01) for index, (iou, ios) in matches if iou >= .5 or ios >= .85]
        if matches:
            index = max(matches, key=lambda row: row[1])[0]
            old = result[index]
            # Only correct a weak conflicting class with two strong independent scores.
            if old['class'] != item['class'] and old['confidence'] < .6 and candidate['confidence'] >= .7 and probs[best] >= .8 and item['confidence'] >= old['confidence'] + .15:
                result[index] = {**old, 'class': item['class'], 'confidence': item['confidence']}
        elif len(result) < max_det:
            result.append(item)
    return result


class FruitRecovery:
    def __init__(self, path, refiner_path):
        from ultralytics import YOLO
        from crop_refiner import CropRefiner
        self.refiner = CropRefiner(refiner_path)
        self.model = YOLO(str(path), task='detect')
        if tuple(self.model.names.values()) != CLASSES:
            raise ValueError('Некорректные классы дополнительной модели.')

    def predict(self, photo, existing, *, image_size=1280, raw_minimum=.6,
                crop_minimum=.6, margin=.15, device='cpu', max_det=100, dark_pass=False):
        refiner = self.refiner
        rows = self.model.predict(photo, imgsz=image_size, conf=raw_minimum, iou=.6,
                                  max_det=max_det, device=device, verbose=False)[0].boxes.data.cpu().tolist()
        proposals = [{'class': self.model.names[int(c)], 'confidence': score,
                      'xyxy': [x1, y1, x2, y2]} for x1, y1, x2, y2, score, c in rows
                     if x2 - x1 >= 8 and y2 - y1 >= 8]
        probabilities = refiner.probabilities(photo, proposals) if proposals else []
        from PIL import ImageEnhance, ImageStat
        luminance = ImageStat.Stat(photo.resize((64,64)).convert('L')).mean[0]
        anchors = []
        for candidate, probs in zip(proposals, probabilities):
            name = candidate['class']
            if candidate['confidence'] >= .8 and probs[CLASSES.index(name)] >= .8 and any(
                box['class'] == name and (lambda pair: pair[0] >= .5 or pair[1] >= .85)(overlap(candidate, box)) for box in existing):
                anchors.append(name)
        verify = len(anchors) >= 2 and (len(set(anchors)) >= 2 or luminance < 85)
        if verify:
            existing = verify_existing(photo, existing, refiner.probabilities(photo, existing) if existing else [])
        result = reconcile(existing, proposals, probabilities, minimum=crop_minimum,
                           margin=margin, max_det=max_det)
        if dark_pass:
            if luminance < 85:
                bright = ImageEnhance.Brightness(photo).enhance(1.8)
                rows = self.model.predict(bright, imgsz=640, conf=.55, iou=.6,
                    max_det=max_det, device=device, verbose=False)[0].boxes.data.cpu().tolist()
                proposals = [{'class': self.model.names[int(c)], 'confidence': score,
                    'xyxy': [x1,y1,x2,y2]} for x1,y1,x2,y2,score,c in rows if x2-x1>=8 and y2-y1>=8]
                probabilities = refiner.probabilities(bright, proposals) if proposals else []
                result = reconcile(result, proposals, probabilities, minimum=max(.8,crop_minimum),
                                   margin=max(.25,margin), max_det=max_det)
        return result, verify


def verify_existing(photo, boxes, probabilities):
    """Reject confirmed lookalikes; only revisit a clearly clipped ambiguous class."""
    result = []
    for box, probs in zip(boxes, probabilities):
        order = sorted(range(len(probs)), key=lambda index: -probs[index])
        best, runner = order[:2]
        unknown = sum(probs[4:])
        support = probs[CLASSES.index(box['class'])]
        if unknown >= .9 and unknown - max(probs[:4]) >= .15:
            continue
        if support < .1 and max(probs[:4]) < .4 and unknown > .25:
            continue
        if box['confidence'] < .6 and max(probs[:4]) < .5 and unknown > .2:
            continue
        x1,y1,x2,y2 = box['xyxy']
        clipped = x1 <= 2 or y1 <= 2 or photo.width-x2 <= 2 or photo.height-y2 <= 2
        if clipped and best < 4 and probs[best] >= .5 and probs[best]-probs[runner] >= .3 and unknown < .35:
            box = {**box, 'class':CLASSES[best], 'confidence':min(box['confidence'],probs[best])}
        result.append(box)
    return result
