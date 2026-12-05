from __future__ import annotations

import hashlib
import io
import json
import math
import os
import threading
from dataclasses import dataclass, replace
from pathlib import Path
from time import perf_counter

from PIL import Image, ImageOps, UnidentifiedImageError

CLASSES = ('apple', 'banana', 'pear', 'orange')
EXTENSIONS = {'.jpg', '.jpeg', '.png'}
MAX_BYTES = 16 * 1024 * 1024
MAX_PIXELS = 36_000_000
ROOT = Path(__file__).resolve().parent
RUNTIME_DIR = Path(os.environ.setdefault('YOLO_CONFIG_DIR', str(ROOT / '.runtime')))
os.environ.setdefault('MPLCONFIGDIR', str(RUNTIME_DIR / 'matplotlib'))
os.environ.setdefault('YOLO_OFFLINE', 'true')
os.environ.setdefault('YOLO_AUTOINSTALL', 'false')


@dataclass(frozen=True)
class Settings:
    confidence: float = 0.25
    score_floor: float = 0.001
    nms_iou: float = 0.6
    image_size: int = 640
    max_det: int = 100
    augment: bool = False
    tile_size: int = 0
    tile_overlap: float = 0.35
    merge_iou: float = 0.5
    merge_ios: float = 0.85
    refiner: bool = False
    refiner_sha256: str | None = None
    refiner_reject: float = 0.8
    refiner_relabel: float = 0.85
    refiner_margin: float = 0.15
    refiner_fusion: bool = False
    refiner_min_score: float = 0.03
    refiner_classes: tuple[str, ...] = CLASSES
    scene_router_sha256: str | None = None
    orchard_weights_sha256: str | None = None
    scene_router_threshold: float = .8
    orchard_image_size: int = 768
    orchard_refiner_sha256: str | None = None
    orchard_refiner_reject: float = .9
    orchard_refiner_relabel: float = 1.
    orchard_refiner_classes: tuple[str, ...] = ('apple',)
    class_score_offsets: tuple[float, ...] = (0.,0.,0.,0.)
    tight_boxes: bool = False
    recovery_weights_sha256: str | None = None
    recovery_refiner_sha256: str | None = None
    recovery_image_size: int = 1280
    recovery_raw_minimum: float = .6
    recovery_crop_minimum: float = .6
    recovery_margin: float = .15
    recovery_dark_pass: bool = False
    banana_recheck: bool = False
    focus_recheck: bool = False

    def __post_init__(self):
        if (self.banana_recheck or self.focus_recheck) and not self.refiner:
            raise ValueError('Для повторной проверки нужна уточняющая модель.')
        if self.recovery_weights_sha256 and (self.banana_recheck or self.focus_recheck):
            raise ValueError('Выберите один режим дополнительной проверки объектов.')
        if not 0 < self.score_floor <= self.confidence <= 1:
            raise ValueError('Некорректный порог уверенности.')
        if not 0 < self.nms_iou <= 1 or self.max_det != 100:
            raise ValueError('Некорректные параметры NMS или max_det.')
        if self.image_size < 320 or self.image_size % 32:
            raise ValueError('image_size должен быть не меньше 320 и кратен 32.')
        if self.tile_size < 0 or not 0 <= self.tile_overlap < .8 or not 0 < self.merge_iou <= 1 or not 0 < self.merge_ios <= 1:
            raise ValueError('Некорректные параметры обработки фрагментов.')
        if not all(0 <= value <= 1 for value in (self.refiner_reject,self.refiner_relabel,self.refiner_margin,self.refiner_min_score)):
            raise ValueError('Некорректные параметры уточнения классов.')
        if not self.refiner_classes or not set(self.refiner_classes)<=set(CLASSES) or len(set(self.refiner_classes))!=len(self.refiner_classes):
            raise ValueError('Некорректные классы уточняющей модели.')
        if not 0 < self.scene_router_threshold < 1 or self.orchard_image_size < 320 or self.orchard_image_size % 32:
            raise ValueError('Некорректные параметры выбора модели сцены.')
        if bool(self.scene_router_sha256) != bool(self.orchard_weights_sha256) or (self.scene_router_sha256 and not self.refiner):
            raise ValueError('Для выбора модели нужны хеши обоих компонентов и уточняющая модель.')
        if not 0 <= self.orchard_refiner_reject <= 1 or not 0 <= self.orchard_refiner_relabel <= 1 or not self.orchard_refiner_classes or not set(self.orchard_refiner_classes)<=set(CLASSES):
            raise ValueError('Некорректные параметры уточнения садовой модели.')
        if len(self.class_score_offsets)!=4 or not all(math.isfinite(x) and abs(x)<=5 for x in self.class_score_offsets):
            raise ValueError('Некорректная калибровка оценок классов.')
        if self.recovery_weights_sha256 and not self.refiner:
            raise ValueError('Дополнительной модели требуется проверка классов по фрагментам.')
        if bool(self.recovery_weights_sha256) != bool(self.recovery_refiner_sha256):
            raise ValueError('Укажите хеши обоих компонентов дополнительной модели.')
        if self.recovery_image_size < 320 or self.recovery_image_size % 32 or not all(0 <= x <= 1 for x in (self.recovery_raw_minimum, self.recovery_crop_minimum, self.recovery_margin)):
            raise ValueError('Некорректные параметры дополнительной модели.')


def sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def calibrate_score(value,offset):
    # Monotone operating-point calibration, not a posterior-probability claim.
    if offset==0 or value<=0 or value>=1:return value
    return 1/(1+math.exp(-(math.log(value/(1-value))+offset)))


def config(path):
    data = json.loads(Path(path).read_text(encoding='utf-8-sig'))
    return Settings(**data['settings']), data.get('weights_sha256'), data.get('vocabulary', 'four')


def decode_photo(raw):
    if not raw or len(raw) > MAX_BYTES:
        raise ValueError('Размер фото должен быть от 1 байта до 16 МБ.')
    try:
        with Image.open(io.BytesIO(raw)) as original:
            if original.format not in {'JPEG', 'PNG'} or getattr(original, 'is_animated', False):
                raise ValueError('Нужна фотография JPEG или PNG.')
            if original.width * original.height > MAX_PIXELS:
                raise ValueError('Фото должно быть до 36 мегапикселей.')
            photo = ImageOps.exif_transpose(original)
            if 'A' in photo.getbands() or 'transparency' in photo.info:
                rgba = photo.convert('RGBA')
                white = Image.new('RGB', photo.size, 'white')
                white.paste(rgba, mask=rgba.getchannel('A'))
                return white
            return photo.convert('RGB')
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError('Не удалось прочитать фотографию JPEG или PNG.') from exc


def photo_bytes(photo):
    image = io.BytesIO()
    photo.save(image, 'JPEG', quality=91)
    return image.getvalue()


def counts(boxes):
    totals = dict.fromkeys(CLASSES, 0)
    for box in boxes:
        totals[box['class']] += 1
    return totals


class Detector:
    def __init__(self, path, settings, expected_hash=None, device='cpu', vocabulary='four'):
        path = Path(path)
        if not path.is_file():
            raise ValueError(f'Веса не найдены: {path}. См. README.md.')
        self.weights_hash = sha256(path)
        if expected_hash and self.weights_hash != expected_hash:
            raise ValueError('Хеш весов расходится со значением в конфигурации.')
        RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
        from ultralytics import YOLO

        self.model = YOLO(str(path), task='detect')
        names = {index: name.casefold().removesuffix(' (fruit)') for index, name in self.model.names.items()}
        if vocabulary == 'open-images':
            self.classes = {index: name for index, name in names.items() if name in CLASSES}
            if set(self.classes.values()) != set(CLASSES):
                raise ValueError('В стартовых весах Open Images должны быть все четыре класса.')
        elif tuple(names.values()) != CLASSES:
            raise ValueError(f'Ожидаются четыре класса весов в порядке {CLASSES}.')
        else:
            self.classes = names
        self.name = path.name
        self.settings = settings
        self.device = device
        self.lock = threading.Lock()
        self.refiner = None
        if settings.refiner:
            refiner_path=path.parent/'crop-refiner.pt'
            if not refiner_path.is_file():raise ValueError('Не найдены локальные веса уточнения классов crop-refiner.pt.')
            if settings.refiner_sha256 and sha256(refiner_path)!=settings.refiner_sha256:raise ValueError('Хеш уточняющей модели не совпадает с конфигурацией.')
            from crop_refiner import CropRefiner
            self.refiner=CropRefiner(refiner_path)
        self.scene_router = None
        self.orchard_detector = None
        if settings.scene_router_sha256:
            router_path=path.parent/'scene-router.pt'
            if not router_path.is_file() or sha256(router_path)!=settings.scene_router_sha256:
                raise ValueError('Хеш модели выбора сцены не совпадает с конфигурацией.')
            from scene_router import SceneRouter
            self.scene_router=SceneRouter(router_path,self.refiner,sha256(path.parent/'crop-refiner.pt'))
            expert_settings=replace(settings,scene_router_sha256=None,orchard_weights_sha256=None,image_size=settings.orchard_image_size,tight_boxes=False,recovery_weights_sha256=None,recovery_refiner_sha256=None,banana_recheck=False,focus_recheck=False,
                refiner_sha256=settings.orchard_refiner_sha256 or settings.refiner_sha256,
                refiner_reject=settings.orchard_refiner_reject,refiner_relabel=settings.orchard_refiner_relabel,refiner_classes=settings.orchard_refiner_classes,class_score_offsets=(0.,0.,0.,0.))
            self.orchard_detector=Detector(path.parent/'orchard/public-fruit.pt',expert_settings,settings.orchard_weights_sha256,device,vocabulary)
        self.recovery = None
        if settings.recovery_weights_sha256:
            recovery_path = path.parent / 'recovery-fruit.pt'
            if not recovery_path.is_file() or sha256(recovery_path) != settings.recovery_weights_sha256:
                raise ValueError('Хеш дополнительной модели не совпадает с конфигурацией.')
            recovery_refiner_path = path.parent / 'recovery-refiner.pt'
            if not recovery_refiner_path.is_file() or sha256(recovery_refiner_path) != settings.recovery_refiner_sha256:
                raise ValueError('Хеш дополнительного классификатора не совпадает с конфигурацией.')
            from fruit_recovery import FruitRecovery
            self.recovery = FruitRecovery(recovery_path, recovery_refiner_path)

    def predict(self, photo, *, full_scores=False):
        options = self.settings
        with self.lock:
            start = perf_counter()
            if options.scene_router_sha256 and self.scene_router.probability(photo)>=options.scene_router_threshold:
                boxes,_=self.orchard_detector.predict(photo,full_scores=full_scores)
                return boxes,round((perf_counter()-start)*1000,1)
            result = self.model.predict(
                source=photo, conf=options.score_floor, iou=options.nms_iou,
                imgsz=options.image_size, max_det=options.max_det, device=self.device,
                verbose=False, agnostic_nms=False, augment=options.augment,
            )[0]
            rows = result.boxes.data.cpu().tolist()
            combined = [
                {'class': self.classes[int(class_id)], 'confidence': score, 'xyxy': [x1, y1, x2, y2], '_view': 0}
                for x1,y1,x2,y2,score,class_id in rows
                if int(class_id) in self.classes and x2>x1 and y2>y1
            ]
            if options.tile_size:
                from detection_views import regions,map_box,merge
                for view_id,region in enumerate(regions(photo.width,photo.height,options.tile_size,options.tile_overlap),1):
                    result=self.model.predict(source=photo.crop(region),conf=options.score_floor,iou=options.nms_iou,
                        imgsz=options.image_size,max_det=options.max_det,device=self.device,verbose=False,
                        agnostic_nms=False,augment=False)[0]
                    for x1,y1,x2,y2,score,class_id in result.boxes.data.cpu().tolist():
                        if int(class_id) not in self.classes:continue
                        mapped=map_box([x1,y1,x2,y2],region,photo.width,photo.height)
                        if mapped and mapped[2]>mapped[0] and mapped[3]>mapped[1]:
                            combined.append({'class':self.classes[int(class_id)],'confidence':score,'xyxy':mapped,'_view':view_id})
                combined=merge(combined,options.merge_iou,options.merge_ios,options.max_det)
            recheck = options.banana_recheck and not full_scores
            if self.refiner:
                from crop_refiner import refine
                from detection_views import merge
                # The crop classifier only processes eligible proposals. Small or
                # low-score detector boxes remain available for other confidence
                # settings and AP evaluation, rather than disappearing silently.
                minimum={cl:options.refiner_min_score if full_scores or options.refiner_fusion else max(options.refiner_min_score,calibrate_score(options.confidence,-offset)) for cl,offset in zip(CLASSES,options.class_score_offsets)}
                eligible=lambda box: box['class'] in options.refiner_classes and box['confidence']>=minimum[box['class']] and box['xyxy'][2]-box['xyxy'][0]>=8 and box['xyxy'][3]-box['xyxy'][1]>=8
                candidates=[{**box,'_original_class':box['class']} for box in combined if eligible(box)]
                untouched=[box for box in combined if not eligible(box)]
                probabilities=self.refiner.probabilities(photo,candidates) if candidates else []
                if recheck:
                    from banana_recheck import is_large_background
                    pairs = [(box, scores) for box, scores in zip(candidates, probabilities)
                             if not is_large_background(photo, box, scores)]
                    candidates = [box for box, _ in pairs]
                    probabilities = [scores for _, scores in pairs]
                refined=refine(candidates,probabilities,options.refiner_reject,options.refiner_relabel,options.refiner_margin,options.refiner_fusion)
                relabeled=any(box['class']!=box['_original_class'] for box in refined)
                recovered = []
                if recheck:
                    from banana_recheck import recover_bananas
                    proposals = untouched + refined
                    recovered = recover_bananas(self, photo, proposals)
                combined=untouched+refined+recovered
                combined=[{k:v for k,v in box.items() if not k.startswith('_')} for box in combined]
                if relabeled:
                    combined=merge(combined,max(.85,options.merge_iou),max(.98,options.merge_ios),options.max_det)
            offsets=dict(zip(CLASSES,options.class_score_offsets))
            combined=[{**box,'confidence':calibrate_score(box['confidence'],offsets[box['class']])} for box in combined]
            threshold = options.score_floor if full_scores else options.confidence
            boxes = [{k:v for k,v in box.items() if not k.startswith('_')} for box in combined if box['confidence'] >= threshold]
            if options.focus_recheck and not full_scores:
                from focused_fruit import recheck_group
                boxes = recheck_group(self, photo, boxes)
            elapsed = round((perf_counter() - start) * 1000, 1)
        verify_recovery = False
        if options.recovery_weights_sha256:
            low_scores = [box for box in boxes if box['confidence'] < options.confidence]
            active = [box for box in boxes if box['confidence'] >= options.confidence]
            with self.lock:
                boxes, verify_recovery = self.recovery.predict(photo, active, image_size=options.recovery_image_size,
                    raw_minimum=options.recovery_raw_minimum, crop_minimum=options.recovery_crop_minimum,
                    margin=options.recovery_margin, device=self.device, max_det=options.max_det,
                    dark_pass=options.recovery_dark_pass)
            if full_scores:
                from detection_views import overlap
                boxes += [box for box in low_scores if not any((lambda pair: pair[0] >= .5 or pair[1] >= .85)(overlap(box, kept)) for kept in boxes)]
            boxes = [box for box in boxes if box['confidence'] >= threshold]
            elapsed = round((perf_counter() - start) * 1000, 1)
        if options.tight_boxes and not full_scores:
            from tight_fruit_boxes import tighten_boxes
            boxes = tighten_boxes(photo, boxes, refine_colour=options.focus_recheck)
            elapsed = round((perf_counter() - start) * 1000, 1)
        if options.recovery_weights_sha256:
            from fruit_recovery import verify_existing
            if verify_recovery:
                with self.lock:
                    boxes = verify_existing(photo, boxes, self.recovery.refiner.probabilities(photo, boxes) if boxes else [])
            boxes = [box for box in boxes if box['confidence'] >= threshold]
            boxes = sorted(boxes, key=lambda box: -box['confidence'])[:options.max_det]
            elapsed = round((perf_counter() - start) * 1000, 1)
        return boxes, elapsed
