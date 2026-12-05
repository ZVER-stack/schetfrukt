# Данные для дообучения СчётФрукт

[Скачать комплект с GitHub Releases](https://github.com/ZVER-stack/schetfrukt/releases/tag/v0.3.2-finetuning-data). Контрольные суммы архивов опубликованы в `SHA256SUMS.txt`.

| Архив | Состав | Применение |
| --- | --- | --- |
| `schetfrukt-finetune-reviewed-yolo.zip` | 147 фото, 239 проверенных рамок и 11 кадров с пустыми метками | Дополнение к обучающей выборке |
| `pear640-yolo-ready.zip` | 702 садовых фото груш: 556 `train`, 146 `val` | Готовая разметка YOLO, класс `2 pear` |
| `schetfrukt-kaggle-baseline-yolo-voc.zip` | 240 обучающих и 60 тестовых фото, YOLO и исходный Pascal VOC | Воспроизведение исходной базы Kaggle |
| `schetfrukt-roboflow-review.zip` | 532 публичных фото с разметкой и 32 записи команды без исходных изображений | Передача выгрузок Roboflow |

## Собственные фотографии команды

[Фото1: 295 собственных фотографий команды и два экспорта разметки](../datasets/team-photos-v1/README.md). [Скачать фотографии с GitHub Releases](https://github.com/ZVER-stack/schetfrukt/releases/tag/v0.3.3-team-photos). Это собственная съёмка для хакатона, отдельно от публичных источников. В экспорте 620 рамок и 51 отрицательная запись. Перед обучением необходимо установить соответствие исходных имён JPG и хешевых имён в экспорте, учесть EXIF и переназначить номера классов.

## Подключить проверенную подборку

Первый архив содержит 103 ранее отобранных кадра Fruit Detection Dataset и 44 вручную размеченных публичных фото. Внутри папки `images/train/` и `labels/train/` с одинаковыми подпапками `kaggle-tyagi/` и `manual/`. Номера классов: `0 apple`, `1 banana`, `2 pear`, `3 orange`. Каждый различимый плод размечен отдельно.

Распакуйте архив рядом с существующим датасетом. Добавьте новую папку `images/train` в `train` вашего YAML и сохраните путь к уже выделенному `val`. Пример для каталога `D:/SchetFrukt` с распакованным `fruit-data-r3.zip` и собственной проверочной выборкой:

```yaml
path: D:/SchetFrukt
train:
  - fruit-data-r3/images/train
  - schetfrukt-finetune-reviewed-yolo/images/train
  - pear640-yolo-ready/images/train
val: data/own/images/val
names:
  0: apple
  1: banana
  2: pear
  3: orange
```

[Команды дообучения и конкурсной проверки](continue-training.md). Публичные кадры дополняют собственную конкурсную выборку. Если пара снимков одной сцены оказалась по разные стороны вашего train/val, оставьте серию целиком в одном разделе.

## Остальные архивы

**Pear640.** Распакуйте ZIP в папку `pear640-yolo-ready/`. В архиве сохранено исходное разбиение подготовленной версии. Груша уже имеет номер `2`. Для дополнительного обучения используется `images/train`. `images/val` — отдельная садовая проверка, она не заменяет общую проверочную выборку проекта. [Источник и лицензия CC BY 4.0](https://www.kaggle.com/datasets/projectlzp201910094/pear640).

**Исходный Kaggle.** Вложены исходные XML и метки YOLO. Конвертация учитывает фактические размеры изображений, даже когда в XML указаны нули. Исходные 60 тестовых кадров лежат отдельно в `images/test`. В разметке этого источника нет груш. Эти кадры уже использовали в ранних экспериментах СчётФрукт.

**Roboflow.** В `public-review/` лежат снимки, метки и JSONL с полями исходной выгрузки. В `team-export/` лежит JSONL для 32 записей, где `photo_N` соответствует префиксу имени исходного снимка. Для этих записей понадобятся оригиналы фотографий.

Авторы, источники и лицензии указаны в манифестах и папках `sources/`. У части садовых снимков апельсинов лицензия CC BY-NC 3.0. Условия исходных наборов применяются к соответствующим фотографиям.

## Ранее опубликованные данные

| Набор | Где лежит | Что внутри |
| --- | --- | --- |
| Данные эксперимента V3 | [Скачать fruit-data-r3.zip](https://github.com/ZVER-stack/schetfrukt/releases/download/v0.3.1-lookalikes/fruit-data-r3.zip) | Обучающая выборка и материалы эксперимента с похожими фруктами |
| Вырезки для классификатора V3 | [Скачать refiner-crops-v1.zip](https://github.com/ZVER-stack/schetfrukt/releases/download/v0.3.1-lookalikes/refiner-crops-v1.zip) | Отдельный набор вырезок для классификатора |
| Сцены эксперимента V2 | [Скачать fruit-data-v2.zip](https://github.com/ZVER-stack/schetfrukt/releases/download/v0.3.0-real-scenes/fruit-data-v2.zip) | Публичные сцены, данные оценки и манифесты |
| Ручные исправления V2 | [Скачать human-cvat-corrections.zip](https://github.com/ZVER-stack/schetfrukt/releases/download/v0.3.0-real-scenes/human-cvat-corrections.zip) | Исправления разметки в CVAT для воспроизведения эксперимента |
| Садовые фото | [Скачать orchard-data.zip](https://github.com/ZVER-stack/schetfrukt/releases/download/v0.3.0-data/orchard-data.zip) | Молодые плоды яблок и груш, зелёные апельсины |
| Исходная обучающая сборка | [Скачать fruit-data.zip](https://github.com/ZVER-stack/schetfrukt/releases/download/v0.2.0-work/fruit-data.zip) | Снимки и манифесты ранних запусков |

Отчёты и команды по версиям: [V3](lookalikes-v3.md) и [V2](continue-training.md). Сведения о происхождении садовых снимков собраны в [манифесте](orchard.csv) и [описании источников](orchard-sources.md).
