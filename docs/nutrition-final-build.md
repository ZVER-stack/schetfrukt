# Запуск СчётФрукта на Windows

Скачайте [SchetFrukt-Final-Windows.zip из выпуска v0.4.1](https://github.com/ZVER-stack/schetfrukt/releases/tag/v0.4.1), распакуйте целиком в отдельную папку и запустите start-preview.cmd. Сайт откроется на [127.0.0.1:8002](http://127.0.0.1:8002). Для первой установки нужны интернет и Python 3.12 x64 либо uv. Если порт занят, закройте другую копию или запустите start.cmd --port 8010.

Загрузите JPG или PNG. Детектор считает яблоки, бананы, груши и апельсины. Для расчёта КБЖУ введите массу съедобной части каждого вида в граммах. Нажмите «Рассчитать» и «Сохранить». Расчёт доступен в истории и экспорте CSV/JSON. [Формула и источники](nutrition.md).

Чтобы перенести историю, закройте обе копии приложения, сделайте резервную копию SQLite и перенесите state/scenes.sqlite3 в папку state новой сборки. Откройте сохранённую сцену и нажмите «Распознать заново», чтобы получить уточнённые рамки.

## Состав и сборка

Исходный пакет [v0.3.10-nutrition](https://github.com/ZVER-stack/schetfrukt/releases/tag/v0.3.10-nutrition) содержит V5, классификатор сцен и детектор апельсинов из Colab. Финальная сборка включает уточнение рамок для обычных фото и шапку без номера версии. Хеши всех пяти файлов весов записаны в BUILD.json.

Для повторной сборки скачайте SchetFrukt-Colab-Orange-Nutrition-Windows.zip из v0.3.10-nutrition и запустите следующую команду из корня репозитория.

```powershell
python tools/build_final_schetfrukt.py --base-archive SchetFrukt-Colab-Orange-Nutrition-Windows.zip --output SchetFrukt-Final-Windows.zip
```
