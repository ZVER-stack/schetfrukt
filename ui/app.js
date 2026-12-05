'use strict';

const classes = {
  apple: ['Яблоко', '#f9919d'],
  banana: ['Банан', '#f6d66b'],
  pear: ['Груша', '#a8dd79'],
  orange: ['Апельсин', '#ffb578'],
};
const elements = Object.fromEntries([...document.querySelectorAll('[id]')].map(element => [element.id, element]));
const tally = Object.entries(classes).map(([name, [label, color]]) => {
  const row = document.createElement('li');
  const dot = document.createElement('span');
  dot.className = 'dot';
  dot.style.setProperty('--box-color', color);
  dot.setAttribute('aria-hidden', 'true');
  const number = document.createElement('strong');
  row.append(dot, label, number);
  elements.counts.append(row);
  return [name, number];
});

let current = null;
let history = [];
let busy = false;
let showBoxes = true;
let activeModelHash = null;
let activeModelSignature = null;
let nutrition = null;

function status(message, error = false) {
  elements.status.hidden = !message;
  elements.status.textContent = message;
  elements.status.classList.toggle('error', error);
}

function localDate(value) {
  return new Date(value).toLocaleString('ru-RU', {dateStyle: 'medium', timeStyle: 'short'});
}

function percent(value) {
  return value.toLocaleString('ru-RU', {style: 'percent', maximumFractionDigits: 1});
}

async function request(path, options) {
  const response = await fetch(path, options);
  const result = await response.json();
  if (!response.ok) throw new Error(result.error);
  return result;
}

function setControls() {
  elements.choose.disabled = busy;
  elements.replace.disabled = busy;
  elements.reanalyze.disabled = busy || !current;
  elements.save.disabled = busy || !current || Boolean(current.saved_at);
  elements.save.textContent = current?.saved_at ? 'Сохранено' : 'Сохранить';
  elements['export-one'].disabled = busy || !current?.saved_at || Boolean(nutrition?.dirty);
  elements['export-all'].disabled = busy || !history.length || Boolean(nutrition?.dirty);
  nutrition?.setBusy(busy);
  for (const button of elements['history-list'].querySelectorAll('button')) button.disabled = busy;
}

function addBox(box, photo) {
  const [x1, y1, x2, y2] = box.xyxy;
  const [label, color] = classes[box.class];
  const rectangle = document.createElement('div');
  rectangle.className = y1 / photo.height < .07 ? 'box edge' : 'box';
  rectangle.style.setProperty('--box-color', color);
  rectangle.style.left = `${x1 / photo.width * 100}%`;
  rectangle.style.top = `${y1 / photo.height * 100}%`;
  rectangle.style.width = `${(x2 - x1) / photo.width * 100}%`;
  rectangle.style.height = `${(y2 - y1) / photo.height * 100}%`;
  const caption = document.createElement('span');
  caption.className = 'box-label';
  caption.textContent = `${label} ${percent(box.confidence)}`;
  if (x1 / photo.width > .78) { caption.style.left = 'auto'; caption.style.right = '-2px'; }
  rectangle.append(caption);
  elements.boxes.append(rectangle);
  const entry = document.createElement('li');
  entry.textContent = caption.textContent;
  elements.objects.append(entry);
}

function draw(record) {
  current = record;
  nutrition?.draw(record);
  for (const [name, number] of tally) number.textContent = record?.counts[name] ?? '—';
  elements.total.textContent = record?.boxes.length ?? '—';
  elements.empty.hidden = Boolean(record);
  elements['image-frame'].hidden = !record;
  elements.replace.hidden = !record;
  elements.reanalyze.hidden = !record;
  elements['show-boxes'].hidden = !record?.boxes.length;
  elements.details.hidden = !record?.boxes.length;
  elements.threshold.hidden = !record;
  elements.boxes.replaceChildren();
  elements.objects.replaceChildren();
  if (record) {
    elements.photo.src = record.photo_url;
    elements['image-name'].textContent = record.filename;
    const time = record.saved_at ? ` · ${localDate(record.saved_at)}` : '';
    elements['image-info'].textContent = `${record.width} × ${record.height} · ${Math.round(record.inference_ms)} мс${time}`;
    const source = record.model ? ` · ${record.model}` : '';
    elements.threshold.textContent = `Порог уверенности ${percent(record.confidence_threshold)}${source}`;
    for (const box of record.boxes) addBox(box, record);
  }
  drawHistory();
}

function drawHistory() {
  const list = elements['history-list'];
  list.replaceChildren();
  elements['history-empty'].hidden = Boolean(history.length);
  list.hidden = !history.length;
  for (const record of history) {
    const row = document.createElement('li');
    const button = document.createElement('button');
    button.type = 'button';
    button.setAttribute('aria-current', String(current?.id === record.id));
    const name = document.createElement('span');
    name.textContent = record.filename;
    const description = document.createElement('small');
    description.textContent = `${localDate(record.saved_at)} · ${record.boxes.length} шт.`;
    button.append(name, description);
    button.addEventListener('click', () => {
      draw(record);
      const previousVersion = activeModelSignature
        ? record.model_signature !== activeModelSignature
        : activeModelHash && record.weights_sha256 !== activeModelHash;
      status(previousVersion
        ? 'Сохранён результат прежней версии или настроек модели. Нажмите «Распознать заново» для новой проверки.'
        : 'Открыта сохранённая сцена.');
      elements['scene-title'].scrollIntoView({block: 'nearest'});
    });
    row.append(button);
    list.append(row);
  }
  setControls();
}

async function detect(file, name = file.name, repeated = false) {
  if (busy) return;
  busy = true;
  setControls();
  status('Обрабатываем фотографию…');
  try {
    const record = await request('/api/detect', {method: 'POST', headers: {'X-Filename': encodeURIComponent(name)}, body: file});
    draw(record);
    status(record.boxes.length
      ? repeated ? 'Повторное распознавание завершено. Новый результат можно сохранить отдельно.' : 'Распознавание завершено.'
      : 'Целевые фрукты с заданной уверенностью не найдены.');
  } catch (error) {
    status(error.message || 'Не удалось обработать фото.', true);
  } finally {
    busy = false;
    setControls();
  }
}

for (const id of ['choose', 'replace']) elements[id].addEventListener('click', () => elements.upload.click());

elements.reanalyze.addEventListener('click', async () => {
  if (!current || busy) return;
  const previous = current;
  busy = true;
  setControls();
  status('Загружаем исходное фото для новой проверки…');
  try {
    const response = await fetch(previous.photo_url);
    if (!response.ok) throw new Error('Не удалось открыть сохранённое фото.');
    const original = await response.blob();
    busy = false;
    await detect(original, previous.filename, true);
  } catch (error) {
    status(error.message || 'Не удалось повторить распознавание.', true);
  } finally {
    busy = false;
    setControls();
  }
});
elements.upload.addEventListener('change', () => {
  const [file] = elements.upload.files;
  if (file) void detect(file);
  elements.upload.value = '';
});
const drop = elements['drop-zone'];
drop.addEventListener('dragover', event => { event.preventDefault(); if (!busy) drop.classList.add('dragging'); });
drop.addEventListener('dragleave', event => { if (!drop.contains(event.relatedTarget)) drop.classList.remove('dragging'); });
drop.addEventListener('drop', event => {
  event.preventDefault();
  drop.classList.remove('dragging');
  const [file] = event.dataTransfer.files;
  if (file) void detect(file);
});

elements['show-boxes'].addEventListener('click', () => {
  showBoxes = !showBoxes;
  elements.boxes.hidden = !showBoxes;
  elements['show-boxes'].textContent = showBoxes ? 'Скрыть рамки' : 'Показать рамки';
  elements['show-boxes'].setAttribute('aria-pressed', String(showBoxes));
});

elements.save.addEventListener('click', async () => {
  if (!current || busy) return;
  const masses = nutrition?.dirty ? nutrition.masses() : undefined;
  if (masses === null) return;
  busy = true;
  setControls();
  try {
    if (masses !== undefined) current = await applyNutrition(masses);
    const record = await request(`/api/scenes/${current.id}`, {method: 'POST'});
    history = [record, ...history.filter(item => item.id !== record.id)];
    draw(record);
    status('Сцена сохранена в истории.');
  } catch (error) {
    status(error.message, true);
  } finally {
    busy = false;
    setControls();
  }
});

async function applyNutrition(masses) {
  return request(`/api/scenes/${current.id}/nutrition`, {
    method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({masses_g: masses}),
  });
}

elements['nutrition-form'].addEventListener('submit', async event => {
  event.preventDefault();
  if (!nutrition || !current || busy) return;
  const masses = nutrition.masses();
  if (masses === null) return;
  busy = true;
  setControls();
  try {
    const record = await applyNutrition(masses);
    if (record.saved_at) history = history.map(item => item.id === record.id ? record : item);
    draw(record);
    status(record.saved_at ? 'Расчёт КБЖУ обновлён в истории.' : 'КБЖУ рассчитаны по введённой массе.');
  } catch (error) {
    status(error.message || 'Не удалось рассчитать КБЖУ.', true);
  } finally {
    busy = false;
    setControls();
  }
});

function exportRecords(id) {
  const params = new URLSearchParams({format: elements.format.value});
  if (id) params.set('id', id);
  location.href = `/api/export?${params}`;
}

elements['export-one'].addEventListener('click', () => exportRecords(current?.id));
elements['export-all'].addEventListener('click', () => exportRecords());
draw(null);
request('/api/history').then(records => { history = records; drawHistory(); }).catch(error => status(error.message, true));
request('/api/nutrition').then(reference => {
  nutrition = new NutritionPanel(reference, classes, setControls);
  nutrition.draw(current);
  setControls();
}).catch(error => status(`Не удалось загрузить справочник КБЖУ: ${error.message}`, true));
request('/api/status').then(info => {
  activeModelHash = info.weights_sha256;
  activeModelSignature = info.model_signature;
  elements.model.textContent = info.model_label || (info.frozen ? 'Локальная модель · зафиксированные веса' : info.public_weights ? 'YOLO · обучение на открытых фото' : 'Локальная модель');
}).catch(error => status(error.message, true));
