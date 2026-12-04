'use strict';

const classes = {apple: ['Яблоко', '#f9919d'], banana: ['Банан', '#f6d66b'],
  pear: ['Груша', '#a8dd79'], orange: ['Апельсин', '#ffb578']};
const e = Object.fromEntries([...document.querySelectorAll('[id]')].map(node => [node.id, node]));
const classButtons = [];
let category = 'apple';
let index = 0;
let files = [];
let boxes = [];
let start = null;
let preview = null;
let dirty = false;
let busy = false;

function show(message, error = false) {
  e.status.textContent = message;
  e.status.hidden = !message;
  e.status.classList.toggle('error', error);
}

function selectClass(name) {
  category = name;
  for (const [key, button] of classButtons) button.setAttribute('aria-pressed', String(key === category));
}

for (const [position, [key, [title]]] of Object.entries(classes).entries()) {
  const button = document.createElement('button');
  button.className = 'secondary';
  button.textContent = `${position + 1} ${title}`;
  button.addEventListener('click', () => selectClass(key));
  classButtons.push([key, button]);
  e.classes.append(button);
}
selectClass(category);
document.addEventListener('keydown', event => {
  const entry = classButtons[Number(event.key) - 1];
  if (entry && !event.ctrlKey && !event.altKey && !event.metaKey) selectClass(entry[0]);
});

async function request(path, options) {
  const response = await fetch(path, options);
  const data = await response.json();
  if (!response.ok) throw new Error(data.error);
  return data;
}

function updateControls() {
  e.previous.disabled = busy || index === 0;
  e.next.disabled = busy || index >= files.length - 1;
  e.save.disabled = busy || !files.length;
  e.progress.textContent = `${files.filter(file => file.done).length} / ${files.length} размечено`;
  e.save.textContent = index === files.length - 1 ? 'Сохранить' : 'Сохранить и далее';
}

function rectangle(box) {
  const [x1, y1, x2, y2] = box.xyxy;
  const [name, color] = classes[box.class];
  const node = document.createElement('div');
  node.className = y1 < .06 ? 'box edge' : 'box';
  node.style.setProperty('--box-color', color);
  node.style.left = `${x1 * 100}%`;
  node.style.top = `${y1 * 100}%`;
  node.style.width = `${(x2 - x1) * 100}%`;
  node.style.height = `${(y2 - y1) * 100}%`;
  const label = document.createElement('span');
  label.className = 'box-label';
  label.textContent = name;
  node.append(label);
  return node;
}

function render() {
  e.boxes.replaceChildren(...boxes.map(rectangle));
  if (preview) e.boxes.append(rectangle(preview));
  e.count.textContent = `Рамки (${boxes.length})`;
  e.list.replaceChildren();
  for (const [position, box] of boxes.entries()) {
    const row = document.createElement('li');
    const button = document.createElement('button');
    button.className = 'secondary small';
    button.textContent = 'Удалить';
    button.addEventListener('click', () => {
      boxes.splice(position, 1);
      dirty = true;
      render();
    });
    row.append(classes[box.class][0], button);
    e.list.append(row);
  }
}

async function openFile(nextIndex) {
  busy = true;
  updateControls();
  try {
    const item = await request(`/api/item/${nextIndex}`);
    const url = `/api/item/${nextIndex}/photo`;
    const loader = new Image();
    loader.src = url;
    await loader.decode();
    index = nextIndex;
    boxes = item.boxes;
    dirty = false;
    e.image.src = url;
    e.frame.hidden = false;
    e.filename.textContent = files[index].name;
    show(files[index].done ? 'Разметка сохранена.' : '');
    render();
  } catch (error) {
    show(error.message, true);
  } finally {
    busy = false;
    updateControls();
  }
}

function go(nextIndex) {
  if (dirty) { show('Сохраните изменения перед переходом.', true); return; }
  void openFile(nextIndex);
}

e.previous.addEventListener('click', () => go(index - 1));
e.next.addEventListener('click', () => go(index + 1));
e.save.addEventListener('click', async () => {
  busy = true;
  updateControls();
  try {
    await request(`/api/item/${index}`, {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(boxes)});
    files[index].done = true;
    dirty = false;
    if (index < files.length - 1) await openFile(index + 1);
    else show('Разметка сохранена.');
  } catch (error) {
    show(error.message, true);
  } finally {
    busy = false;
    updateControls();
  }
});

function point(event) {
  const location = e.image.getBoundingClientRect();
  const clip = value => Math.max(0, Math.min(value, 1));
  return [clip((event.clientX - location.left) / location.width), clip((event.clientY - location.top) / location.height)];
}

e.frame.addEventListener('pointerdown', event => {
  if (event.button !== 0 || busy) return;
  start = point(event);
  e.frame.setPointerCapture(event.pointerId);
});
e.frame.addEventListener('pointermove', event => {
  if (!start) return;
  const [x, y] = point(event);
  const [sx, sy] = start;
  preview = {class: category, xyxy: [Math.min(sx, x), Math.min(sy, y), Math.max(sx, x), Math.max(sy, y)]};
  render();
});
e.frame.addEventListener('pointerup', () => {
  if (preview) {
    const [x1, y1, x2, y2] = preview.xyxy;
    if ((x2 - x1) * e.image.clientWidth >= 3 && (y2 - y1) * e.image.clientHeight >= 3) {
      boxes.push(preview);
      dirty = true;
    }
  }
  start = null;
  preview = null;
  render();
});
e.frame.addEventListener('pointercancel', () => { start = null; preview = null; render(); });
window.addEventListener('beforeunload', event => { if (dirty) event.preventDefault(); });
request('/api/list').then(items => {
  files = items;
  const first = files.findIndex(file => !file.done);
  return openFile(Math.max(first, 0));
}).catch(error => show(error.message, true));
