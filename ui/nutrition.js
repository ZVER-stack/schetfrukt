'use strict';

class NutritionPanel {
  constructor(reference, classes, onEdit) {
    this.reference = reference;
    this.classes = classes;
    this.onEdit = onEdit;
    this.inputs = new Map();
    this.dirty = false;
    this.section = document.getElementById('nutrition');
    this.cards = document.getElementById('nutrition-cards');
    this.message = document.getElementById('nutrition-message');
    this.result = document.getElementById('nutrition-result');
    document.getElementById('nutrition-source-note').textContent = reference.note_ru;
  }

  number(value, digits = 2) {
    return value.toLocaleString('ru-RU', {maximumFractionDigits: digits});
  }

  describe(values) {
    return `${this.number(values.kcal)} ккал · Б ${this.number(values.protein_g)} г · Ж ${this.number(values.fat_g)} г · У ${this.number(values.carbs_g)} г`;
  }

  draw(record) {
    this.dirty = false;
    this.inputs.clear();
    this.cards.replaceChildren();
    this.result.hidden = true;
    this.section.hidden = !record?.boxes.length;
    if (this.section.hidden) return;
    const nutrition = record.nutrition;
    for (const [name, [label, color]] of Object.entries(this.classes)) {
      if (!record.counts[name]) continue;
      const food = this.reference.foods[name];
      const portion = nutrition?.portions[name];
      const card = document.createElement('div');
      card.className = 'nutrition-fruit';
      card.style.setProperty('--box-color', color);
      const title = document.createElement('h3');
      title.textContent = `${label} · найдено ${record.counts[name]} шт.`;
      const basis = document.createElement('p');
      basis.className = 'nutrition-basis';
      basis.textContent = `На 100 г: ${this.describe(portion?.per_100g || food.per_100g)}`;
      const source = document.createElement('a');
      source.href = portion?.source_url || food.source_url;
      source.target = '_blank';
      source.rel = 'noopener noreferrer';
      source.textContent = `USDA · FDC ${portion?.fdc_id || food.fdc_id}`;
      source.className = 'nutrition-link';
      const inputLabel = document.createElement('label');
      inputLabel.htmlFor = `mass-${name}`;
      inputLabel.textContent = 'Общая масса порции, г';
      const input = document.createElement('input');
      input.type = 'number';
      input.id = `mass-${name}`;
      input.name = name;
      input.min = '0';
      input.max = '100000';
      input.step = 'any';
      input.inputMode = 'decimal';
      input.placeholder = 'Введите массу';
      input.value = portion ? String(portion.mass_g) : '';
      input.addEventListener('input', () => {
        this.dirty = true;
        this.result.hidden = true;
        this.message.textContent = record.saved_at
          ? 'Нажмите «Рассчитать», чтобы обновить расчёт в истории.'
          : 'Нажмите «Рассчитать» или «Сохранить», чтобы применить массу.';
        this.onEdit();
      });
      const output = document.createElement('p');
      output.className = 'nutrition-portion';
      output.textContent = portion ? `Порция: ${this.describe(portion)}` : 'Масса пока не указана';
      card.append(title, basis, source, inputLabel, input, output);
      this.cards.append(card);
      this.inputs.set(name, input);
    }
    const hasPortions = nutrition && Object.keys(nutrition.portions).length > 0;
    this.message.textContent = hasPortions
      ? record.saved_at ? 'Расчёт сохранён вместе со сценой.' : 'Расчёт готов. Нажмите «Сохранить», чтобы добавить сцену в историю.'
      : 'Укажите массу хотя бы одной порции. Пустые поля не входят в итог.';
    if (hasPortions) {
      const totals = document.getElementById('nutrition-totals');
      totals.replaceChildren();
      for (const [key, title, unit] of [
        ['mass_g', 'Масса', 'г'], ['kcal', 'Калории', 'ккал'], ['protein_g', 'Белки', 'г'],
        ['fat_g', 'Жиры', 'г'], ['carbs_g', 'Углеводы', 'г'],
      ]) {
        const group = document.createElement('div');
        const term = document.createElement('dt');
        term.textContent = title;
        const value = document.createElement('dd');
        value.textContent = `${this.number(nutrition.totals[key])} ${unit}`;
        group.append(term, value);
        totals.append(group);
      }
      const partial = document.getElementById('nutrition-partial');
      partial.hidden = !nutrition.missing_classes.length;
      partial.textContent = `В итог не включены виды без массы: ${nutrition.missing_classes.map(name => this.classes[name][0]).join(', ')}.`;
      this.result.hidden = false;
    }
  }

  masses() {
    if (!document.getElementById('nutrition-form').reportValidity()) return null;
    return Object.fromEntries([...this.inputs].filter(([, input]) => input.value !== '')
      .map(([name, input]) => [name, input.valueAsNumber]));
  }

  setBusy(busy) {
    for (const input of this.inputs.values()) input.disabled = busy;
    document.getElementById('nutrition-calculate').disabled = busy;
  }
}
