"""Offline nutrition reference and portion calculations; independent of the model."""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path

REFERENCE = json.loads((Path(__file__).parent / 'configs/nutrition-usda.json').read_text(encoding='utf-8'))
NUTRIENTS = ('kcal', 'protein_g', 'fat_g', 'carbs_g')
MAX_MASS_G = 100_000


def catalog():
    return copy.deepcopy(REFERENCE)


def calculate(masses, counts):
    """Masses are user-entered totals per fruit class, never inferred from counts."""
    if not isinstance(masses, dict):
        raise ValueError('Передайте массу порций по видам фруктов.')
    portions = {}
    totals = dict.fromkeys(NUTRIENTS, 0.0)
    total_mass = 0.0
    for name, mass in masses.items():
        if name not in REFERENCE['foods'] or counts.get(name, 0) <= 0:
            raise ValueError('Массу можно указать только для найденных видов фруктов.')
        if isinstance(mass, bool) or not isinstance(mass, (int, float)) or not 0 <= mass <= MAX_MASS_G or not math.isfinite(mass):
            raise ValueError('Масса должна быть числом от 0 до 100 000 г.')
        food = REFERENCE['foods'][name]
        values = {key: food['per_100g'][key] * mass / 100 for key in NUTRIENTS}
        portions[name] = {'mass_g': mass, **{key: round(value, 4) for key, value in values.items()},
                          'per_100g': copy.deepcopy(food['per_100g']), 'source_url': food['source_url'],
                          'fdc_id': food['fdc_id'], 'description': food['description']}
        total_mass += mass
        for key in NUTRIENTS:
            totals[key] += values[key]
    missing = [name for name in REFERENCE['foods'] if counts.get(name, 0) > 0 and name not in portions]
    return {'reference_version': REFERENCE['version'], 'source': REFERENCE['source'],
            'basis': REFERENCE['basis'], 'mass_input': 'user_total_edible_grams_per_class',
            'portions': portions, 'missing_classes': missing,
            'totals': {'mass_g': total_mass, **{key: round(value, 4) for key, value in totals.items()}}}
