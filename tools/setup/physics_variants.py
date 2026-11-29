#!/usr/bin/env python3
"""Build a linked copy of the game data with kart variants whose physics differ from the stock karts.

The stock data is never edited (assets/ may be a link to a shared install). Every variant is a kart type added to
kart_characteristics.xml and a kart folder whose kart.xml names that type; the rest of the folder links to the stock
kart it copies, so it looks like that kart. A variant scales three quantities of its stock kart's type: the turn
radius, the engine power (how fast it gets to speed) and the top speed. The stock karts differ only by type (light,
medium, heavy): two karts of one type drive alike. variants.json in the output lists every kart with its scales and
its split: the karts a teacher may train on, the ones held out to test it, and six karts outside the ranges the others
are drawn from.

Three other quantities do not change anything through pystk2 (spec 4.24): the mass only moves the acceleration, as
the engine power does; the steering times (time-full-steer) are not applied to the steering a script sets; and the
game has no grip to change, since a kart does not slide unless it skids, and bullet's friction slip in
stk_config.xml left every turn as it was even at 0.05. The surfaces of a track only set a top speed. A slow steering
response is given instead by the environment's action_delay.

uv run python tools/setup/physics_variants.py --source runs/data/addons/stk-1.5 --output runs/data/physics
"""
import argparse
import copy
import json
from pathlib import Path
from xml.etree import ElementTree

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
# Stock karts never seen in training: one light, two medium like tux, one heavy.
HELDOUT_STOCK = ['kiki', 'konqi', 'pidgin', 'xue']
# Ranges of the scales, drawn log-uniformly; the held-out variants come from the same ranges.
SCALES = {'turn_radius': (0.7, 1.4), 'engine_power': (0.6, 1.6), 'max_speed': (0.85, 1.2)}
VARIANTS, HELDOUT_VARIANTS = 48, 12
# Karts outside those ranges, where a teacher has to extrapolate as another game would ask: tux with fixed scales, so
# that they look alike. The slow and the fast one change the engine power with the top speed, so that it is reached.
OUTSIDE = {
    'tux_out_sharp': {'turn_radius': 0.5, 'engine_power': 1., 'max_speed': 1.},
    'tux_out_wide': {'turn_radius': 1.9, 'engine_power': 1., 'max_speed': 1.},
    'tux_out_slow': {'turn_radius': 1., 'engine_power': 0.5, 'max_speed': 0.65},
    'tux_out_fast': {'turn_radius': 1., 'engine_power': 2., 'max_speed': 1.45},
    'tux_out_slow_wide': {'turn_radius': 1.9, 'engine_power': 0.5, 'max_speed': 0.65},
    'tux_out_fast_sharp': {'turn_radius': 0.5, 'engine_power': 2., 'max_speed': 1.45},
}


def stock_karts(data):
    """Stock kart folder -> its type (light, medium or heavy)."""
    karts = {}
    for folder in sorted((data / 'karts').iterdir()):
        if (folder / 'kart.xml').is_file():
            karts[folder.name] = ElementTree.parse(folder / 'kart.xml').getroot().get('type')
    return karts


def scaled_type(base, name, scales):
    """A copy of a kart type's characteristic with the three quantities scaled."""
    element = copy.deepcopy(base)
    element.set('name', name)
    turn = element.find('turn')
    pairs = [pair.split(':') for pair in turn.get('radius').split()]
    turn.set('radius', ' '.join(f'{speed}:{float(radius) * scales["turn_radius"]:.4g}' for speed, radius in pairs))
    engine = element.find('engine')
    for key, scale in (('power', scales['engine_power']), ('max-speed', scales['max_speed'])):
        factor = float(engine.get(key, '*1').lstrip('*'))
        engine.set(key, f'*{factor * scale:.4g}')
    # generic-max-speed must equal max-speed (kart_characteristics.xml).
    engine.set('generic-max-speed', engine.get('max-speed'))
    return element


def draw_variants(karts, rng):
    """Variant name -> its stock kart, type, scales and split."""
    allowed = [kart for kart in karts if kart not in HELDOUT_STOCK]
    variants = {}
    for index in range(VARIANTS):
        kart = allowed[int(rng.integers(len(allowed)))]
        scales = {key: float(np.exp(rng.uniform(np.log(low), np.log(high)))) for key, (low, high) in SCALES.items()}
        variants[f'{kart}_v{index:02d}'] = {'stock': kart, 'type': karts[kart], 'scales': scales,
                                            'split': 'heldout' if index >= VARIANTS - HELDOUT_VARIANTS else 'train'}
    return variants


def write_copy(source, output, variants):
    """A linked copy of the game data that also holds every variant."""
    data = output / 'data'
    (data / 'karts').mkdir(parents=True, exist_ok=True)
    for item in (source / 'data').iterdir():
        if item.name not in ('karts', 'kart_characteristics.xml') and not (data / item.name).exists():
            (data / item.name).symlink_to(item.resolve())

    characteristics = ElementTree.parse(source / 'data' / 'kart_characteristics.xml')
    types = characteristics.getroot().find('kart-types')
    stock_types = {element.get('name'): element for element in types}
    for name, variant in variants.items():
        types.append(scaled_type(stock_types[variant['type']], name, variant['scales']))
    characteristics.write(data / 'kart_characteristics.xml', encoding='unicode')

    for folder in (source / 'data' / 'karts').iterdir():
        if not (data / 'karts' / folder.name).exists():
            (data / 'karts' / folder.name).symlink_to(folder.resolve())
    for name, variant in variants.items():
        stock = (source / 'data' / 'karts' / variant['stock']).resolve()
        folder = data / 'karts' / name
        folder.mkdir(exist_ok=True)
        for item in stock.iterdir():
            if item.name != 'kart.xml' and not (folder / item.name).exists():
                (folder / item.name).symlink_to(item)
        kart = ElementTree.parse(stock / 'kart.xml')
        kart.getroot().set('name', name)
        kart.getroot().set('type', name)
        kart.write(folder / 'kart.xml', encoding='unicode')


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--source', type=Path, default=ROOT / 'runs/data/addons/stk-1.5',
                        help='Game data to copy: the built-in one, or the one with the add-on tracks')
    parser.add_argument('--output', type=Path, default=ROOT / 'runs/data/physics')
    parser.add_argument('--seed', type=int, default=831)
    args = parser.parse_args()
    source = args.source.resolve()
    karts = stock_karts(source / 'data')
    variants = draw_variants(karts, np.random.default_rng(args.seed))
    for name, scales in OUTSIDE.items():
        variants[name] = {'stock': 'tux', 'type': karts['tux'], 'scales': scales, 'split': 'outside'}
    write_copy(source, args.output / 'stk-1.5', variants)
    stock = {kart: {'stock': kart, 'type': kind, 'scales': {key: 1. for key in SCALES},
                    'split': 'heldout' if kart in HELDOUT_STOCK else 'train'} for kart, kind in karts.items()}
    listing = {'seed': args.seed, 'scale_ranges': SCALES, 'karts': {**stock, **variants}}
    (args.output / 'variants.json').write_text(json.dumps(listing, indent=2) + '\n')
    train = [name for name, kart in listing['karts'].items() if kart['split'] == 'train']
    print(f'{len(listing["karts"])} karts, {len(train)} to train on, in {args.output / "stk-1.5"}')


if __name__ == '__main__':
    main()
