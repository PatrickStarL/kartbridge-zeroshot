"""The tables the experiments' READMEs quote are what the saved results give: experiments/tables.json is recomputed
from the per-track and per-start files and must agree."""
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).parent.parent
spec = importlib.util.spec_from_file_location('tables', ROOT / 'tools/run/tables.py')
tables = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tables)


def test_the_saved_tables_agree_with_a_recompute_from_the_result_files():
    saved = json.loads((ROOT / 'experiments/tables.json').read_text())
    assert tables.differences(saved, tables.tables()) == []


def test_the_main_table_has_every_method_against_the_baseline_on_the_30_unseen_tracks():
    saved = json.loads((ROOT / 'experiments/tables.json').read_text())['stk_unseen']
    assert saved['tracks'] == 30 and saved['base'] == 'baseline'
    assert all(run['starts'] == 600 for run in saved['runs'].values())
    assert set(saved['differences']) == set(saved['runs']) - {'baseline'}
