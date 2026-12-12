"""The documents keep their shape: every study under experiments/ has a README with the shared sections and a
reproduce.sh that bash can parse, the overview lists every study, the checkpoint manifest lists every checkpoint with
its SHA-256, the documents are in English, and every relative link of every Markdown file points at a file."""
import hashlib
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
EXPERIMENTS = ROOT / 'experiments'
SECTIONS = ['## Question', '## Method', '## Configs and checkpoints', '## Reproduce', '## Results', '## Limits',
            '## Files']


def studies():
    return sorted(path for path in EXPERIMENTS.iterdir() if path.is_dir())


def markdown_files():
    """Every Markdown file of the repository, without run output, game data and environments."""
    skip = {'runs', 'assets', '.venv', '.git'}
    return sorted(path for path in ROOT.rglob('*.md') if not skip & set(path.relative_to(ROOT).parts))


def test_every_study_has_a_readme_with_the_shared_sections_in_order():
    for study in studies():
        text = (study / 'README.md').read_text(encoding='utf-8')
        headings = [line for line in text.splitlines() if line.startswith('## ')]
        assert headings == SECTIONS, f'{study.name}: {headings}'


@pytest.mark.skipif(shutil.which('bash') is None, reason='needs bash')
def test_every_study_has_a_reproduce_script_that_bash_can_parse():
    for study in studies():
        script = study / 'reproduce.sh'
        assert script.exists(), f'{study.name} has no reproduce.sh'
        result = subprocess.run(['bash', '-n', str(script)], capture_output=True, text=True)
        assert result.returncode == 0, f'{study.name}/reproduce.sh: {result.stderr}'


def test_the_overview_lists_every_study():
    overview = (EXPERIMENTS / 'README.md').read_text(encoding='utf-8')
    for study in studies():
        assert f'({study.name}/README.md)' in overview, f'{study.name} is not in experiments/README.md'


def test_the_checkpoint_manifest_lists_every_checkpoint_with_its_hash():
    manifest = (ROOT / 'checkpoints' / 'README.md').read_text(encoding='utf-8')
    rows = dict(re.findall(r'^\| `([^`]+\.pt)` \|.*\| `([0-9a-f]{64})` \|$', manifest, re.MULTILINE))
    files = sorted(path.name for path in (ROOT / 'checkpoints').glob('*.pt'))
    assert sorted(rows) == files
    for name in files:
        assert hashlib.sha256((ROOT / 'checkpoints' / name).read_bytes()).hexdigest() == rows[name], name


def test_the_documents_are_in_english():
    cjk = re.compile(r'[぀-ヿ㐀-䶿一-鿿가-힯]')
    for path in markdown_files():
        assert not cjk.search(path.read_text(encoding='utf-8')), path.relative_to(ROOT)


def test_every_relative_link_of_every_markdown_file_points_at_a_file():
    for path in markdown_files():
        text = re.sub(r'```.*?```', '', path.read_text(encoding='utf-8'), flags=re.DOTALL)
        for target in re.findall(r'\]\(([^)#\s]+)(?:#[^)]*)?\)', text) + re.findall(r'<img src="([^"]+)"', text):
            if '://' not in target and not target.startswith('mailto:'):
                assert (path.parent / target).exists(), f'{path.relative_to(ROOT)} links to {target}'
