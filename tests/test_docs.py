"""The documents stay within the budgets docs/README.md sets, the records are listed, and every relative link of
every Markdown file points at a file of the repository."""
import re
from pathlib import Path

ROOT = Path(__file__).parent.parent
DOCS = ROOT / 'docs'
RECORD_BUDGET = 'a record'
README_SECTION = "`README.md` (the framework's section)"


def budgets():
    """The budget table of docs/README.md, from a document (or RECORD_BUDGET) to its limit in characters."""
    readme = (DOCS / 'README.md').read_text(encoding='utf-8')
    rows = re.findall(r'^\| (`[^`]+`(?: \([^)]*\))?|' + RECORD_BUDGET + r') \| ([\d,]+) \|$', readme, re.MULTILINE)
    return {name: int(limit.replace(',', '')) for name, limit in rows}


def text_of(name):
    """The text a budget counts: a whole document, or for the root README the framework's section only."""
    if name == README_SECTION:
        readme = (ROOT / 'README.md').read_text(encoding='utf-8')
        start = readme.index('## The shared framework')
        return readme[start:readme.index('\n## ', start)]
    return (ROOT / name.strip('`')).read_text(encoding='utf-8')


def records():
    return sorted(path for path in (DOCS / 'records').glob('*.md') if path.name != 'README.md')


def test_every_budgeted_document_stays_within_its_budget():
    limits = budgets()
    assert README_SECTION in limits and '`docs/CONTRACT.md`' in limits and RECORD_BUDGET in limits
    for name, limit in limits.items():
        if name != RECORD_BUDGET:
            assert len(text_of(name)) <= limit, f'{name}: {len(text_of(name))} characters, budget {limit}'


def test_every_record_stays_within_the_record_budget_and_is_listed_in_the_results():
    limit = budgets()[RECORD_BUDGET]
    results = (DOCS / 'RESULTS.md').read_text(encoding='utf-8')
    for path in records():
        assert len(path.read_text(encoding='utf-8')) <= limit, path.name
        assert f'records/{path.name}' in results, f'{path.name} is not listed in RESULTS.md section 6'


def markdown_files():
    """Every Markdown file of the repository, without run output, game data and environments."""
    skip = {'runs', 'assets', '.venv', '.git'}
    return sorted(path for path in ROOT.rglob('*.md') if not skip & set(path.relative_to(ROOT).parts))


def test_every_relative_link_of_every_markdown_file_points_at_a_file():
    for path in markdown_files():
        text = re.sub(r'```.*?```', '', path.read_text(encoding='utf-8'), flags=re.DOTALL)
        for target in re.findall(r'\]\(([^)#\s]+)(?:#[^)]*)?\)', text) + re.findall(r'<img src="([^"]+)"', text):
            if '://' not in target and not target.startswith('mailto:'):
                assert (path.parent / target).exists(), f'{path.relative_to(ROOT)} links to {target}'
