"""The documents stay within the budgets docs/README.md sets, the records are listed, the log is newest first, and
every relative link points at a file of the repository."""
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
        return readme[readme.index('## The shared framework'):readme.index('## The project before the framework')]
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


def test_the_run_log_lists_its_days_newest_first():
    days = re.findall(r'^## (\d{4}-\d{2}-\d{2})$', (DOCS / 'RUN_LOG.md').read_text(encoding='utf-8'), re.MULTILINE)
    assert days and days == sorted(days, reverse=True)


def test_every_relative_link_of_the_framework_documents_points_at_a_file():
    # The framework's documents only: main's own documents are kept as main has them.
    texts = {name: (ROOT / name.strip('`').split(' ')[0], text_of(name)) for name in budgets() if name != RECORD_BUDGET}
    for path in [DOCS / 'RUN_LOG.md', DOCS / 'records' / 'README.md', *records()]:
        texts[path.name] = (path, path.read_text(encoding='utf-8'))
    for name, (path, text) in texts.items():
        for target in re.findall(r'\]\(([^)#]+)(?:#[^)]*)?\)', text):
            if '://' not in target:
                assert (path.parent / target).exists(), f'{name} links to {target}'
