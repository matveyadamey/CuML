"""Package current (including uncommitted) baseline sources, never datasets/secrets."""
import argparse
import hashlib
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]
ROOT_FILES = ('README.md', 'requirements.txt', 'requirements-eda.txt', 'baseline.json', 'pytest.ini',
              'conftest.py', '.gitignore', 'Data/Data description.md', 'experiments/README.md')
SOURCE_DIRS = ('src', 'scripts', 'tests', 'notebooks', 'docs', 'plans',
               'Data/Parser', 'Data/tests', 'experiments/baseline-val')
EXTENSIONS = {'.py', '.ps1', '.md', '.ipynb', '.png', '.json', '.pem'}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    destination = args.output.resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    paths = [ROOT / name for name in ROOT_FILES]
    for folder in SOURCE_DIRS:
        paths.extend(p for p in (ROOT / folder).rglob('*') if p.is_file()
                     and p.suffix in EXTENSIONS
                     and not any(part.startswith('.') or part == '__pycache__' for part in p.relative_to(ROOT).parts))
    with ZipFile(destination, 'x', compression=ZIP_DEFLATED) as bundle:
        for path in sorted(paths):
            bundle.write(path, path.relative_to(ROOT).as_posix())
    with destination.open('rb') as handle:
        digest = hashlib.file_digest(handle, 'sha256').hexdigest()
    destination.with_suffix('.sha256').write_text(f'{digest}  {destination.name}\n', encoding='ascii')
    print(f'{destination}\nSHA256 {digest}\nFiles {len(paths)}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
