"""Verify a standard paper bundle against archived inputs, splits and test labels.

Read-only: no resizing, repair, point-cloud generation, training or evaluation.
"""
from pathlib import Path
import argparse, hashlib, json
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def child(root, relative):
    relative = Path(relative)
    require(not relative.is_absolute() and '..' not in relative.parts,
            f'Expected a relative bundle path: {relative}')
    path = (root / relative).resolve()
    require(path.is_relative_to(root.resolve()), f'Path escapes bundle: {relative}')
    require(path.is_file(), f'Missing file: {path}')
    return path


def verify(bundle_root, selected=None):
    root = Path(bundle_root).resolve()
    catalog = json.loads((root / 'DATASET_CATALOG.json').read_text())
    entries = {e['scene_id']: e for e in catalog['scenes']}
    require(len(entries) == len(catalog['scenes']), 'Duplicate catalog scene')
    scenes = selected or sorted(entries)
    require(len(scenes) == len(set(scenes)), 'Duplicate requested scene')
    release_path = root / 'FILES_SHA256.json'
    release_files = json.loads(release_path.read_text()) if release_path.exists() else None
    result = []
    for scene in scenes:
        require(scene in entries, f'Scene absent from this bundle: {scene}')
        locked = ROOT / 'manifests' / scene
        require(locked.is_dir(), f'No archived paper configuration for {scene}')
        entry = entries[scene]
        mp = child(root, entry['manifest'])
        require(digest(mp) == entry['manifest_sha256'], f'Changed scene manifest: {scene}')
        data = json.loads(mp.read_text()); base = mp.parent
        require(data['scene_id'] == scene, 'Catalog/manifest scene mismatch')
        expected = {}
        for name, h in data['observations']['image_sha256'].items():
            expected[data['observations']['directory'] + '/' + name] = h
        for name, h in data['initialization']['files_sha256'].items():
            expected['initialization/' + name] = h
        for row in data['evaluation']['frames'].values():
            for kind in ['gt', 'mask']:
                info = row[kind]
                require(info['path'] not in expected or expected[info['path']] == info['sha256'],
                        'Conflicting hashes for one path')
                expected[info['path']] = info['sha256']
        masks = {r['mask']['path'] for r in data['evaluation']['frames'].values()}
        for relative, h in expected.items():
            p = child(base, relative)
            require(digest(p) == h, f'Changed bytes: {p}')
            if p.suffix.lower() in ['.png', '.jpg', '.jpeg']:
                with Image.open(p) as im:
                    require(im.size == (2880, 1440), f'Expected native ERP: {p}')
                    if relative in masks:
                        counts = im.convert('L').getcolors(256)
                        require(counts is not None and {v for _, v in counts} == {0, 255},
                                f'Expected binary nonempty mask regions: {p}')
        rows = json.loads((locked / 'split_manifest.json').read_text())
        names = set(data['observations']['image_sha256'])
        require({r['name'] for r in rows} == names, 'Observation membership differs from paper')
        actual = {p.name for p in (base / data['observations']['directory']).iterdir()
                  if p.is_file() and p.suffix.lower() in ['.png', '.jpg', '.jpeg']}
        require(actual == names, 'Extra/missing observation image')
        for part in ['train', 'test']:
            require({r['name'] for r in rows if r['split'] == part} == set(data['splits'][part]),
                    f'{part} membership differs from paper')
        for filename, part in [('fusion_train.json', 'CNN_train'),
                               ('fusion_validation.json', 'CNN_validation')]:
            manifest = json.loads((locked / filename).read_text())
            require({Path(p).name for p in manifest['images']} == set(data['splits'][part]),
                    f'{part} membership differs from paper')
        for name, h in json.loads((locked / 'input_sha256.json').read_text()).items():
            require(digest(child(base / 'initialization', name)) == h,
                    f'Initialization differs from paper: {scene}/{name}')
        release_verified = 0
        if release_files is not None:
            prefix = str(mp.parent.relative_to(root)) + '/'
            for relative, info in release_files.items():
                if not relative.startswith(prefix):
                    continue
                p = child(root, relative)
                require(p.stat().st_size == info['size'] and digest(p) == info['sha256'],
                        f'Release checksum mismatch: {relative}')
                release_verified += 1
            require(release_verified >= len(expected) + 1, 'Incomplete release file ledger')
        result.append({'scene': scene, 'observations': len(names),
                       'train': len(data['splits']['train']), 'test': len(data['splits']['test']),
                       'test_references': len(data['evaluation']['frames']),
                       'required_files_verified': len(expected) + 1,
                       'release_files_verified': release_verified})
    return {'scenes': result, 'scene_count': len(result),
            'all_required_sha256_dimensions_and_splits_verified': True,
            'read_only': True}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bundle-root', required=True)
    p.add_argument('--scene', action='append', help='Repeat for a subset; default: all catalog scenes')
    p.add_argument('--report', type=Path, help='Optional new JSON report path')
    a = p.parse_args(); result = verify(a.bundle_root, a.scene)
    if a.report:
        a.report.parent.mkdir(parents=True, exist_ok=True)
        with a.report.open('x') as f:
            json.dump(result, f, indent=2); f.write('\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
