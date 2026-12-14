"""Build an experimental three-source image dataset inside a Kaggle notebook.

Requires datasets, huggingface_hub, requests and Pillow. Not a production release.
"""
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from io import BytesIO
import csv, hashlib, json, random, re, time

import requests
from PIL import Image
from datasets import load_dataset, Image as DatasetImage
from huggingface_hub import HfApi, hf_hub_download, hf_hub_url

OUT = Path('/kaggle/working/attrilens-combined-v0')
CACHE = '/kaggle/temp/attrilens-cache'
CLOTHING_REV = '2056e79dc1771bf32a67ad0f437b0250041ec117'
SEED = 42
# Limits bound download size; they are per source and item type, not dataset totals.
LIMIT_PER_TYPE = 1000
IMAGES_PER_APPLIANCE = 3
CLOTHING_TYPES = {'t-shirt', 'shirt', 'jacket', 'jeans', 'trousers', 'dress'}
ABO_TYPES = {'DRINKING_CUP': ('housewares','drinking cup'), 'BOWL': ('housewares','bowl'),
             'PLATE': ('housewares','plate'), 'SAUTE_FRY_PAN': ('housewares','pan'),
             'FRYING_PAN': ('housewares','pan'), 'FOOD_BLENDER': ('appliances','blender')}
# Exact aliases only; unmatched source labels are reported rather than guessed.
APPLIANCE_TYPES = {'microwave': 'microwave', 'microwave oven': 'microwave',
                   'washing machine': 'washing machine', 'refrigerator': 'refrigerator',
                   'blender': 'blender'}


def clean(value):
    return str(value or '').strip().lower().replace('_', ' ')


def main():
    if OUT.exists():
        raise RuntimeError(f'{OUT} already exists; use a fresh output folder rather than overwrite a version')
    OUT.mkdir(parents=True)
    (OUT / 'images').mkdir()
    api = HfApi()
    abo_rev = api.dataset_info('hyper3labs/amazon-berkeley-objects').sha
    tudo_rev = api.dataset_info('TudoBonus/tudobonus').sha
    sources = {'clothing': {'revision': CLOTHING_REV, 'url': 'https://huggingface.co/datasets/wargoninnovation/clothingdatasetsecondhand'},
               'abo': {'revision': abo_rev, 'url': 'https://amazon-berkeley-objects.s3.amazonaws.com/index.html', 'metadata_mirror': 'https://huggingface.co/datasets/hyper3labs/amazon-berkeley-objects', 'terms_note': 'Current official page states CC BY 4.0; older releases state CC BY-NC 4.0. Check exact image release and retain attribution.'},
               'tudobonus': {'revision': tudo_rev, 'url': 'https://huggingface.co/datasets/TudoBonus/tudobonus', 'terms_note': 'CC BY 4.0 per card; review-sample image release.'}}
    records, errors, source_counts, unmapped = [], [], Counter(), Counter()
    session = requests.Session()

    def fetch(url):
        for attempt in range(3):
            try:
                response = session.get(url, timeout=(15, 60))
                response.raise_for_status()
                return response.content
            except requests.RequestException:
                if attempt == 2:
                    raise
                time.sleep(2 ** attempt)

    def add(source, item_id, group, category, item_type, blob, view, origin, attrs=None):
        try:
            with Image.open(BytesIO(blob)) as image:
                image.verify()
            with Image.open(BytesIO(blob)) as image:
                width, height = image.size
                fmt = image.format
            ext = {'JPEG': '.jpg', 'PNG': '.png', 'WEBP': '.webp'}.get(fmt)
            if not ext:
                raise ValueError(f'unsupported image format {fmt}')
            digest = hashlib.sha256(blob).hexdigest()
            path = Path('images') / digest[:2] / (digest + ext)
            file = OUT / path
            file.parent.mkdir(exist_ok=True)
            if not file.exists():
                file.write_bytes(blob)
            records.append({'source_id': source, 'source_item_id': str(item_id), 'item_id': f'{source}:{item_id}',
                'group_id': str(group), 'category': category, 'item_type': item_type, 'attributes': attrs or {},
                'path': str(path), 'sha256': digest, 'width': width, 'height': height, 'view': view, 'origin': origin})
            return True
        except Exception as exc:
            errors.append({'source': source, 'item': str(item_id), 'origin': origin, 'error': str(exc)})
            return False

    print('Loading clothing release in Kaggle runtime...')
    ds = load_dataset('wargoninnovation/clothingdatasetsecondhand', revision=CLOTHING_REV, cache_dir=CACHE)
    # Build conservative groups over every view before selecting examples.
    clothes = defaultdict(list)
    for split, dataset in ds.items():
        features = dataset.features
        for row in dataset.cast_column('image', DatasetImage(decode=False)):
            name = row.get('filename') or ''
            match = re.fullmatch(r'(?:front|back)_(\d{4}_\d{2}_\d{2}_\d{2}_\d{2}_\d{2})\.[^.]+', name, re.I)
            if not match:
                errors.append({'source': 'clothing', 'origin': name, 'error': 'unrecognized filename'})
                continue
            raw = row.get('type')
            label = clean(features['type'].int2str(raw)) if raw is not None else ''
            clothes[match.group(1)].append((label, row, split))
    for group, entries in sorted(clothes.items()):
        labels = {x[0] for x in entries}
        if len(labels) != 1:
            errors.append({'source': 'clothing', 'item': group, 'error': 'conflicting type labels'})
            continue
        label = next(iter(labels))
        if label not in CLOTHING_TYPES or source_counts[('clothing', label)] >= LIMIT_PER_TYPE:
            continue
        kept = False
        for _, row, split in entries:
            blob = (row.get('image') or {}).get('bytes')
            if blob and add('clothing', group, group, 'clothing', label, blob, row.get('image_type'), row.get('filename')):
                kept = True
        if kept:
            source_counts[('clothing', label)] += 1
    del ds, clothes
    print('Clothing groups selected:', sum(v for (s, _), v in source_counts.items() if s == 'clothing'))

    print('Reading ABO metadata and fetching selected catalog images...')
    listings = load_dataset('hyper3labs/amazon-berkeley-objects', 'listings', split='train', revision=abo_rev, streaming=True)
    for row in listings:
        raw = str(row.get('product_type') or '').strip().upper()
        if raw not in ABO_TYPES:
            continue
        category, label = ABO_TYPES[raw]
        if source_counts[('abo', label)] >= LIMIT_PER_TYPE:
            continue
        ident, url = row.get('item_id'), row.get('main_image_url')
        if not ident or not isinstance(url, str) or not url.startswith('https://amazon-berkeley-objects.s3.amazonaws.com/'):
            errors.append({'source':'abo', 'item': str(ident), 'error':'missing id or unexpected official image URL'})
            continue
        try:
            if add('abo', ident, ident, category, label, fetch(url), 'main', url, {'source_product_type': raw}):
                source_counts[('abo', label)] += 1
        except Exception as exc:
            errors.append({'source':'abo', 'item':str(ident), 'origin':url, 'error':str(exc)})
    print('ABO groups selected:', sum(v for (s, _), v in source_counts.items() if s == 'abo'))

    print('Indexing TudoBonus sample and matching metadata...')
    metadata_path = hf_hub_download('TudoBonus/tudobonus', 'metadata.csv', repo_type='dataset', revision=tudo_rev, cache_dir=CACHE)
    interactions = defaultdict(list)
    with open(metadata_path, newline='', encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            if row.get('interaction_id'):
                interactions[str(row['interaction_id']).strip()].append(row)
    # Metadata rows may repeat per image; only unambiguous SKU/type groups are retained.
    selected_interactions = {}
    for ident, rows in interactions.items():
        labels = {clean(r.get('product_type')) for r in rows if r.get('product_type')}
        skus = {str(r.get('sku') or '').strip() for r in rows if r.get('sku')}
        if len(labels) != 1 or len(skus) != 1:
            continue
        raw = next(iter(labels))
        if raw not in APPLIANCE_TYPES:
            unmapped[raw] += 1
            continue
        selected_interactions[ident] = (next(iter(skus)), APPLIANCE_TYPES[raw], raw)
    image_counts = Counter()
    for entry in api.list_repo_tree('TudoBonus/tudobonus', repo_type='dataset', revision=tudo_rev, recursive=True):
        path = entry.path
        parts = Path(path).parts
        if len(parts) < 2 or parts[0] not in selected_interactions or Path(path).suffix.lower() not in {'.jpg','.jpeg','.png','.webp'}:
            continue
        ident = parts[0]
        sku, label, raw = selected_interactions[ident]
        if image_counts[ident] >= IMAGES_PER_APPLIANCE or (image_counts[ident] == 0 and source_counts[('tudobonus', label)] >= LIMIT_PER_TYPE):
            continue
        url = hf_hub_url('TudoBonus/tudobonus', filename=path, repo_type='dataset', revision=tudo_rev)
        try:
            if add('tudobonus', ident, sku, 'appliances', label, fetch(url), None, path, {'source_product_type': raw}):
                if image_counts[ident] == 0:
                    source_counts[('tudobonus', label)] += 1
                image_counts[ident] += 1
        except Exception as exc:
            errors.append({'source':'tudobonus', 'item':ident, 'origin':path, 'error':str(exc)})
    print('TudoBonus interactions selected:', len(image_counts))

    if not records:
        raise RuntimeError('No records collected; inspect source schemas and connectivity.')
    # Group by source-specific identity AND identical image content, transitively.
    parent = {r['item_id']: r['item_id'] for r in records}
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    def union(a, b):
        a, b = find(a), find(b)
        if a != b: parent[b] = a
    group_owner, hash_owner = {}, {}
    for r in records:
        for key, table in (((r['source_id'], r['group_id']), group_owner), (r['sha256'], hash_owner)):
            if key in table: union(r['item_id'], table[key])
            else: table[key] = r['item_id']
    components = defaultdict(set)
    for ident in parent: components[find(ident)].add(ident)
    order = sorted((sorted(v) for v in components.values()), key=lambda x: x[0])
    random.Random(SEED).shuffle(order)
    targets = {'train': len(parent)*.8, 'validation': len(parent)*.1, 'test': len(parent)*.1}
    counts, assignment = Counter(), {}
    for group in order:
        split = max(targets, key=lambda x: (targets[x]-counts[x])/targets[x])
        counts[split] += len(group)
        assignment.update({item: split for item in group})
    items, images = {}, []
    for r in records:
        item_id = r['item_id']
        candidate = {k:r[k] for k in ('item_id','source_id','source_item_id','group_id','category','item_type','attributes')}
        candidate['split'] = assignment[item_id]
        if item_id in items and items[item_id] != candidate:
            raise ValueError(f'Conflicting item metadata: {item_id}')
        items[item_id] = candidate
        images.append({k:r[k] for k in ('item_id','path','sha256','width','height','view','origin')})
        images[-1]['image_id'] = f"{item_id}:{len(images)}"
    for filename, rows in [('items.jsonl', items.values()), ('images.jsonl', images)]:
        with (OUT / filename).open('w', encoding='utf-8') as f:
            for row in rows: f.write(json.dumps(row, ensure_ascii=False)+'\n')
    report = {'created_utc':datetime.now(timezone.utc).isoformat(), 'seed':SEED, 'limits_per_source_type':LIMIT_PER_TYPE,
        'item_counts_by_source_and_type':{f'{s}:{t}': n for (s,t),n in source_counts.items()},
        'items_by_category':dict(Counter(i['category'] for i in items.values())), 'split_counts':dict(counts),
        'images':len(images), 'unmapped_appliance_types':dict(unmapped), 'errors':errors,
        'limitations':['Candidate clothing timestamp grouping not verified','Near duplicates not detected', 'Splits not stratified',
                       'TudoBonus views may be detail/defect photos', 'Category and item labels need visual review',
                       'Check current release terms and attribution before sharing']}
    (OUT/'sources.json').write_text(json.dumps(sources,indent=2))
    (OUT/'report.json').write_text(json.dumps(report,indent=2,ensure_ascii=False))
    print(json.dumps({k:v for k,v in report.items() if k != 'errors'},indent=2))
    print('Errors:', len(errors), 'See report.json; output:', OUT)
    if set(report['items_by_category']) != {'clothing','housewares','appliances'}:
        print('WARNING: one or more product categories is missing; this is not a complete combined dataset.')

if __name__ == '__main__':
    main()
