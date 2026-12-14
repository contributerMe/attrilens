"""Check a saved combined Kaggle output and select one view per item.

This makes metadata only; it leaves original images and splits untouched.
"""
from collections import Counter, defaultdict
from pathlib import Path
import hashlib, json
from PIL import Image

INPUT_ROOT = None  # Set to the attached dataset folder if auto-discovery finds multiple.
OUTPUT_ROOT = Path('/kaggle/working/attrilens-preprocessed-v0')


def read_rows(path):
    with path.open(encoding='utf-8') as stream:
        return [json.loads(line) for line in stream if line.strip()]


def main():
    if INPUT_ROOT is None:
        candidates = [p.parent for p in Path('/kaggle/input').rglob('items.jsonl')
                      if (p.parent / 'images.jsonl').is_file()]
        if len(candidates) != 1:
            raise RuntimeError(f'Expected one attached combined dataset, found {len(candidates)}: {candidates}. Attach the saved output and set INPUT_ROOT to its folder.')
        root = candidates[0]
    else:
        root = Path(INPUT_ROOT)
    if OUTPUT_ROOT.exists():
        raise RuntimeError(f'{OUTPUT_ROOT} already exists; use a fresh output folder.')
    items, images = read_rows(root/'items.jsonl'), read_rows(root/'images.jsonl')
    item_by_id = {x['item_id']: x for x in items}
    if len(item_by_id) != len(items):
        raise ValueError('Duplicate item IDs')
    valid_splits = {'train','validation','test'}
    if any(x.get('split') not in valid_splits for x in items):
        raise ValueError('Missing or invalid split')
    errors, by_item, hash_splits, group_splits = [], defaultdict(list), defaultdict(set), defaultdict(set)
    for item in items:
        group_splits[(item['source_id'], item['group_id'])].add(item['split'])
    for image in images:
        ident = image['item_id']
        if ident not in item_by_id:
            errors.append({'image_id':image.get('image_id'), 'error':'unknown item ID'})
            continue
        relative = Path(image['path'])
        path = (root/relative).resolve()
        if relative.is_absolute() or not path.is_relative_to(root.resolve()) or not path.is_file():
            errors.append({'image_id':image.get('image_id'), 'error':'missing or unsafe image path'})
            continue
        try:
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest != image['sha256']:
                raise ValueError('sha256 mismatch')
            with Image.open(path) as photo:
                photo.verify()
            with Image.open(path) as photo:
                width, height = photo.size
            if (width, height) != (image['width'],image['height']):
                raise ValueError('image dimensions differ from manifest')
            by_item[ident].append(image)
            hash_splits[digest].add(item_by_id[ident]['split'])
        except Exception as exc:
            errors.append({'image_id':image.get('image_id'), 'error':str(exc)})
    hash_leaks = sum(len(v)>1 for v in hash_splits.values())
    group_leaks = sum(len(v)>1 for v in group_splits.values())
    missing_items = sorted(set(item_by_id) - set(by_item))
    print('Images checked:',len(images),'| image errors:',len(errors),'| items with no usable images:',len(missing_items))
    print('Exact hash split overlaps:',hash_leaks,'| source group split overlaps:',group_leaks)
    # Automatic selection is a reproducible starting point, NOT a verified best image.
    # Prefer a main/front view, then larger resolution, then stable image ID.
    selected = []
    for item in items:
        candidates = by_item.get(item['item_id'], [])
        if not candidates:
            continue
        candidates.sort(key=lambda x: (0 if str(x.get('view') or '').lower() in {'main','front'} else 1,
                                        -(x['width']*x['height']), x['image_id']))
        image = candidates[0]
        selected.append({'item_id':item['item_id'],'source_id':item['source_id'],'group_id':item['group_id'],
                         'category':item['category'],'item_type':item['item_type'],'split':item['split'],
                         'path':image['path'],'image_id':image['image_id'],'view':image.get('view')})
    report = {'input_root':str(root),'items':len(items),'images':len(images),'selected_items':len(selected),
              'errors':errors,'items_without_usable_image':missing_items,'exact_hashes_across_splits':hash_leaks,
              'source_groups_across_splits':group_leaks,
              'item_type_by_split':{t:dict(Counter(x['split'] for x in selected if x['item_type']==t)) for t in sorted({x['item_type'] for x in selected})},
              'selected_view_by_source':{s:dict(Counter(str(x['view']) for x in selected if x['source_id']==s)) for s in sorted({x['source_id'] for x in selected})},
              'limitations':['Selection is a heuristic, not a quality assessment; inspect seller-style images and unlabeled appliance views.',
                'No near duplicate audit; clothing timestamp grouping unverified.', 'Classes are not stratified and sources are strongly correlated with category.',
                'No normalized color/pattern labels; no attribute evaluation possible.']}
    OUTPUT_ROOT.mkdir(parents=True)
    (OUTPUT_ROOT/'preprocessing-report.json').write_text(json.dumps(report,indent=2,ensure_ascii=False))
    with (OUTPUT_ROOT/'selected-images.jsonl').open('w',encoding='utf-8') as f:
        for row in selected:
            f.write(json.dumps(row,ensure_ascii=False)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k not in {'errors','items_without_usable_image'}},indent=2))
    print('Saved:', OUTPUT_ROOT)
    if errors or missing_items or hash_leaks or group_leaks:
        raise RuntimeError('Preprocessing found errors or split leakage. Inspect preprocessing-report.json before running the baseline.')
    return root, selected

if __name__ == '__main__':
    root, selected = main()
