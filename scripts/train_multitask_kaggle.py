"""Experimental masked multi-task model: type, clothing color and pattern."""
from pathlib import Path
from collections import Counter
import ast, hashlib, json, random
import numpy as np
import torch
from torch import nn
from PIL import Image
from datasets import load_dataset, Image as DatasetImage
from transformers import CLIPModel, CLIPProcessor
from sklearn.metrics import accuracy_score, f1_score, classification_report

SEED=42; random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
CHECKPOINT='openai/clip-vit-base-patch32'; REVISION='3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268'
SOURCE='wargoninnovation/clothingdatasetsecondhand'; SOURCE_REV='2056e79dc1771bf32a67ad0f437b0250041ec117'
OUT=Path('/kaggle/working/attrilens-multitask-v0'); BATCH=32
if not torch.cuda.is_available(): raise RuntimeError('Enable a Kaggle GPU before running.')
roots=[p.parent for p in Path('/kaggle/input').rglob('items.jsonl') if (p.parent/'images.jsonl').is_file()]
manifests=list(Path('/kaggle/input').rglob('selected-images.jsonl'))
if len(roots)!=1 or len(manifests)!=1: raise ValueError(f'Attach combined and preprocessing outputs: {roots}, {manifests}')
root,manifest=roots[0],manifests[0]
rows=[json.loads(x) for x in manifest.read_text().splitlines() if x.strip()]
rows=[r for r in rows if r['split'] in {'train','validation'}]
if len({r['item_id'] for r in rows})!=len(rows): raise ValueError('Duplicate selected items.')
image_origin={}
with (root/'images.jsonl').open() as f:
    for line in f:
        item=json.loads(line); image_origin[item['image_id']]=item['origin']
needed={image_origin[r['image_id']] for r in rows if r['source_id']=='clothing'}
# Read pinned release; retain labels only. A view is joined by exact source filename.
print('Retrieving original clothing color and pattern labels...', flush=True)
data=load_dataset(SOURCE,revision=SOURCE_REV,cache_dir='/kaggle/temp/attrilens-labels')
lookup={}; conflicting=set()
for split,ds in data.items():
    feat=ds.features
    for row in ds.cast_column('image',DatasetImage(decode=False)):
        name=row.get('filename')
        if name not in needed: continue
        raw=row.get('colors'); colors=None
        try:
            parsed=ast.literal_eval(raw) if isinstance(raw,str) else raw
            if isinstance(parsed,list) and all(isinstance(x,str) for x in parsed): colors=tuple(sorted({x.strip().lower() for x in parsed if x.strip()}))
        except (ValueError,SyntaxError): pass
        pattern=row.get('pattern')
        if isinstance(pattern,int): pattern=feat['pattern'].int2str(pattern)
        value=(colors,str(pattern or '').strip().lower())
        if name in lookup and lookup[name]!=value: conflicting.add(name)
        else: lookup[name]=value
for name in conflicting: lookup.pop(name,None)
# Conservative single-color labels only. Multicolor, blank, Other, decorative and
# ambiguous labels stay unknown, never negative. No claims about material/condition.
COLORS={'black','blue','white','grey','pink','beige','green','red','brown','purple','yellow','orange'}
PATTERNS={'plain':'plain','striped':'striped','floral print':'floral','checkered print':'checkered','dots':'dots','animal print':'animal','geometric print':'geometric'}
for r in rows:
    r['color']=r['pattern']=None
    if r['source_id']=='clothing':
        value=lookup.get(image_origin[r['image_id']])
        if value:
            colors,pattern=value
            if colors is not None and len(colors)==1 and colors[0] in COLORS: r['color']=colors[0]
            r['pattern']=PATTERNS.get(pattern)
train=[r for r in rows if r['split']=='train']; val=[r for r in rows if r['split']=='validation']
fields=['item_type','color','pattern']
vocab={key:sorted({r[key] for r in train if r[key] is not None}) for key in fields}
for field in fields:
    if len(vocab[field])<2: raise ValueError(f'Insufficient labeled classes for {field}: {vocab[field]}')
print('Training target counts:',{f:dict(Counter(r[f] for r in train if r[f] is not None)) for f in fields},flush=True)
processor=CLIPProcessor.from_pretrained(CHECKPOINT,revision=REVISION)
encoder=CLIPModel.from_pretrained(CHECKPOINT,revision=REVISION).cuda().eval()
for p in encoder.parameters(): p.requires_grad_(False)
def embed(records):
    output=[]
    with torch.inference_mode():
        for start in range(0,len(records),BATCH):
            pictures=[]
            for r in records[start:start+BATCH]:
                p=(root/r['path']).resolve()
                if not p.is_relative_to(root.resolve()): raise ValueError('Unsafe path')
                with Image.open(p) as im: pictures.append(im.convert('RGB'))
            pixels=processor(images=pictures,return_tensors='pt')['pixel_values'].cuda()
            v=encoder.get_image_features(pixel_values=pixels); v=v/v.norm(dim=-1,keepdim=True)
            output.append(v.cpu().float())
            if start%(BATCH*50)==0: print('encoded',start+len(pictures),'/',len(records),flush=True)
    return torch.cat(output)
xtrain,xval=embed(train),embed(val)
def targets(records):
    return {f:torch.tensor([vocab[f].index(r[f]) if r[f] in vocab[f] else -1 for r in records]) for f in fields}
yt,yv=targets(train),targets(val)
class MultiHead(nn.Module):
    def __init__(self,dimension):
        super().__init__(); self.shared=nn.Sequential(nn.Linear(dimension,512),nn.ReLU(),nn.Dropout(.3))
        self.heads=nn.ModuleDict({f:nn.Linear(512,len(vocab[f])) for f in fields})
    def forward(self,x):
        h=self.shared(x); return {f:head(h) for f,head in self.heads.items()}
model=MultiHead(xtrain.shape[1]).cuda(); optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
generator=torch.Generator().manual_seed(SEED); history=[]; best=-1; saved=None; stale=0; best_epoch=0
for epoch in range(1,31):
    model.train(); order=torch.randperm(len(train),generator=generator)
    for idx in order.split(128):
        logits=model(xtrain[idx].cuda()); losses=[]
        for field in fields:
            y=yt[field][idx].cuda(); mask=y>=0
            if mask.any(): losses.append(nn.functional.cross_entropy(logits[field][mask],y[mask]))
        if not losses: continue
        loss=sum(losses)/len(losses); optimizer.zero_grad(); loss.backward(); optimizer.step()
    model.eval()
    with torch.inference_mode(): result=model(xval.cuda())
    scores={}
    for field in fields:
        mask=yv[field]>=0; gold=yv[field][mask].numpy(); pred=result[field].cpu()[mask].argmax(1).numpy()
        if len(gold): scores[field]=f1_score(gold,pred,labels=list(range(len(vocab[field]))),average='macro',zero_division=0)
    score=float(np.mean(list(scores.values()))); history.append({'epoch':epoch,'field_macro_f1':scores,'mean_field_macro_f1':score})
    print(history[-1],flush=True)
    if score>best:
        best=score; best_epoch=epoch; stale=0; saved={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    else:
        stale+=1
        if stale>=6: break
model.load_state_dict(saved); model.eval()
with torch.inference_mode(): result=model(xval.cuda())
metrics={}
for f in fields:
    mask=yv[f]>=0; gold=yv[f][mask].numpy(); logits=result[f].cpu()[mask]; ranking=logits.topk(min(3,len(vocab[f])),dim=1).indices.numpy(); pred=ranking[:,0]
    metrics[f]={'labeled_validation_examples':len(gold),'accuracy':accuracy_score(gold,pred),
      'top_3_accuracy':float(np.mean([int(y in ranked) for y,ranked in zip(gold,ranking)])),
      'macro_f1':f1_score(gold,pred,labels=list(range(len(vocab[f]))),average='macro',zero_division=0),
      'classification_report':classification_report(gold,pred,labels=list(range(len(vocab[f]))),target_names=vocab[f],output_dict=True,zero_division=0)}
config={'encoder':CHECKPOINT,'encoder_revision':REVISION,'source_revision':SOURCE_REV,'labels':vocab,'embedding_dim':xtrain.shape[1],
        'shared_hidden_dim':512,'dropout':0.3,'seed':SEED,'best_epoch':best_epoch,
        'selected_manifest_sha256':hashlib.sha256(manifest.read_bytes()).hexdigest(),
        'scope':'item type across all sources; single-color and pattern labels for clothing only',
        'limitations':['Frozen encoder; no multi-label color, material, component, condition, brand or size model.',
          'Color/pattern evaluated on labeled clothing subset only; missing not negative.',
          'Unverified garment grouping, near duplicates, source-category shortcuts and selected views.',
          'Unfamiliar items and real shop photos not evaluated.']}
OUT.mkdir(parents=True,exist_ok=False); torch.save(saved,OUT/'multitask-head.pt')
(OUT/'model-config.json').write_text(json.dumps(config,indent=2))
(OUT/'validation-metrics.json').write_text(json.dumps({'fields':metrics,'history':history},indent=2))
print('Validation:',{f:{k:v for k,v in m.items() if k!='classification_report'} for f,m in metrics.items()}); print('Saved',OUT)
