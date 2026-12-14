"""Train an exploratory item-type head on frozen CLIP features in Kaggle."""
from pathlib import Path
from collections import Counter
import hashlib, json, random
import numpy as np
import torch
from torch import nn
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from transformers import CLIPModel, CLIPProcessor

SEED = 42
BATCH_SIZE = 32
EPOCHS = 30
PATIENCE = 6
HIDDEN = 512
DROPOUT = 0.3
CHECKPOINT = 'openai/clip-vit-base-patch32'
REVISION = '3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268'
OUT = Path('/kaggle/working/attrilens-item-model-v0')
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
if not torch.cuda.is_available():
    raise RuntimeError('Enable a GPU in Kaggle settings.')
root_matches = [p.parent for p in Path('/kaggle/input').rglob('items.jsonl') if (p.parent/'images.jsonl').is_file()]
manifest_matches = list(Path('/kaggle/input').rglob('selected-images.jsonl'))
if len(root_matches) != 1 or len(manifest_matches) != 1:
    raise RuntimeError(f'Expected one dataset root and one preprocessing manifest; got {root_matches}, {manifest_matches}. Attach both saved notebook outputs.')
root, manifest = root_matches[0], manifest_matches[0]
rows = [json.loads(line) for line in manifest.read_text().splitlines() if line.strip()]
# Deliberately exclude the held-out test set from this experiment.
rows = [row for row in rows if row['split'] in {'train','validation'}]
labels = sorted({row['item_type'] for row in rows if row['split']=='train'})
if any(row['item_type'] not in labels for row in rows):
    raise ValueError('Validation has a class absent from training.')
train_rows = [r for r in rows if r['split']=='train']
val_rows = [r for r in rows if r['split']=='validation']
if not train_rows or not val_rows or len(labels) < 2:
    raise ValueError('Not enough data to train and validate.')
print('Train:',len(train_rows),'validation:',len(val_rows),'classes:',labels)
processor = CLIPProcessor.from_pretrained(CHECKPOINT,revision=REVISION)
encoder = CLIPModel.from_pretrained(CHECKPOINT,revision=REVISION).cuda().eval()
for parameter in encoder.parameters(): parameter.requires_grad_(False)

def embed(records):
    vectors = []
    with torch.inference_mode():
        for start in range(0,len(records),BATCH_SIZE):
            images=[]
            for row in records[start:start+BATCH_SIZE]:
                path=(root/row['path']).resolve()
                if not path.is_relative_to(root.resolve()): raise ValueError('Unsafe path')
                with Image.open(path) as image: images.append(image.convert('RGB'))
            inputs = processor(images=images,return_tensors='pt')['pixel_values'].cuda()
            features=encoder.get_image_features(pixel_values=inputs)
            features=features/features.norm(dim=-1,keepdim=True)
            vectors.append(features.cpu().float())
            if start % (BATCH_SIZE*50)==0: print('Encoded',start+len(images),'/',len(records),flush=True)
    return torch.cat(vectors)

x_train, x_val = embed(train_rows), embed(val_rows)
y_train=torch.tensor([labels.index(r['item_type']) for r in train_rows])
y_val=torch.tensor([labels.index(r['item_type']) for r in val_rows])
# A modest nonlinear head; encoder remains frozen. Weights selected solely on validation macro F1.
head=nn.Sequential(nn.Linear(x_train.shape[1],HIDDEN),nn.ReLU(),nn.Dropout(DROPOUT),nn.Linear(HIDDEN,len(labels))).cuda()
optimizer=torch.optim.AdamW(head.parameters(),lr=0.001,weight_decay=0.01)
criterion=nn.CrossEntropyLoss()
dataset=torch.utils.data.TensorDataset(x_train,y_train)
generator=torch.Generator().manual_seed(SEED)
loader=torch.utils.data.DataLoader(dataset,batch_size=128,shuffle=True,generator=generator)
best_f1, best_state, best_epoch, stale = -1, None, 0, 0
history=[]
for epoch in range(1,EPOCHS+1):
    head.train(); total=0.0
    for x,y in loader:
        x,y=x.cuda(),y.cuda(); optimizer.zero_grad()
        loss=criterion(head(x),y); loss.backward(); optimizer.step()
        total+=loss.item()*len(y)
    head.eval()
    with torch.inference_mode(): logits=head(x_val.cuda()).cpu()
    pred=logits.argmax(dim=1).numpy(); truth=y_val.numpy()
    f1=f1_score(truth,pred,labels=list(range(len(labels))),average='macro',zero_division=0)
    accuracy=accuracy_score(truth,pred)
    entry={'epoch':epoch,'train_loss':total/len(dataset),'validation_macro_f1':f1,'validation_accuracy':accuracy}
    history.append(entry); print(entry,flush=True)
    if f1 > best_f1:
        best_f1,best_epoch,stale=f1,epoch,0
        best_state={key:value.detach().cpu().clone() for key,value in head.state_dict().items()}
    else:
        stale+=1
        if stale>=PATIENCE: break
head.load_state_dict(best_state); head.eval()
with torch.inference_mode(): logits=head(x_val.cuda()).cpu()
rankings=logits.topk(min(3,len(labels)),dim=1).indices.numpy()
truth=y_val.numpy(); predicted=rankings[:,0]
metrics={'split':'validation','examples':len(val_rows),'accuracy':accuracy_score(truth,predicted),
    'top_3_accuracy':float(np.mean([int(y in row) for y,row in zip(truth,rankings)])),
    'macro_f1':f1_score(truth,predicted,labels=list(range(len(labels))),average='macro',zero_division=0),
    'classification_report':classification_report(truth,predicted,labels=list(range(len(labels))),target_names=labels,output_dict=True,zero_division=0),
    'confusion_labels':labels,'confusion_matrix':confusion_matrix(truth,predicted,labels=list(range(len(labels)))).tolist(),
    'examples_by_source':dict(Counter(r['source_id'] for r in val_rows)), 'best_epoch':best_epoch, 'history':history}
config={'architecture':'CLIP frozen image encoder + linear-ReLU-dropout-linear classification head',
    'encoder':CHECKPOINT,'encoder_revision':REVISION,'embedding_normalization':'L2',
    'embedding_dim':x_train.shape[1],'hidden_dim':HIDDEN,'dropout':DROPOUT,'labels':labels,
    'seed':SEED,'selected_manifest_sha256':hashlib.sha256(manifest.read_bytes()).hexdigest(),
    'train_examples':len(train_rows),'validation_examples':len(val_rows),
    'limitations':['Experimental closed-set item-type classifier only.', 'Confidence is uncalibrated.',
        'Near duplicates and clothing grouping not fully verified.', 'Category strongly correlated with source.',
        'View selection is heuristic; no unseen seller-photo evaluation.', 'Attribute prediction is not supported.']}
OUT.mkdir(parents=True,exist_ok=False)
torch.save(best_state,OUT/'classification-head.pt')
(OUT/'model-config.json').write_text(json.dumps(config,indent=2))
(OUT/'validation-metrics.json').write_text(json.dumps(metrics,indent=2))
print('Validation metrics:',{k:metrics[k] for k in ('accuracy','top_3_accuracy','macro_f1','best_epoch')})
print('Saved:',OUT)
