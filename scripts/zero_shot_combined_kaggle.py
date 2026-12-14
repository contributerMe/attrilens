"""Zero-shot CLIP item-type baseline on validation only; no weights are trained."""
import json
from collections import Counter
import numpy as np
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from transformers import CLIPModel, CLIPProcessor
from huggingface_hub import HfApi

CHECKPOINT = 'openai/clip-vit-base-patch32'
BATCH_SIZE = 32
# root and selected come from the preprocessing cell. Use every supported item
# type as a candidate, so this is not given the correct category at inference.
labels = sorted({r['item_type'] for r in selected if r['split']=='train'})
validation = [r for r in selected if r['split']=='validation']
if not validation or any(r['item_type'] not in labels for r in validation):
    raise ValueError('Validation is empty or includes a type absent from train.')
if not torch.cuda.is_available():
    raise RuntimeError('Enable a Kaggle GPU for the baseline.')
revision = HfApi().model_info(CHECKPOINT).sha
processor = CLIPProcessor.from_pretrained(CHECKPOINT,revision=revision)
model = CLIPModel.from_pretrained(CHECKPOINT,revision=revision).cuda().eval()
prompts = [f'a photo of a {label}' for label in labels]
with torch.inference_mode():
    texts = processor(text=prompts,padding=True,return_tensors='pt').to('cuda')
    vectors = model.get_text_features(**texts)
    vectors = vectors / vectors.norm(dim=-1,keepdim=True)
    predicted, top3, truth = [], [], []
    for start in range(0,len(validation),BATCH_SIZE):
        batch = validation[start:start+BATCH_SIZE]
        photos = []
        for row in batch:
            with Image.open(root / row['path']) as photo:
                photos.append(photo.convert('RGB'))
        pixels = processor(images=photos,return_tensors='pt')['pixel_values'].cuda()
        features = model.get_image_features(pixel_values=pixels)
        features = features / features.norm(dim=-1,keepdim=True)
        rankings = (features @ vectors.T).topk(min(3,len(labels)),dim=1).indices.cpu().tolist()
        predicted.extend(labels[order[0]] for order in rankings)
        top3.extend([[labels[index] for index in order] for order in rankings])
        truth.extend(row['item_type'] for row in batch)
        if start % (BATCH_SIZE*20)==0:
            print('Evaluated',start+len(batch),'/',len(validation))
result = {'dataset':'attrilens-combined-v0','checkpoint':CHECKPOINT,'checkpoint_revision':revision,
          'split':'validation','candidate_labels':labels,'examples':len(truth),
          'accuracy':accuracy_score(truth,predicted),
          'top_3_accuracy':float(np.mean([t in options for t,options in zip(truth,top3)])),
          'macro_f1':f1_score(truth,predicted,labels=labels,average='macro',zero_division=0),
          'classification_report':classification_report(truth,predicted,labels=labels,output_dict=True,zero_division=0),
          'confusion_labels':labels,'confusion_matrix':confusion_matrix(truth,predicted,labels=labels).tolist(),
          'examples_by_source':dict(Counter(r['source_id'] for r in validation)),
          'limitations':['Single heuristic-selected image per item; not verified best view.',
             'Class choices are closed set; no unfamiliar-item rejection or calibrated probabilities.',
             'Dataset has source-category shortcuts and unverified groupings; near duplicates not checked.',
             'No color, pattern or other attribute targets evaluated.']}
(OUTPUT_ROOT/'baseline-validation.json').write_text(json.dumps(result,indent=2,ensure_ascii=False))
print(json.dumps({k:v for k,v in result.items() if k not in {'classification_report','confusion_matrix'}},indent=2))
print('Detailed report:', OUTPUT_ROOT/'baseline-validation.json')
