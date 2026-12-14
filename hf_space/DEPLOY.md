# Deploying the playground to HF Spaces

This puts `app.py` on a free CPU Space at `https://<you>-tinystories-lm.hf.space`, which can be
embedded in a page with an iframe. The model is 28,924,416 parameters (counted from
`checkpoint_100000.pt`).

## Prerequisites
- A Hugging Face account (https://huggingface.co/join)
- `checkpoint_100000.pt`, `vocab.json` and `merges.txt` from training

## 1. Strip the optimizer state (optional)
The training checkpoint also holds AdamW's two moment buffers, so it's about 3x the size of the
weights. Inference only needs the weights:

```sh
python -c "import torch; c=torch.load('checkpoint_100000.pt', map_location='cpu'); torch.save(c['model'] if 'model' in c else c, 'model.pt')"
```

That takes it from 347 MB to about 116 MB (28,924,416 fp32 weights).

## 2. Create the Space
At https://huggingface.co/new-space: name it `tinystories-lm`, SDK **Gradio**, hardware
**CPU basic (free)**, visibility **Public**. Note the git URL it gives you.

## 3. Fill the Space repo
From the project root:

```sh
git clone https://huggingface.co/spaces/<you>/tinystories-lm
cd tinystories-lm

# app + model code (the student/ package is imported by app.py)
cp ../app.py .
cp -r ../student .

# Space config + deps (these versions live in hf_space/)
cp ../hf_space/README.md .
cp ../hf_space/requirements.txt .

# model files in a model/ dir (app.py auto-loads model/{model.pt,vocab.json,merges.txt})
mkdir -p model
cp /path/to/model.pt model/model.pt
cp /path/to/vocab.json model/vocab.json
cp /path/to/merges.txt model/merges.txt
```

## 4. Push (model.pt goes through Git LFS)
```sh
git lfs install
git lfs track "model/*.pt"
git add .gitattributes app.py student model README.md requirements.txt
git commit -m "TinyStories LM playground"
git push
```

The Space builds on push and is live at `https://huggingface.co/spaces/<you>/tinystories-lm`
once it turns green.

## 5. Embed it
Use the direct app URL in the iframe:

```html
<iframe
  src="https://<you>-tinystories-lm.hf.space"
  width="100%" height="640" frameborder="0"></iframe>
```

Free Spaces sleep after a while without traffic, so the first load after that is slow.

## Notes
- No arguments needed on Spaces: `app.py` sees `SPACE_ID` and loads from `model/`.
- To point at differently named files, set the Space variables `MODEL_CKPT`, `VOCAB_JSON`, `MERGES_TXT`.
