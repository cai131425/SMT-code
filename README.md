# SMT Code

This repository does not include downloaded pretrained models, generated samples, checkpoints, virtual environments, or IDE cache files. Those files are large and can be recreated locally.

## What Was Removed

The following files/directories are intentionally excluded from Git:

- `huggingface/`
- `**/chinese_wwm_ext_pytorch/`
- `**/output/`
- `**/model/`, `**/model2/`, `**/model3/`
- `*.bin`, `*.h5`, `*.msgpack`, `*.safetensors`, `*.pt`, `*.pth`, `*.ckpt`
- `.venv/`, `.idea/`, `__pycache__/`, `__MACOSX/`, `.DS_Store`

## Download Pretrained Models

Install the Hugging Face downloader first:

```bash
pip install huggingface_hub
```

Then run this command from the repository root:

```bash
python scripts/download_models.py
```

The script downloads:

- `google-bert/bert-base-chinese` into `Chinese-SMT-Classification(BERT)/Chinese-SMT-Classification(BERT)/Chinese-Takeaway-Review-Text-Classification-main/chinese_wwm_ext_pytorch`
- `hfl/chinese-roberta-wwm-ext-large` into `Chinese-SMT-Classification(RoBERTa)/Chinese-SMT-Classification(RoBERTa)/Chinese-Takeaway-Review-Text-Classification-main/chinese_wwm_ext_pytorch`

These paths match the local `BertModel.from_pretrained("./chinese_wwm_ext_pytorch")` calls used by the classification projects.

## Generated Files

The NER projects generate `output/train_sample*.txt`, `output/test_sample*.txt`, `output/vocab*.txt`, `output/label*.txt`, and model checkpoints under `output/model*`. Run the corresponding data processing and training scripts to recreate them.

The classification projects save trained models under `model/` and evaluation/chart outputs under `result/` and `charts/`. These are also generated locally and are not stored in Git.

## Uploading to GitHub

If this repository previously committed large model files, simply deleting them from the working tree is not enough because `.git` still contains the old large objects. The cleanest option is to delete the old `.git` directory after cleaning, then run:

```bash
git init
git add .
git commit -m "Initial clean upload"
```
