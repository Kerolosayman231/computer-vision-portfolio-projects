"""Builds notebooks/tier3_kaggle.ipynb: a standalone Kaggle notebook that carries the Tier 3
code inside it (base64 tar) and trains #13, #14, #17 and #18 one after another on a GPU."""

import base64
import io
import json
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DIRS = ["t3_common", "t3_13_leaf_disease", "t3_14_arabic_ocr", "t3_17_crowd_density", "t3_18_chest_xray"]

buf = io.BytesIO()
with tarfile.open(fileobj=buf, mode="w:gz") as tar:
    for d in DIRS:
        for f in sorted((ROOT / d).rglob("*.py")):
            if "tests" not in f.parts:
                tar.add(f, arcname=str(f.relative_to(ROOT)))
payload = base64.b64encode(buf.getvalue()).decode()


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s}


def code(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}


cells = [
    md("# CSE381 – Tier 3 projects: training run\n\n"
       "Trains four projects one after another and saves everything to **/kaggle/working/results_tier3.zip**.\n\n"
       "**Before running:** Settings → Accelerator → **GPU T4 x2** (or P100), Internet **on**.\n"
       "Add these four datasets with **+ Add Input**:\n\n"
       "| Project | Search for | Dataset |\n|---|---|---|\n"
       "| #13 Leaf disease | `plantvillage dataset` | abdallahalidev/plantvillage-dataset |\n"
       "| #14 Arabic letters | `ahcd1` | mloey1/ahcd1 |\n"
       "| #17 Crowd density | `shanghaitech` | tthien/shanghaitech |\n"
       "| #18 Chest X-ray | `chest xray pneumonia` | paultimothymooney/chest-xray-pneumonia |\n\n"
       "Then **Run All**. Any project whose dataset is missing is skipped, so the others still run. "
       "Expected time on a T4: about 1.5–2 hours in total."),
    code("import base64, io, tarfile, os, sys, json, time, traceback, shutil\n"
         f"PAYLOAD = '{payload}'\n"
         "WORK = '/kaggle/working/code'\n"
         "shutil.rmtree(WORK, ignore_errors=True); os.makedirs(WORK)\n"
         "tarfile.open(fileobj=io.BytesIO(base64.b64decode(PAYLOAD)), mode='r:gz').extractall(WORK, filter='data')\n"
         "for d in ['', 't3_13_leaf_disease', 't3_14_arabic_ocr', 't3_17_crowd_density', 't3_18_chest_xray']:\n"
         "    sys.path.insert(0, os.path.join(WORK, d))\n"
         "import torch; print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE - turn on the GPU accelerator!')"),
    code("from pathlib import Path\n"
         "INPUT = Path('/kaggle/input')\n"
         "def walk(max_depth=6):\n"
         "    for dirpath, dirnames, filenames in os.walk(INPUT):\n"
         "        depth = len(Path(dirpath).relative_to(INPUT).parts)\n"
         "        if depth >= max_depth: dirnames[:] = []\n"
         "        dirnames[:] = [d for d in dirnames if d != '__MACOSX']\n"
         "        yield Path(dirpath), dirnames, filenames\n"
         "found = {}\n"
         "for p, dirs, files in walk():\n"
         "    low = {d.lower() for d in dirs}\n"
         "    if 'leaf' not in found and ('color' in low or 'tomato___healthy' in low): found['leaf'] = p\n"
         "    if 'ahcd' not in found and any('trainimages' in f.lower() for f in files): found['ahcd'] = p\n"
         "    if 'crowd' not in found and any(d.startswith('part_b') for d in low): found['crowd'] = p\n"
         "    if 'xray' not in found and {'train', 'test'} <= low and (p / 'train' / 'PNEUMONIA').is_dir(): found['xray'] = p\n"
         "print(json.dumps({k: str(v) for k, v in found.items()}, indent=1))\n"
         "missing = {'leaf', 'ahcd', 'crowd', 'xray'} - set(found)\n"
         "print('MISSING:', missing or 'none')"),
    code("OUT = Path('/kaggle/working/results'); OUT.mkdir(exist_ok=True)\n"
         "summary = {}\n"
         "def job(name, fn):\n"
         "    t0 = time.time(); print(f'\\n===== {name} =====', flush=True)\n"
         "    try:\n"
         "        r = fn(); summary[name] = {'ok': True, 'minutes': round((time.time() - t0) / 60, 1)}\n"
         "    except Exception as e:\n"
         "        traceback.print_exc(); summary[name] = {'ok': False, 'error': repr(e)}\n"
         "    (OUT / 'summary.json').write_text(json.dumps(summary, indent=2))\n"
         "    torch.cuda.empty_cache()\n"
         "log = lambda r: print(r, flush=True)"),
    code("from leaf import pipeline as leaf\n"
         "if 'leaf' in found:\n"
         "    job('t3_13_leaf_disease', lambda: leaf.run(found['leaf'], OUT / 't3_13_leaf_disease', 'efficientnet_b0',\n"
         "        epochs_head=2, epochs_ft=4, max_per_class=1000, knn_per_class=150, batch=64, workers=4, log=log))"),
    code("from ahcd import pipeline as ahcd\n"
         "if 'ahcd' in found:\n"
         "    job('t3_14_arabic_ocr', lambda: ahcd.run(found['ahcd'], OUT / 't3_14_arabic_ocr', epochs_cnn=25, epochs_resnet=12,\n"
         "        n_words=500, log=log))"),
    code("from crowd import pipeline as crowd\n"
         "if 'crowd' in found:\n"
         "    job('t3_17_crowd_density', lambda: crowd.run(found['crowd'], OUT / 't3_17_crowd_density', part='B', epochs=80,\n"
         "        crop=384, batch=8, log=log))"),
    code("from cxr import pipeline as cxr\n"
         "if 'xray' in found:\n"
         "    job('t3_18_chest_xray', lambda: cxr.run(found['xray'], OUT / 't3_18_chest_xray', 'efficientnet_b0',\n"
         "        epochs_head=2, epochs_ft=6, batch=32, workers=4, log=log))"),
    code("print(json.dumps(summary, indent=2))\n"
         "MODELS = Path('/kaggle/working/models'); MODELS.mkdir(exist_ok=True)\n"
         "for f in OUT.rglob('best.pt'):\n"
         "    shutil.move(str(f), MODELS / f'{f.parent.name}.pt')  # weights are large: zipped separately\n"
         "shutil.make_archive('/kaggle/working/results_tier3', 'zip', OUT)\n"
         "shutil.make_archive('/kaggle/working/models_tier3', 'zip', MODELS)\n"
         "print('Send back results_tier3.zip (small). models_tier3.zip is only needed for the demos.')"),
]
nb = {"cells": cells, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
(ROOT / "notebooks" / "tier3_kaggle.ipynb").write_text(json.dumps(nb, indent=1))
print("wrote", len(payload) // 1024, "KB of embedded code")
