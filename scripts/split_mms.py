"""Deplace le chargement du modele MMS vers src/models/mms.py."""
import ast
import shutil
from pathlib import Path

TRAIN = Path("src/finetuning/mms_train.py")
EVAL = Path("src/evaluation/mms_cross_domain_eval.py")
MODEL = Path("src/models/mms.py")

HEADER = '''"""Chargement et sauvegarde du modele MMS (adaptateur + tete CTC)."""

import json

import torch
import torch.nn as nn
from safetensors.torch import load_file, save_file
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor
'''


def extract(code, names):
    """Retire les fonctions demandees; renvoie (reste, fonctions)."""
    lines = code.splitlines(keepends=True)
    nodes = {n.name: n for n in ast.parse(code).body
             if isinstance(n, ast.FunctionDef)}
    missing = [n for n in names if n not in nodes]
    if missing:
        raise SystemExit(f"Fonctions introuvables: {missing}. Rien modifie.")
    blocks, drop = [], set()
    for name in names:
        node = nodes[name]
        first = min([node.lineno] + [d.lineno for d in node.decorator_list])
        blocks.append("".join(lines[first - 1:node.end_lineno]))
        drop.update(range(first - 1, node.end_lineno))
    rest = "".join(l for i, l in enumerate(lines) if i not in drop)
    while "\n\n\n\n" in rest:
        rest = rest.replace("\n\n\n\n", "\n\n\n")
    return rest, blocks


def add_import(code, statement):
    imports = [n for n in ast.parse(code).body
               if isinstance(n, (ast.Import, ast.ImportFrom))]
    lines = code.splitlines(keepends=True)
    lines.insert(imports[-1].end_lineno, statement + "\n")
    return "".join(lines)


if MODEL.exists():
    raise SystemExit(f"{MODEL} existe deja. Rien modifie.")

train, train_blocks = extract(
    TRAIN.read_text(encoding="utf-8"),
    ["initialize_mms", "save_and_verify_adapter"],
)
evaluation, eval_blocks = extract(
    EVAL.read_text(encoding="utf-8"), ["load_model"]
)
loader = eval_blocks[0].replace("def load_model(", "def load_mms_trained(")
model = HEADER + "\n\n" + "\n\n".join(train_blocks + [loader])

for unused in ["import torch.nn as nn\n",
               "from safetensors.torch import save_file, load_file\n",
               "    Wav2Vec2ForCTC,\n"]:
    train = train.replace(unused, "", 1)
for unused in ["from safetensors.torch import load_file\n",
               "from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor\n"]:
    evaluation = evaluation.replace(unused, "", 1)

train = add_import(
    train,
    "from src.models.mms import initialize_mms, save_and_verify_adapter",
)
evaluation = add_import(
    evaluation,
    "from src.models.mms import load_mms_trained as load_model",
)

outputs = {MODEL: model, TRAIN: train, EVAL: evaluation}
for path, code in outputs.items():
    compile(code, str(path), "exec")
for path in (TRAIN, EVAL):
    shutil.copy(path, f"{path}.bak_split")
for path, code in outputs.items():
    path.write_text(code, encoding="utf-8")
    print(f"{path}: {len(code.splitlines())} lignes")
print("Separation OK")
