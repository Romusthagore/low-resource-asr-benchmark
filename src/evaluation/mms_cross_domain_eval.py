"""Evaluation sur le test des modeles MMS (adaptateur + tete CTC)."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml
from jiwer import cer, wer
from safetensors.torch import load_file
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

from src.data.loaders import load_dataset_with_splits
from src.evaluation.cross_domain_eval import resolve_dataset_path
from src.finetuning.afrihubert_train import prepare_examples
from src.finetuning.mms_train import normalize

ROOT = Path("/network/scratch/a/ahomagnr/low-resource-asr-benchmark/outputs/mms")
DOMAINS = ["fleurs", "culture", "health", "agriculture"]


def load_model(best_dir, device):
    processor = Wav2Vec2Processor.from_pretrained(str(best_dir))
    model, info = Wav2Vec2ForCTC.from_pretrained(
        str(best_dir), output_loading_info=True
    )
    for key in ("missing_keys", "mismatched_keys"):
        if info[key]:
            raise RuntimeError(f"{key}: {list(info[key])[:5]}")

    # Les poids charges doivent etre ceux de l'adaptateur sauvegarde.
    files = sorted(best_dir.glob("adapter.*.safetensors"))
    if not files:
        raise RuntimeError(f"Aucun adaptateur dans {best_dir}")
    state = model.state_dict()
    adapter = load_file(str(files[0]))
    for name, value in adapter.items():
        if name not in state or not torch.equal(state[name].cpu(), value):
            raise RuntimeError(f"Adaptateur mal charge: {name}")
    print(f"Modele verifie: {len(adapter)} tenseurs ({files[0].name})", flush=True)

    return model.to(device).eval(), processor


@torch.no_grad()
def transcribe(model, processor, audios, device):
    batch = processor(
        audios, sampling_rate=16000, padding=True, return_tensors="pt"
    ).to(device)
    with torch.autocast(device.type, dtype=torch.float16,
                        enabled=device.type == "cuda"):
        logits = model(**batch).logits
    lengths = model._get_feat_extract_output_lengths(
        batch["attention_mask"].sum(-1)
    )
    ids = logits.argmax(-1).cpu()
    return [
        processor.decode(row[: int(n)]) for row, n in zip(ids, lengths)
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-domain", required=True)
    parser.add_argument("--lang", required=True)
    parser.add_argument("--run", default="run_001")
    parser.add_argument("--domains", nargs="+", default=DOMAINS)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--config", default="configs/mms.yaml")
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    text_column = cfg.get("text_column", "transcripts")
    max_length = cfg.get("max_audio_length", 30.0)

    if args.train_domain == "all":
        run_dir = ROOT / f"all_{args.lang}" / args.run
    else:
        run_dir = ROOT / args.train_domain / args.lang / args.run

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"{run_dir} | {device}", flush=True)
    model, processor = load_model(run_dir / "best", device)

    suffix = f"_limit{args.limit}" if args.limit else ""
    results = {}

    for domain in args.domains:
        path = resolve_dataset_path(domain, args.lang)
        dataset = load_dataset_with_splits(str(path))["test"]
        examples = prepare_examples(dataset, max_length, text_column)
        total = len(examples)
        if args.limit:
            total = min(total, args.limit)
        print(f"[{domain}] {total} exemples", flush=True)

        refs, hyps = [], []
        pred_path = run_dir / f"predictions_{domain}{suffix}.jsonl"
        with open(pred_path, "w", encoding="utf-8") as out:
            for start in range(0, total, args.batch_size):
                stop = min(start + args.batch_size, total)
                items = [examples[i] for i in range(start, stop)]
                audios = [
                    np.asarray(x["audio"], dtype=np.float32) for x in items
                ]
                decoded = transcribe(model, processor, audios, device)
                for item, text in zip(items, decoded):
                    ref = normalize(item["sentence"])
                    if not ref:
                        continue
                    hyp = normalize(text)
                    refs.append(ref)
                    hyps.append(hyp)
                    out.write(json.dumps(
                        {"reference": item["sentence"], "prediction": text},
                        ensure_ascii=False) + "\n")

        results[domain] = {
            "wer": wer(refs, hyps),
            "cer": cer(refs, hyps),
            "num_examples": len(refs),
        }
        print(f"[{domain}] {results[domain]}", flush=True)

        # Sauvegarde apres chaque domaine.
        output = run_dir / f"cross_domain_eval{suffix}.json"
        with open(output, "w", encoding="utf-8") as f:
            json.dump(
                {"model": "mms", "train_domain": args.train_domain,
                 "lang": args.lang, "run": args.run, "results": results},
                f, indent=2)

    print(f"Termine: {output}", flush=True)


if __name__ == "__main__":
    main()
