"""Evaluation sur le test des modeles Wav2Vec2-BERT (CTC)."""

import argparse
import json
from pathlib import Path

import torch
import yaml
from transformers import SeamlessM4TFeatureExtractor

from src.data.loaders import load_dataset_with_splits
from src.evaluation.cross_domain_eval import resolve_dataset_path
from src.evaluation.metrics import compute_asr_metrics, decode_ctc_predictions
from src.finetuning.afrihubert_train import prepare_examples
from src.models.w2v_bert import load_w2v_bert_ctc

ROOT = Path("/network/scratch/a/ahomagnr/low-resource-asr-benchmark/outputs/w2v_bert")
DOMAINS = ["fleurs", "culture", "health", "agriculture"]


def load_trained(run_dir, device):
    """Reconstruit le modele puis charge les poids de best_model.pt."""
    config = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
    vocabulary = json.loads(
        (run_dir / "vocabulary.json").read_text(encoding="utf-8")
    )
    extractor = SeamlessM4TFeatureExtractor.from_pretrained(config["model_name"])
    model, _ = load_w2v_bert_ctc(
        model_name=config["model_name"],
        vocab_size=len(vocabulary),
        blank_token_id=config["blank_index"],
        device=str(device),
    )
    state = torch.load(
        run_dir / "best_model.pt", map_location="cpu", weights_only=True
    )
    model.load_state_dict(state)  # strict : toute cle manquante est une erreur
    print(f"Modele charge, vocabulaire {len(vocabulary)}", flush=True)
    return model.eval(), extractor, vocabulary, config


@torch.no_grad()
def transcribe(model, extractor, id_to_token, items, device):
    if any(x["sampling_rate"] != 16000 for x in items):
        raise ValueError("Audio attendu a 16 kHz")
    features = extractor(
        [x["audio"] for x in items],
        sampling_rate=16000,
        padding=True,
        return_attention_mask=True,
        return_tensors="pt",
    )
    mask = features["attention_mask"].to(device)
    logits = model(
        input_features=features["input_features"].to(device),
        attention_mask=mask,
    ).logits
    lengths = model._get_feat_extract_output_lengths(mask.sum(dim=-1)).long()
    lengths = lengths.clamp(max=logits.shape[1])
    return decode_ctc_predictions(logits, lengths, id_to_token)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-domain", required=True)
    parser.add_argument("--lang", required=True)
    parser.add_argument("--run", default="run_001")
    parser.add_argument("--domains", nargs="+", default=DOMAINS)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    if args.train_domain == "all":
        run_dir = ROOT / f"all_{args.lang}" / args.run
    else:
        run_dir = ROOT / args.train_domain / args.lang / args.run

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"{run_dir} | {device}", flush=True)
    model, extractor, vocabulary, config = load_trained(run_dir, device)
    id_to_token = {v: k for k, v in vocabulary.items()}

    suffix = f"_limit{args.limit}" if args.limit else ""
    results = {}

    for domain in args.domains:
        path = resolve_dataset_path(domain, args.lang)
        dataset = load_dataset_with_splits(str(path))["test"]
        examples = prepare_examples(
            dataset, config["max_audio_length"], config["text_column"]
        )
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
                decoded = transcribe(
                    model, extractor, id_to_token, items, device
                )
                for item, text in zip(items, decoded):
                    refs.append(item["sentence"])
                    hyps.append(text)
                    out.write(json.dumps(
                        {"reference": item["sentence"], "prediction": text},
                        ensure_ascii=False) + "\n")

        results[domain] = {
            **compute_asr_metrics(refs, hyps),
            "num_examples": len(refs),
        }
        print(f"[{domain}] {results[domain]}", flush=True)

        # Sauvegarde apres chaque domaine.
        output = run_dir / f"cross_domain_eval{suffix}.json"
        with open(output, "w", encoding="utf-8") as f:
            json.dump(
                {"model": "w2v_bert", "train_domain": args.train_domain,
                 "lang": args.lang, "run": args.run,
                 "training_finished": (run_dir / "model.pt").exists(),
                 "results": results},
                f, indent=2)

    print(f"Termine: {output}", flush=True)


if __name__ == "__main__":
    main()
