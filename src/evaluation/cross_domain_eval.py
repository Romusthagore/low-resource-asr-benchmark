"""Cross-domain evaluation for AfriHuBERT checkpoints.

Given a model already fine-tuned on one domain/language (e.g.
afrihubert_base trained on Fleurs/Gusii), evaluate that exact
checkpoint on the TEST split of every other domain for the same
language (Fleurs, Culture, Health, Agriculture, ...), to measure
cross-domain generalization.

Reuses the training script's own preprocessing (collate_batch,
prepare_examples, evaluate_model) and the run's own saved
vocabulary.json, so numbers are directly comparable to the
in-domain metrics already logged during training. The checkpoint's
output head size is fixed to that original vocabulary -- we must
NOT rebuild a vocabulary from the new domain's text.

Usage:
    python -m src.evaluation.cross_domain_eval \
        --model afrihubert_base --train-domain fleurs --lang gusii

    # Evaluate against a custom list/subset of domains:
    python -m src.evaluation.cross_domain_eval \
        --model afrihubert_large --train-domain health --lang kamba \
        --domains fleurs culture

Output: a small table printed to stdout, plus a JSON file written
next to the checkpoint (outputs/<model>/<train-domain>/<lang>/run_001/
cross_domain_eval.json) unless --output-json is given explicitly.
"""

import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn
import yaml

from src.data.loaders import load_dataset_with_splits
from src.models.afrihubert import load_afrihubert
from src.finetuning.afrihubert_train import (
    AfriHuBERTCTC,
    prepare_examples,
    evaluate_model,
)


OUTPUTS_ROOT = Path(
    "/network/scratch/a/ahomagnr/low-resource-asr-benchmark/outputs"
)

DATASET_ROOT = Path("/network/scratch/a/ahomagnr/DDD")

DOMAIN_DIR_NAMES = {
    "fleurs": "DDD-Kenya-Fleurs",
    "culture": "DDD-Kenya-Culture",
    "health": "DDD-Kenya-Health",
    "agriculture": "DDD-Kenya-Agriculture",
    "conversation": "DDD-Kenya-Conversational",
}

LANG_DIR_NAMES = {
    "gusii": "Gusii",
    "kamba": "Kamba",
    "luhya": "Luhya",
    "somali": "Somali",
}

ALL_DOMAINS = ["fleurs", "culture", "health", "agriculture"]


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate a trained AfriHuBERT checkpoint on the test "
            "split of every domain for a given language."
        )
    )
    parser.add_argument(
        "--model",
        required=True,
        choices=["afrihubert_base", "afrihubert_large", "afrihubert_xlarge"],
        help="Which AfriHuBERT size the checkpoint was trained with.",
    )
    parser.add_argument(
        "--train-domain",
        required=True,
        help=(
            "Domain the checkpoint was trained on (e.g. fleurs, "
            "culture, health, agriculture). Used to locate the run "
            "directory: outputs/<model>/<train-domain>/<lang>/run_001"
        ),
    )
    parser.add_argument(
        "--lang",
        required=True,
        choices=sorted(LANG_DIR_NAMES.keys()),
        help="Language the checkpoint was trained on (lowercase).",
    )
    parser.add_argument(
        "--run",
        default="run_001",
        help="Run subdirectory name (default: run_001).",
    )
    parser.add_argument(
        "--domains",
        nargs="+",
        default=None,
        help=(
            "Which domains to evaluate against (default: all of "
            f"{ALL_DOMAINS})."
        ),
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help=(
            "Eval batch size, overriding the run's own "
            "test_batch_size from config.yaml."
        ),
    )
    parser.add_argument(
        "--output-json",
        default=None,
        help=(
            "Where to write the results JSON. Defaults to "
            "cross_domain_eval.json inside the run directory."
        ),
    )
    return parser.parse_args()


def resolve_run_dir(model, train_domain, lang, run):
    run_dir = OUTPUTS_ROOT / model / train_domain / lang / run
    if not run_dir.is_dir():
        raise FileNotFoundError(f"Run directory not found: {run_dir}")
    return run_dir


def load_run_artifacts(run_dir, device):
    config_path = run_dir / "config.yaml"
    vocab_path = run_dir / "vocabulary.json"
    checkpoint_path = run_dir / "best_model.pt"

    for path in (config_path, vocab_path, checkpoint_path):
        if not path.is_file():
            raise FileNotFoundError(f"Missing expected run artifact: {path}")

    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    with open(vocab_path, "r", encoding="utf-8") as f:
        vocabulary = json.load(f)

    encoder, _ = load_afrihubert(
        model_name=config["model_name"],
        device=device,
        torch_dtype="float32",
    )

    model = AfriHuBERTCTC(
        encoder=encoder,
        vocab_size=len(vocabulary),
    ).to(device)

    state_dict = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True,
    )
    model.load_state_dict(state_dict)
    model.eval()

    return model, config, vocabulary


def resolve_dataset_path(domain, lang):
    if domain not in DOMAIN_DIR_NAMES:
        raise ValueError(
            f"Unknown domain {domain!r}. Known domains: "
            f"{sorted(DOMAIN_DIR_NAMES)}"
        )
    return DATASET_ROOT / DOMAIN_DIR_NAMES[domain] / LANG_DIR_NAMES[lang]


def load_test_examples(domain, lang, config):
    dataset_path = resolve_dataset_path(domain, lang)
    if not dataset_path.is_dir():
        raise FileNotFoundError(
            f"Dataset not found for domain={domain!r} lang={lang!r}: "
            f"{dataset_path}"
        )

    dataset = load_dataset_with_splits(
        str(dataset_path),
        audio_column=config.get("audio_column", "audio"),
    )

    if "test" not in dataset:
        raise RuntimeError(
            f"No 'test' split found for {dataset_path}. "
            f"Available splits: {list(dataset.keys())}"
        )

    text_column = config.get("text_column", "sentence")

    return prepare_examples(
        dataset["test"],
        config["max_audio_length"],
        text_column,
    )


def main():
    args = parse_args()
    domains = args.domains or ALL_DOMAINS

    device = "cuda" if torch.cuda.is_available() else "cpu"

    run_dir = resolve_run_dir(args.model, args.train_domain, args.lang, args.run)
    print(f"Run directory: {run_dir}")

    model, config, vocabulary = load_run_artifacts(run_dir, device)
    print(f"Loaded checkpoint. Vocabulary size: {len(vocabulary)}")
    print(f"Underlying model_name: {config['model_name']}")

    batch_size = args.batch_size or config.get("test_batch_size", 2)

    ctc_loss = nn.CTCLoss(
        blank=config.get("blank_index", 0),
        zero_infinity=True,
    )

    results = {}

    for domain in domains:
        print(f"\n=== Evaluating on {domain} test set ===")
        try:
            test_examples = load_test_examples(domain, args.lang, config)
        except (FileNotFoundError, RuntimeError) as e:
            print(f"  Skipping {domain}: {e}")
            results[domain] = {"error": str(e)}
            continue

        print(f"  Test examples: {len(test_examples)}")

        metrics = evaluate_model(
            model=model,
            eval_examples=test_examples,
            vocabulary=vocabulary,
            batch_size=batch_size,
            device=device,
            ctc_loss=ctc_loss,
        )

        metrics["num_examples"] = len(test_examples)
        results[domain] = metrics

        print(
            f"  WER: {metrics['wer']:.4f} - CER: {metrics['cer']:.4f} "
            f"- eval_loss: {metrics['eval_loss']:.4f}"
        )

    print("\n========== SUMMARY ==========")
    print(
        f"Model: {args.model} | Trained on: {args.train_domain} | "
        f"Lang: {args.lang}"
    )
    print(f"{'domain':<14}{'WER':<10}{'CER':<10}{'n':<8}")
    for domain in domains:
        r = results.get(domain, {})
        if "error" in r:
            print(f"{domain:<14}{'N/A':<10}{'N/A':<10}{'-':<8}")
        else:
            print(
                f"{domain:<14}{r['wer']:<10.4f}{r['cer']:<10.4f}"
                f"{r['num_examples']:<8}"
            )

    output_json = (
        Path(args.output_json)
        if args.output_json
        else run_dir / "cross_domain_eval.json"
    )
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(
            {
                "model": args.model,
                "train_domain": args.train_domain,
                "lang": args.lang,
                "results": results,
            },
            f,
            indent=2,
        )
    print(f"\nResults written to {output_json}")


if __name__ == "__main__":
    main()
