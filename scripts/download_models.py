from pathlib import Path

from huggingface_hub import snapshot_download


ROOT = Path(__file__).resolve().parents[1]

MODELS = {
    "bert": {
        "repo_id": "google-bert/bert-base-chinese",
        "targets": [
            ROOT
            / "Chinese-SMT-Classification(BERT)"
            / "Chinese-SMT-Classification(BERT)"
            / "Chinese-Takeaway-Review-Text-Classification-main"
            / "chinese_wwm_ext_pytorch",
        ],
    },
    "roberta": {
        "repo_id": "hfl/chinese-roberta-wwm-ext-large",
        "targets": [
            ROOT
            / "Chinese-SMT-Classification(RoBERTa)"
            / "Chinese-SMT-Classification(RoBERTa)"
            / "Chinese-Takeaway-Review-Text-Classification-main"
            / "chinese_wwm_ext_pytorch",
        ],
    },
}


def download_model(name: str) -> None:
    spec = MODELS[name]
    for target in spec["targets"]:
        target.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {spec['repo_id']} -> {target}")
        snapshot_download(
            repo_id=spec["repo_id"],
            local_dir=target,
            local_dir_use_symlinks=False,
            ignore_patterns=[
                "*.h5",
                "*.msgpack",
                "*.safetensors",
                "tf_model.*",
                "flax_model.*",
            ],
        )


def main() -> None:
    for name in MODELS:
        download_model(name)


if __name__ == "__main__":
    main()
