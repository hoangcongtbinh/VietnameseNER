from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parent.parent
PYTHON_EXE = sys.executable

RUNS = [
    "bilstm_crf",
    "bilstm_word_baseline",
    "bilstm_no_char",
    "bilstm_no_crf",
    "bilstm_char_bilstm",
    "bilstm_syllable",
    "bilstm_lr_0003",
    "bilstm_hidden_128",
    "bilstm_dropout_05",
]


def main() -> None:
    for idx, run_name in enumerate(RUNS, start=1):
        metrics_path = ROOT / "checkpoints" / run_name / "metrics.json"
        with open(metrics_path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        hist = payload.get("history", [])
        if hist and "dev_precision" in hist[0]:
            print(f"[{idx}/{len(RUNS)}] Skipping {run_name} (already has dev_precision & dev_recall)", flush=True)
            continue
        cfg = payload["cfg"]

        cfg.setdefault("train", {})
        cfg["train"]["use_wandb"] = True
        cfg["train"].setdefault("wandb_project", "vietnamese-ner")
        cfg["train"]["wandb_run_name"] = run_name
        cfg["train"]["out_dir"] = f"checkpoints/{run_name}"

        print(f"\n============================================================", flush=True)
        print(f"[{idx}/{len(RUNS)}] Starting run: {run_name}", flush=True)
        print(f"============================================================", flush=True)

        with tempfile.NamedTemporaryFile(
            mode="w", suffix=f"_{run_name}.yaml", delete=False, encoding="utf-8"
        ) as tmp:
            yaml.safe_dump(cfg, tmp, allow_unicode=True, sort_keys=False)
            tmp_path = Path(tmp.name)

        try:
            proc = subprocess.run(
                [PYTHON_EXE, str(ROOT / "scripts" / "train_bilstm.py"), "--config", str(tmp_path)],
                cwd=str(ROOT),
                check=True,
            )
            print(f"[{idx}/{len(RUNS)}] Finished {run_name} (exit={proc.returncode})", flush=True)
        finally:
            tmp_path.unlink(missing_ok=True)

    print("\nALL 9 ABLATION RUNS COMPLETED SUCCESSFULLY!", flush=True)


if __name__ == "__main__":
    main()
