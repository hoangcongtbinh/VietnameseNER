"""Bộ điều phối chạy hàng loạt kịch bản NER (Ablation, Word/Syllable, Grid Tuning).

Hỗ trợ chống lặp 2 tầng:
  1. Tầng kịch bản: tự bỏ qua (SKIP) kịch bản đã có đủ best.pt + test_pred.tsv + metrics.json
     và khớp config_hash (trừ khi truyền --force hoặc --rerun-stale).
  2. Tầng epoch: nếu kịch bản đang chạy dở (có latest.pt), tự truyền --resume để train tiếp.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import itertools
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import yaml

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

VOLATILE_TRAIN_KEYS = {
    "use_wandb",
    "wandb_project",
    "wandb_entity",
    "wandb_group",
    "wandb_run_name",
    "wandb_tags",
}


def set_nested(cfg: Dict[str, Any], dotted_key: str, value: Any) -> None:
    """Ghi đè giá trị theo đường dẫn dạng 'model.dropout' hoặc 'train.lr'."""
    parts = dotted_key.split(".")
    cur = cfg
    for part in parts[:-1]:
        if part not in cur or not isinstance(cur[part], dict):
            cur[part] = {}
        cur = cur[part]
    cur[parts[-1]] = value


def _format_grid_token(dotted_key: str, value: Any) -> str:
    short_key = dotted_key.split(".")[-1]
    if isinstance(value, float):
        val_str = f"{value:g}"
    elif isinstance(value, bool):
        val_str = "true" if value else "false"
    else:
        val_str = str(value)
    val_str = val_str.replace("/", "-").replace(" ", "")
    return f"{short_key}{val_str}"


def compute_config_hash(cfg: Dict[str, Any]) -> str:
    """Tính mã băm ổn định cho config (bỏ qua các cờ W&B để tránh làm cũ checkpoint không cần thiết)."""
    cleaned = copy.deepcopy(cfg)
    train_sec = cleaned.get("train")
    if isinstance(train_sec, dict):
        for k in VOLATILE_TRAIN_KEYS:
            train_sec.pop(k, None)
    canonical = json.dumps(cleaned, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]


def infer_model_family(runner: str, cfg: Dict[str, Any], exp_id: str = "") -> str:
    """Phân loại nhóm mô hình rõ ràng: 'bilstm', 'phobert', 'xlm-r'."""
    low_runner = runner.lower()
    if low_runner == "bilstm":
        return "bilstm"
    model_name = str(cfg.get("model", {}).get("name", "")).lower()
    hint = f"{low_runner} {model_name} {exp_id.lower()}"
    if "xlm" in hint:
        return "xlm-r"
    if "phobert" in hint:
        return "phobert"
    return low_runner


def _normalize_model_filter(name: str) -> str:
    low = name.strip().lower()
    if low in ("bilstm", "bilstm-crf", "bilstm_crf"):
        return "bilstm"
    if low in ("phobert", "pho-bert"):
        return "phobert"
    if low in ("xlm-r", "xlmr", "xlm_r", "xlm-roberta"):
        return "xlm-r"
    if low in ("transformer", "pretrained"):
        return "transformer"
    return low


def expand_manifest(
    manifest_path: str | Path,
    root_dir: Path = ROOT,
    global_epochs: Optional[int] = None,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Đọc file manifest YAML và bung tất cả block 'grid' thành danh sách kịch bản cụ thể."""
    manifest_file = Path(manifest_path)
    with open(manifest_file, "r", encoding="utf-8") as f:
        manifest = yaml.safe_load(f) or {}

    defaults = manifest.get("defaults") or {}
    raw_exps = manifest.get("experiments") or []
    expanded: List[Dict[str, Any]] = []

    for spec in raw_exps:
        if spec.get("enabled", True) is False:
            continue

        base_id = str(spec["id"])
        runner = str(spec["runner"]).lower()
        base_cfg_rel = spec["base_config"]
        base_cfg_path = Path(base_cfg_rel)
        if not base_cfg_path.is_absolute():
            base_cfg_path = root_dir / base_cfg_path

        with open(base_cfg_path, "r", encoding="utf-8") as f:
            base_cfg = yaml.safe_load(f) or {}

        base_overrides: Dict[str, Any] = dict(spec.get("overrides") or {})
        grid: Dict[str, List[Any]] = dict(spec.get("grid") or {})
        tags: List[str] = [str(t) for t in (spec.get("tags") or [])]
        description: str = str(spec.get("description") or "")
        wandb_group = spec.get("wandb_group")

        if grid:
            grid_keys = list(grid.keys())
            grid_values = [grid[k] for k in grid_keys]
            combos = list(itertools.product(*grid_values))
        else:
            grid_keys = []
            combos = [()]

        for combo in combos:
            cfg = copy.deepcopy(base_cfg)
            for k, v in base_overrides.items():
                set_nested(cfg, k, v)

            suffix_parts: List[str] = []
            combo_overrides: Dict[str, Any] = {}
            for k, v in zip(grid_keys, combo):
                set_nested(cfg, k, v)
                combo_overrides[k] = v
                suffix_parts.append(_format_grid_token(k, v))

            exp_id = f"{base_id}__{'_'.join(suffix_parts)}" if suffix_parts else base_id
            out_dir_str = str(spec.get("out_dir") or f"checkpoints/{exp_id}")
            if suffix_parts and spec.get("out_dir"):
                out_dir_str = f"{spec['out_dir']}__{'_'.join(suffix_parts)}"

            set_nested(cfg, "train.out_dir", out_dir_str)
            if global_epochs is not None:
                set_nested(cfg, "train.epochs", int(global_epochs))

            if defaults.get("wandb_project") and not cfg.get("train", {}).get("wandb_project"):
                set_nested(cfg, "train.wandb_project", defaults["wandb_project"])
            if defaults.get("wandb_entity") and not cfg.get("train", {}).get("wandb_entity"):
                set_nested(cfg, "train.wandb_entity", defaults["wandb_entity"])
            if wandb_group:
                set_nested(cfg, "train.wandb_group", wandb_group)
            set_nested(cfg, "train.wandb_run_name", exp_id)

            out_dir_path = Path(out_dir_str)
            if not out_dir_path.is_absolute():
                out_dir_path = root_dir / out_dir_path

            expanded.append(
                {
                    "id": exp_id,
                    "base_id": base_id,
                    "runner": runner,
                    "model_family": infer_model_family(runner, cfg, exp_id),
                    "base_config": str(base_cfg_rel),
                    "out_dir": out_dir_path,
                    "out_dir_rel": out_dir_str,
                    "tags": tags,
                    "description": description,
                    "wandb_group": wandb_group,
                    "combo_overrides": combo_overrides,
                    "config": cfg,
                    "config_hash": compute_config_hash(cfg),
                }
            )

    return defaults, expanded


def load_state(state_path: Path) -> Dict[str, Any]:
    if not state_path.exists():
        return {"experiments": {}}
    try:
        with open(state_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict) and isinstance(data.get("experiments"), dict):
            return data
    except Exception:
        pass
    return {"experiments": {}}


def save_state(state_path: Path, state: Dict[str, Any]) -> None:
    state_path.parent.mkdir(parents=True, exist_ok=True)
    with open(state_path, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)


def _read_latest_epoch(latest_path: Path) -> Optional[int]:
    try:
        import torch

        ckpt = torch.load(latest_path, map_location="cpu", weights_only=False)
        if isinstance(ckpt, dict) and "epoch" in ckpt:
            return int(ckpt["epoch"])
    except Exception:
        return None
    return None


def inspect_experiment_status(
    exp: Dict[str, Any],
    state_record: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Kiểm tra trạng thái thực tế của kịch bản: DONE / STALE / IN_PROGRESS / PENDING."""
    out_dir: Path = exp["out_dir"]
    best_pt = out_dir / "best.pt"
    pred_tsv = out_dir / "test_pred.tsv"
    metrics_json = out_dir / "metrics.json"
    latest_pt = out_dir / "latest.pt"
    total_epochs = int(exp["config"].get("train", {}).get("epochs", 0))

    has_completed_artifacts = best_pt.exists() and pred_tsv.exists() and metrics_json.exists()
    if has_completed_artifacts:
        recorded_hash = (state_record or {}).get("config_hash")
        metrics_hash = None
        test_f1 = None
        try:
            with open(metrics_json, "r", encoding="utf-8") as f:
                m = json.load(f)
            test_f1 = m.get("test_f1")
            if isinstance(m.get("cfg"), dict):
                metrics_hash = compute_config_hash(m["cfg"])
        except Exception:
            pass

        ref_hash = recorded_hash or metrics_hash
        if ref_hash and ref_hash != exp["config_hash"]:
            return {
                "status": "STALE",
                "detail": f"config changed ({ref_hash} -> {exp['config_hash']})",
                "test_f1": test_f1,
                "can_resume": False,
            }
        return {
            "status": "DONE",
            "detail": f"Test F1={test_f1:.4f}" if isinstance(test_f1, (int, float)) else "completed",
            "test_f1": test_f1,
            "can_resume": False,
        }

    if latest_pt.exists():
        ep = _read_latest_epoch(latest_pt)
        ep_str = f"epoch {ep}/{total_epochs}" if ep is not None else "latest.pt found"
        return {
            "status": "IN_PROGRESS",
            "detail": ep_str,
            "test_f1": None,
            "can_resume": True,
        }

    return {
        "status": "PENDING",
        "detail": f"0/{total_epochs} epochs",
        "test_f1": None,
        "can_resume": False,
    }


def filter_experiments(
    experiments: List[Dict[str, Any]],
    only: Optional[Sequence[str]] = None,
    models: Optional[Sequence[str]] = None,
    tags: Optional[Sequence[str]] = None,
    from_id: Optional[str] = None,
) -> List[Dict[str, Any]]:
    selected = list(experiments)

    if from_id:
        idx = next((i for i, e in enumerate(selected) if e["id"] == from_id or e["base_id"] == from_id), None)
        if idx is None:
            raise ValueError(f"Không tìm thấy kịch bản --from '{from_id}' trong manifest.")
        selected = selected[idx:]

    if only:
        only_set = set(only)
        selected = [e for e in selected if e["id"] in only_set or e["base_id"] in only_set]

    if models:
        norm_models = {_normalize_model_filter(m) for m in models}
        filtered = []
        for e in selected:
            mf = e.get("model_family") or infer_model_family(e["runner"], e.get("config", {}), e["id"])
            if mf in norm_models or ("transformer" in norm_models and mf in ("phobert", "xlm-r", "transformer")):
                filtered.append(e)
        selected = filtered

    if tags:
        req_tags = set(tags)
        selected = [e for e in selected if req_tags.intersection(set(e["tags"]))]

    return selected


def build_train_command(
    exp: Dict[str, Any],
    resolved_cfg_path: Path,
    resume: bool,
    use_wandb: bool,
    wandb_entity: Optional[str] = None,
) -> List[str]:
    runner = exp["runner"]
    if runner == "bilstm":
        script = ROOT / "scripts" / "train_bilstm.py"
    elif runner in ("transformer", "phobert", "xlm-r", "xlmr"):
        script = ROOT / "scripts" / "train_phobert.py"
    else:
        raise ValueError(f"Runner không được hỗ trợ: '{runner}' (chỉ hỗ trợ 'bilstm' hoặc 'transformer').")

    cmd = [
        sys.executable,
        str(script),
        "--config",
        str(resolved_cfg_path),
        "--out_dir",
        str(exp["out_dir"]),
        "--wandb_run_name",
        exp["id"],
    ]
    if exp.get("wandb_group"):
        cmd.extend(["--wandb_group", str(exp["wandb_group"])])
    if exp.get("tags"):
        cmd.extend(["--wandb_tags", *[str(t) for t in exp["tags"]]])
    if use_wandb:
        cmd.append("--use_wandb")
    if wandb_entity:
        cmd.extend(["--wandb_entity", str(wandb_entity)])
    if resume:
        cmd.append("--resume")
    return cmd


def print_status_table(
    experiments: List[Dict[str, Any]],
    state: Dict[str, Any],
) -> None:
    state_map = state.get("experiments", {})
    print(f"\n{'#':<3} {'ID':<42} {'MODEL':<10} {'STATUS':<12} {'DETAIL':<26} {'TAGS'}")
    print("-" * 115)
    counts = {"DONE": 0, "IN_PROGRESS": 0, "PENDING": 0, "STALE": 0}
    by_model: Dict[str, int] = {}
    for i, exp in enumerate(experiments, start=1):
        info = inspect_experiment_status(exp, state_map.get(exp["id"]))
        st = info["status"]
        counts[st] = counts.get(st, 0) + 1
        mf = exp.get("model_family", exp["runner"])
        by_model[mf] = by_model.get(mf, 0) + 1
        tags_str = ",".join(exp["tags"])
        print(f"{i:<3} {exp['id']:<42} {mf:<10} {st:<12} {info['detail']:<26} {tags_str}")
    print("-" * 115)
    model_summary = ", ".join(f"{k}={v}" for k, v in sorted(by_model.items()))
    print(
        f"Tổng: {len(experiments)} kịch bản ({model_summary}) | "
        f"DONE={counts['DONE']} | IN_PROGRESS={counts['IN_PROGRESS']} | "
        f"PENDING={counts['PENDING']} | STALE={counts['STALE']}\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Chạy hàng loạt kịch bản NER có checkpoint & chống lặp")
    parser.add_argument("--manifest", default="configs/experiments.yaml", help="Đường dẫn file manifest YAML")
    parser.add_argument("--status", action="store_true", help="Chỉ in bảng trạng thái các kịch bản rồi thoát")
    parser.add_argument("--dry-run", action="store_true", help="In lệnh sẽ chạy / bỏ qua mà không thực thi")
    parser.add_argument("--only", nargs="+", default=None, help="Chỉ chạy các kịch bản có id hoặc base_id trong danh sách")
    parser.add_argument(
        "--model",
        nargs="+",
        default=None,
        help="Lọc theo mô hình: bilstm, phobert, xlm-r, hoặc transformer (gồm phobert + xlm-r)",
    )
    parser.add_argument("--tag", nargs="+", default=None, help="Lọc kịch bản theo tag (vd: core, ablation, level_compare, tuning)")
    parser.add_argument("--from", dest="from_id", default=None, help="Bắt đầu chạy từ kịch bản có id này trở đi")
    parser.add_argument("--force", action="store_true", help="Chạy lại kể cả kịch bản đã DONE")
    parser.add_argument("--rerun-stale", action="store_true", help="Tự động chạy lại các kịch bản bị STALE (đổi config)")
    parser.add_argument("--no-resume", action="store_true", help="Không resume từ latest.pt, luôn train lại từ đầu")
    parser.add_argument("--use_wandb", action="store_true", help="Bật logging W&B cho tất cả kịch bản được chạy")
    parser.add_argument("--wandb_entity", default=None, help="Override W&B entity (username/team)")
    parser.add_argument("--epochs", type=int, default=None, help="Override tạm số epochs cho toàn bộ batch (dùng khi test)")
    parser.add_argument("--skip-eval-all", action="store_true", help="Không tự chạy evaluate_all.py sau khi xong batch")
    args = parser.parse_args()

    manifest_path = Path(args.manifest)
    if not manifest_path.is_absolute():
        manifest_path = ROOT / manifest_path

    defaults, all_exps = expand_manifest(manifest_path, root_dir=ROOT, global_epochs=args.epochs)
    selected = filter_experiments(
        all_exps,
        only=args.only,
        models=args.model,
        tags=args.tag,
        from_id=args.from_id,
    )

    state_file_rel = defaults.get("state_file", "outputs/experiment_state.json")
    state_path = Path(state_file_rel)
    if not state_path.is_absolute():
        state_path = ROOT / state_path
    state = load_state(state_path)

    if args.status:
        print_status_table(selected, state)
        return

    if not selected:
        print("Không có kịch bản nào khớp bộ lọc.")
        return

    wandb_entity = args.wandb_entity or defaults.get("wandb_entity")
    ran_any = False

    for idx, exp in enumerate(selected, start=1):
        exp_id = exp["id"]
        info = inspect_experiment_status(exp, state.get("experiments", {}).get(exp_id))
        status = info["status"]

        if status == "DONE" and not args.force:
            print(f"[{idx}/{len(selected)}] SKIP (DONE)  {exp_id} — {info['detail']}")
            continue

        if status == "STALE" and not (args.force or args.rerun_stale):
            print(
                f"[{idx}/{len(selected)}] SKIP (STALE) {exp_id} — {info['detail']} "
                f"(dùng --rerun-stale hoặc --force để chạy lại)"
            )
            continue

        should_resume = (not args.no_resume) and (not args.force) and info["can_resume"]
        action_label = "RESUME" if should_resume else "RUN"

        out_dir: Path = exp["out_dir"]
        resolved_cfg_path = out_dir / "resolved_config.yaml"
        cmd = build_train_command(
            exp=exp,
            resolved_cfg_path=resolved_cfg_path,
            resume=should_resume,
            use_wandb=args.use_wandb,
            wandb_entity=wandb_entity,
        )

        if args.dry_run:
            print(f"[{idx}/{len(selected)}] [DRY-RUN] {action_label:<6} {exp_id} ({info['detail']})")
            print(f"    CMD: {' '.join(cmd)}")
            continue

        out_dir.mkdir(parents=True, exist_ok=True)
        with open(resolved_cfg_path, "w", encoding="utf-8") as f:
            yaml.safe_dump(exp["config"], f, sort_keys=False, allow_unicode=True)

        print(f"\n{'=' * 72}")
        print(f"[{idx}/{len(selected)}] {action_label}: {exp_id} | {exp['description']}")
        print(f"    out_dir: {out_dir} | hash: {exp['config_hash']}")
        print(f"{'=' * 72}")

        state.setdefault("experiments", {})[exp_id] = {
            "status": "IN_PROGRESS",
            "config_hash": exp["config_hash"],
            "out_dir": exp["out_dir_rel"],
            "runner": exp["runner"],
            "started_at": datetime.now(timezone.utc).isoformat(),
        }
        save_state(state_path, state)

        env = os.environ.copy()
        env.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

        result = subprocess.run(cmd, cwd=str(ROOT), env=env)
        if result.returncode != 0:
            state["experiments"][exp_id]["status"] = "FAILED"
            state["experiments"][exp_id]["failed_at"] = datetime.now(timezone.utc).isoformat()
            save_state(state_path, state)
            print(f"[ERROR] Kịch bản '{exp_id}' dừng với exit code {result.returncode}.")
            sys.exit(result.returncode)

        ran_any = True
        final_info = inspect_experiment_status(exp, state["experiments"][exp_id])
        state["experiments"][exp_id].update(
            {
                "status": "DONE",
                "finished_at": datetime.now(timezone.utc).isoformat(),
                "test_f1": final_info.get("test_f1"),
            }
        )
        save_state(state_path, state)
        print(f"[OK] Hoàn thành '{exp_id}' ({final_info['detail']}).")

    if ran_any and not args.dry_run and not args.skip_eval_all:
        print("\n--- Cập nhật bảng so sánh tổng hợp (scripts/evaluate_all.py) ---")
        env = os.environ.copy()
        env.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
        subprocess.run([sys.executable, str(ROOT / "scripts" / "evaluate_all.py")], cwd=str(ROOT), env=env)


if __name__ == "__main__":
    main()
