#!/usr/bin/env python3
"""Chunked persistent runner for BrandScene showcase batches."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from brandscene.config import load_config
from brandscene.showcase_catalog import AD_CATEGORIES, STYLES, ad_category_ids, load_products


DEFAULT_OUTPUT_ROOT = Path(os.environ.get("BRANDSCENE_OUTPUT_ROOT", "outputs"))
DEFAULT_RUNS_ROOT = DEFAULT_OUTPUT_ROOT / "runs"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run BrandScene matrix in small persistent chunks")
    parser.add_argument("--config", default=str(ROOT / "configs" / "brandscene.yaml"))
    parser.add_argument("--product-manifest", type=Path, required=True)
    parser.add_argument(
        "--ad-categories",
        default="clean_studio,daily_lifestyle,gift,social_media",
        help="Comma-separated category ids, or all.",
    )
    parser.add_argument("--style", choices=STYLES + ["all"], default="premium")
    parser.add_argument("--chunk-size", type=int, default=5)
    parser.add_argument("--gpu-id", type=int, default=1)
    parser.add_argument("--flux-size", type=int, default=512)
    parser.add_argument("--flux-steps", type=int, default=30)
    parser.add_argument("--background-backend", choices=["mock", "local_flux"], default="local_flux")
    parser.add_argument("--agent-mode", choices=["linear", "graph"], default=None)
    parser.add_argument("--qa-backend", choices=["heuristic", "vlm", "hybrid"], default=None)
    parser.add_argument("--fusion-backend", choices=["composite", "harmonize", "openai_edit", "fill_refine"], default=None)
    parser.add_argument("--fusion-refine-backend", choices=["none", "powerpaint"], default=None)
    parser.add_argument("--fusion-refine-policy", choices=["never", "on_fail", "always"], default=None)
    parser.add_argument("--enable-fusion-qa", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--fusion-retry-max-attempts", type=int, default=None)
    parser.add_argument("--enable-vlm-qa", action="store_true")
    parser.add_argument("--max-retry-per-stage", type=int, default=None)
    parser.add_argument("--layout-backend", choices=["heuristic", "openai"], default=None)
    parser.add_argument("--runs-root", type=Path, default=DEFAULT_RUNS_ROOT)
    parser.add_argument("--work-root", type=Path, default=DEFAULT_OUTPUT_ROOT / "chunked_runs")
    parser.add_argument("--summary-output", type=Path, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--min-free-swap-mb", type=int, default=256)
    parser.add_argument(
        "--min-free-mem-mb",
        type=int,
        default=16384,
        help="Only fail on low swap when MemAvailable is also below this threshold.",
    )
    parser.add_argument("--skip-resource-check", action="store_true")
    parser.add_argument("--python", type=Path, default=Path(sys.executable))
    return parser.parse_args()


def _load_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def _jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def _category_map() -> dict[str, dict[str, str]]:
    return {item["id"]: item for item in AD_CATEGORIES}


def _selected_categories(value: str) -> list[dict[str, str]]:
    category_by_id = _category_map()
    if value.strip() == "all":
        return list(AD_CATEGORIES)
    categories = []
    for category_id in [item.strip() for item in value.split(",") if item.strip()]:
        if category_id not in category_by_id:
            available = ", ".join(ad_category_ids() + ["all"])
            raise SystemExit(f"Unknown ad category '{category_id}'. Available: {available}")
        categories.append(category_by_id[category_id])
    if not categories:
        raise SystemExit("--ad-categories did not contain any category ids")
    return categories


def _completed_product_images(runs_root: Path, expected_suffix: str) -> set[str]:
    completed: set[str] = set()
    for input_path in runs_root.glob("202*/input.json"):
        run_dir = input_path.parent
        scene_dir = run_dir / "scenes" / "scene_001"
        required = [
            scene_dir / "final_poster.png",
            scene_dir / "quality_report.json",
            scene_dir / "flux_raw" / "flux_command.json",
            run_dir / "output.json",
        ]
        if not all(path.exists() and path.stat().st_size > 0 for path in required):
            continue
        try:
            payload = _load_json(input_path)
        except Exception:
            continue
        if expected_suffix not in str(payload.get("campaign_prompt") or ""):
            continue
        product_image = payload.get("product_image")
        if product_image:
            completed.add(str(Path(str(product_image)).resolve()))
    return completed


def _case_id(product: dict[str, Any], category_id: str, style: str) -> str:
    return f"{product['id']}_{category_id}_{style}"


def _build_remaining_cases(args: argparse.Namespace) -> list[dict[str, Any]]:
    products = load_products(manifest=args.product_manifest, include_builtin=False)
    styles = STYLES if args.style == "all" else [args.style]
    cases = []
    for category in _selected_categories(args.ad_categories):
        completed = _completed_product_images(args.runs_root, category["campaign_suffix"])
        for product in products:
            image = product.get("product_image")
            image_key = str(Path(str(image)).resolve()) if image else ""
            if image_key and image_key in completed:
                continue
            for style in styles:
                cases.append(
                    {
                        "case_id": _case_id(product, category["id"], style),
                        "product": product,
                        "category": category,
                        "style": style,
                    }
                )
    if args.limit is not None:
        return cases[: max(0, args.limit)]
    return cases


def _chunks(cases: list[dict[str, Any]], chunk_size: int) -> list[list[dict[str, Any]]]:
    size = max(1, int(chunk_size))
    grouped: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    current_key = None
    for case in cases:
        key = (case["category"]["id"], case["style"])
        if current and (len(current) >= size or key != current_key):
            grouped.append(current)
            current = []
        current.append(case)
        current_key = key
    if current:
        grouped.append(current)
    return grouped


def _manifest_for_chunk(path: Path, cases: list[dict[str, Any]]) -> None:
    products_by_id = {}
    for case in cases:
        product = case["product"]
        products_by_id[str(product["id"])] = _jsonable(product)
    products = list(products_by_id.values())
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"products": products}, indent=2, ensure_ascii=False), encoding="utf-8")


def _meminfo_mb() -> dict[str, int]:
    meminfo = Path("/proc/meminfo")
    if not meminfo.exists():
        return {}
    values = {}
    for line in meminfo.read_text(encoding="utf-8").splitlines():
        if ":" not in line:
            continue
        key, rest = line.split(":", 1)
        parts = rest.strip().split()
        if parts and parts[0].isdigit():
            values[key] = int(parts[0]) // 1024
    return values


def _matching_processes(pattern: str) -> list[str]:
    completed = subprocess.run(["pgrep", "-af", pattern], check=False, text=True, capture_output=True)
    if completed.returncode not in {0, 1}:
        return []
    current_pid = str(os.getpid())
    rows = []
    for line in completed.stdout.splitlines():
        if not line.strip():
            continue
        if line.split(maxsplit=1)[0] == current_pid:
            continue
        if "codex-linux-sandbox" in line or "bwrap" in line:
            continue
        if "pgrep -af" in line:
            continue
        rows.append(line)
    return rows


def _assert_resources(args: argparse.Namespace) -> None:
    if args.skip_resource_check:
        return
    meminfo = _meminfo_mb()
    swap_free = meminfo.get("SwapFree")
    mem_available = meminfo.get("MemAvailable")
    if (
        swap_free is not None
        and swap_free < args.min_free_swap_mb
        and mem_available is not None
        and mem_available < args.min_free_mem_mb
    ):
        raise SystemExit(
            f"SwapFree is only {swap_free} MB and MemAvailable is only {mem_available} MB; "
            "refusing to start a persistent chunk. "
            "Free memory/swap or use --skip-resource-check if you intentionally want to run."
        )
    if swap_free is not None and swap_free < args.min_free_swap_mb:
        print(
            f"[resource-check] SwapFree is low ({swap_free} MB), but MemAvailable is "
            f"{mem_available} MB; continuing.",
            file=sys.stderr,
        )
    processes = _matching_processes("run_showcase_matrix.py|python -m flux t2i")
    if processes:
        joined = "\n".join(processes)
        raise SystemExit(f"Found existing FLUX/showcase processes; clean them before starting:\n{joined}")


def _base_env(args: argparse.Namespace, config_path: Path) -> dict[str, str]:
    config = load_config(config_path)
    tmp_root = config.output_root.parent / "tmp"
    tmp_root.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(args.gpu_id)
    env["HF_HUB_CACHE"] = str(config.hf_hub_cache)
    env["HF_HUB_OFFLINE"] = "1" if config.offline_hf else env.get("HF_HUB_OFFLINE", "0")
    env["TRANSFORMERS_OFFLINE"] = "1" if config.offline_hf else env.get("TRANSFORMERS_OFFLINE", "0")
    env["PYTHONPATH"] = str(config.local_flux_repo / "src")
    env["TMPDIR"] = str(tmp_root)
    env["TEMP"] = str(tmp_root)
    env["TMP"] = str(tmp_root)
    env["TOKENIZERS_PARALLELISM"] = "false"
    return env


def _run_chunk(
    args: argparse.Namespace,
    chunk_dir: Path,
    manifest: Path,
    category_id: str,
    style: str,
    summary_path: Path,
) -> dict[str, Any]:
    cmd = [
        str(args.python),
        "scripts/run_showcase_matrix.py",
        "--config",
        str(args.config),
        "--product-manifest",
        str(manifest),
        "--product-id",
        "all",
        "--style",
        style,
        "--ad-category",
        category_id,
        "--background-backend",
        args.background_backend,
        "--gpu-id",
        str(args.gpu_id),
        "--flux-size",
        str(args.flux_size),
        "--flux-steps",
        str(args.flux_steps),
        "--flux-offload",
        "--flux-execution-mode",
        "persistent",
        "--summary-output",
        str(summary_path),
    ]
    if args.fusion_backend:
        cmd.extend(["--fusion-backend", args.fusion_backend])
    if args.fusion_refine_backend:
        cmd.extend(["--fusion-refine-backend", args.fusion_refine_backend])
    if args.fusion_refine_policy:
        cmd.extend(["--fusion-refine-policy", args.fusion_refine_policy])
    if args.enable_fusion_qa is not None:
        cmd.append("--enable-fusion-qa" if args.enable_fusion_qa else "--no-enable-fusion-qa")
    if args.fusion_retry_max_attempts is not None:
        cmd.extend(["--fusion-retry-max-attempts", str(args.fusion_retry_max_attempts)])
    if args.layout_backend:
        cmd.extend(["--layout-backend", args.layout_backend])
    if args.agent_mode:
        cmd.extend(["--agent-mode", args.agent_mode])
    if args.qa_backend:
        cmd.extend(["--qa-backend", args.qa_backend])
    if args.enable_vlm_qa:
        cmd.append("--enable-vlm-qa")
    if args.max_retry_per_stage is not None:
        cmd.extend(["--max-retry-per-stage", str(args.max_retry_per_stage)])

    started = time.perf_counter()
    stdout_path = chunk_dir / "stdout.log"
    stderr_path = chunk_dir / "stderr.log"
    env = _base_env(args, Path(args.config))
    with stdout_path.open("w", encoding="utf-8") as stdout, stderr_path.open("w", encoding="utf-8") as stderr:
        completed = subprocess.run(cmd, cwd=str(ROOT), env=env, stdout=stdout, stderr=stderr, check=False)
    elapsed = time.perf_counter() - started
    status = "done" if completed.returncode == 0 else "failed"
    failure_kind = None
    if completed.returncode == -9:
        failure_kind = "killed_by_system"
    else:
        stderr_tail = stderr_path.read_text(encoding="utf-8", errors="replace")[-3000:] if stderr_path.exists() else ""
        if "returncode -9" in stderr_tail or "SIGKILL" in stderr_tail or "killed by SIGKILL" in stderr_tail:
            failure_kind = "killed_by_system"
    return {
        "status": status,
        "returncode": completed.returncode,
        "failure_kind": failure_kind,
        "seconds": elapsed,
        "stdout": str(stdout_path),
        "stderr": str(stderr_path),
        "summary": str(summary_path),
        "cmd": cmd,
    }


def main() -> int:
    args = parse_args()
    if args.background_backend == "local_flux":
        _assert_resources(args)

    if args.resume:
        print("Resume mode: remaining cases are recomputed from completed output artifacts.")

    run_id = datetime.now().strftime("chunks_%Y%m%d-%H%M%S")
    chunk_root = args.work_root / run_id
    chunk_root.mkdir(parents=True, exist_ok=True)

    cases = _build_remaining_cases(args)
    chunked = _chunks(cases, args.chunk_size)
    state_path = chunk_root / "chunks_state.json"
    summary_path = args.summary_output or (args.work_root / "chunked_latest_summary.json")

    state = {
        "run_id": run_id,
        "mode": "chunked_persistent",
        "total_cases": len(cases),
        "chunk_size": max(1, int(args.chunk_size)),
        "done": 0,
        "remaining": len(cases),
        "failed_chunks": [],
        "chunks": [],
    }
    state_path.write_text(json.dumps(_jsonable(state), indent=2, ensure_ascii=False), encoding="utf-8")

    for index, cases_in_chunk in enumerate(chunked):
        category_ids = sorted({case["category"]["id"] for case in cases_in_chunk})
        styles = sorted({case["style"] for case in cases_in_chunk})
        if len(category_ids) != 1 or len(styles) != 1:
            raise SystemExit("Internal chunking error: a chunk crossed category/style boundaries")
        category_id = category_ids[0]
        style = styles[0]
        chunk_dir = chunk_root / f"chunk_{index:04d}_{category_id}_{style}"
        chunk_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = chunk_dir / "products.json"
        chunk_summary_path = chunk_dir / "matrix_summary.json"
        _manifest_for_chunk(manifest_path, cases_in_chunk)

        chunk_record = {
            "index": index,
            "status": "running",
            "category": category_id,
            "style": style,
            "case_count": len(cases_in_chunk),
            "case_ids": [case["case_id"] for case in cases_in_chunk],
            "manifest": str(manifest_path),
            "dir": str(chunk_dir),
        }
        state["chunks"].append(chunk_record)
        state_path.write_text(json.dumps(_jsonable(state), indent=2, ensure_ascii=False), encoding="utf-8")

        result = _run_chunk(args, chunk_dir, manifest_path, category_id, style, chunk_summary_path)
        chunk_record.update(result)
        if result["status"] == "done":
            state["done"] += len(cases_in_chunk)
        else:
            state["failed_chunks"].append(index)
        state["remaining"] = max(0, len(cases) - state["done"])
        state_path.write_text(json.dumps(_jsonable(state), indent=2, ensure_ascii=False), encoding="utf-8")
        if result["status"] != "done":
            break

    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(_jsonable(state), indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(_jsonable(state), indent=2, ensure_ascii=False))
    return 0 if not state["failed_chunks"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
