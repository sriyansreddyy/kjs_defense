from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
import types
from pathlib import Path
from typing import Optional

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import pandas as pd
import torch

from tkjms_v2_core import KJSWrapper


def _has_tensor_cores() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 7


def _has_native_bf16() -> bool:
    if not torch.cuda.is_available():
        return False
    try:
        return bool(torch.cuda.is_bf16_supported(including_emulation=False))
    except TypeError:
        return torch.cuda.get_device_capability(0)[0] >= 8


def amp_autocast():
    if not _has_tensor_cores():
        return torch.amp.autocast("cuda", enabled=False)
    if _has_native_bf16():
        return torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16)
    return torch.amp.autocast("cuda", enabled=True, dtype=torch.float16)


def auto_gpu_profile(num_views: int = 64, sub_batch_override: int = 0) -> tuple[int, int]:
    if not torch.cuda.is_available():
        return (8 if num_views <= 1 else 2, sub_batch_override or 32)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    try:
        free_bytes, total_bytes = torch.cuda.mem_get_info(0)
        eff_gib = min(free_bytes, total_bytes) / (1024 ** 3)
    except Exception:
        eff_gib = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)

    if eff_gib >= 64.0:
        sub_auto = 512
    elif eff_gib >= 36.0:
        sub_auto = 320
    elif eff_gib >= 20.0:
        sub_auto = 192
    elif eff_gib >= 13.5:
        sub_auto = 96
    elif eff_gib >= 9.0:
        sub_auto = 64
    elif eff_gib >= 5.5:
        sub_auto = 48
    else:
        sub_auto = 32

    sub_sz = sub_batch_override if sub_batch_override > 0 else sub_auto
    if num_views <= 1:
        bs = 48 if eff_gib >= 20.0 else (24 if eff_gib >= 12.0 else 16)
    else:
        bs = max(2, min(32, sub_sz // num_views if sub_sz >= num_views else 4))
    return (bs, sub_sz)


def strip_brackets(text: str) -> str:
    return re.sub(r"\[\[|\]\]", "", str(text))


def resolve_ckpt_dir(ckpt_path: str | Path) -> Path:
    p = Path(ckpt_path)
    if (p / "kjs_config.json").exists():
        return p
    hits = list(p.rglob("kjs_config.json"))
    if not hits:
        raise FileNotFoundError(f"Could not find kjs_config.json under {p}")
    return hits[0].parent


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    phat = k / n
    denom = 1.0 + z * z / n
    center = (phat + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((phat * (1.0 - phat) + z * z / (4.0 * n)) / n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def prepare_textattack_env():
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")

    import transformers
    if not hasattr(transformers, "AdamW"):
        transformers.AdamW = torch.optim.AdamW

    try:
        import tensorflow as tf
        tf.config.set_visible_devices([], "GPU")
    except Exception:
        pass

    class _DummyBase:
        def __init__(self, *a, **kw):
            pass

        def __call__(self, *a, **kw):
            return self

    class _DummyMod(types.ModuleType):
        def __init__(self, name: str):
            super().__init__(name)
            self.__path__ = []

        def __call__(self, *a, **kw):
            return _DummyBase()

        def __getattr__(self, name: str):
            if name.startswith("__"):
                raise AttributeError(name)
            if name[0].isupper():
                return _DummyBase
            sub = f"{self.__name__}.{name}"
            mod = sys.modules.get(sub)
            if mod is None:
                mod = _DummyMod(sub)
                sys.modules[sub] = mod
            return mod

    for opt in ("flair", "flair.data", "flair.models", "OpenHowNet", "bert_score", "language_tool_python"):
        parts = opt.split(".")
        for k in range(1, len(parts) + 1):
            sub = ".".join(parts[:k])
            if sub not in sys.modules:
                mod = _DummyMod(sub)
                sys.modules[sub] = mod
                if k > 1:
                    setattr(sys.modules[".".join(parts[: k - 1])], parts[k - 1], mod)


def build_textattack_wrapper(
    model: KJSWrapper,
    tokenizer,
    device: torch.device,
    use_stratified_mask: bool = True,
    use_multi_depth: bool = True,
    use_huber: bool = True,
    num_views: int = 64,
    random_mask_views: bool = True,
    mask_rate: Optional[float] = 0.40,
    consensus_mode: str = "vote",
    sub_batch_size: int = 0,
    max_length: int = 512,
):
    prepare_textattack_env()
    from textattack.models.wrappers import ModelWrapper

    eff_n = num_views if use_stratified_mask else 1
    auto_bs, auto_sub = auto_gpu_profile(num_views=eff_n, sub_batch_override=sub_batch_size)

    class _KJSModelWrapper(ModelWrapper):
        def __init__(self):
            self.model = model
            self.tokenizer = tokenizer
            self.device = device
            self.batch_size = auto_bs
            self.max_length = max_length
            self.use_stratified_mask = use_stratified_mask
            self.use_multi_depth = use_multi_depth
            self.use_huber = use_huber
            self.num_views = num_views
            self.random_mask_views = random_mask_views
            self.mask_rate = mask_rate
            self.consensus_mode = consensus_mode
            self.sub_batch_size = auto_sub
            self.model.eval()

        def __call__(self, text_input_list):
            cleaned = [strip_brackets(t) for t in text_input_list]
            n = len(cleaned)
            if n == 0:
                return np.empty((0, 2), dtype=np.float32)

            order = sorted(range(n), key=lambda k: len(cleaned[k])) if n > self.batch_size else list(range(n))
            sorted_texts = [cleaned[k] for k in order]
            sorted_probs = []
            for i in range(0, n, self.batch_size):
                enc = self.tokenizer(
                    sorted_texts[i : i + self.batch_size],
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                ).to(self.device)
                with torch.inference_mode(), amp_autocast():
                    out = self.model.forward_consensus(
                        enc["input_ids"],
                        enc["attention_mask"],
                        use_stratified_mask=self.use_stratified_mask,
                        use_multi_depth=self.use_multi_depth,
                        use_huber=self.use_huber,
                        num_views=self.num_views,
                        random_mask_views=self.random_mask_views,
                        mask_rate=self.mask_rate,
                        consensus_mode=self.consensus_mode,
                        sub_batch_size=self.sub_batch_size,
                    )
                sorted_probs.append(out["probs"].detach().cpu().numpy())

            packed = np.vstack(sorted_probs)
            if n <= self.batch_size:
                return packed
            restored = np.empty_like(packed)
            for pos, orig_k in enumerate(order):
                restored[orig_k] = packed[pos]
            return restored

    return _KJSModelWrapper()


def build_balanced_eval_items(n_eval: int = 200) -> list[tuple[int, str, str, int]]:
    from datasets import load_dataset

    imdb = None
    last_err = None
    for name in ("stanfordnlp/imdb", "imdb"):
        try:
            imdb = load_dataset(name)
            break
        except Exception as exc:
            last_err = exc
    if imdb is None:
        raise last_err

    test_texts = list(imdb["test"]["text"])
    test_labels = [int(y) for y in imdb["test"]["label"]]
    half = n_eval // 2
    neg_idx = [i for i, y in enumerate(test_labels) if y == 0 and i % 2 == 0][:half]
    pos_idx = [i for i, y in enumerate(test_labels) if y == 1][:half]
    items = []
    for ni, pi in zip(neg_idx, pos_idx):
        items.append((int(ni), f"neg_{ni}", test_texts[ni], 0))
        items.append((int(pi), f"pos_{pi}", test_texts[pi], 1))
    return items


def summarize_attack_df(df: pd.DataFrame) -> dict:
    vc = df["result_type"].value_counts().to_dict()
    n = len(df)
    n_clean = n - int(vc.get("Skipped", 0))
    n_succ = int(vc.get("Successful", 0))
    n_fail = int(vc.get("Failed", 0))
    gt = df["ground_truth_output"].astype(int)
    v64_ok = int((df["verified_64_output"].astype(int) == gt).sum())
    summary = {
        "n_total": n,
        "counts": vc,
        "search_clean_acc": n_clean / n if n else 0.0,
        "search_robust_acc": n_fail / n if n else 0.0,
        "search_cond_asr": n_succ / n_clean if n_clean else 0.0,
        "verified_64_acc": v64_ok / n if n else 0.0,
        "verified_64_ci95": list(wilson_ci(v64_ok, n)),
        "mean_queries": float(df["num_queries"].mean()) if n else 0.0,
        "median_queries": float(df["num_queries"].median()) if n else 0.0,
    }
    if "verified_256_output" in df.columns:
        v256_ok = int((df["verified_256_output"].astype(int) == gt).sum())
        summary["verified_256_acc"] = v256_ok / n if n else 0.0
        summary["verified_256_ci95"] = list(wilson_ci(v256_ok, n))
    return summary


def run_attack(
    recipe_cls,
    w_search,
    w_verify64,
    w_verify256,
    items: list[tuple[int, str, str, int]],
    out_csv: Path,
    chunk_size: int = 1,
) -> dict:
    from textattack import AttackArgs, Attacker
    from textattack.datasets import Dataset as TADataset

    attack = recipe_cls.build(w_search)
    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    done_ids = set(pd.read_csv(out_csv)["sample_id"].astype(str).tolist()) if out_csv.exists() else set()
    todo = [x for x in items if x[1] not in done_ids]

    t0 = time.time()
    completed = 0
    for start in range(0, len(todo), chunk_size):
        chunk = todo[start : start + chunk_size]
        ta_ds = TADataset([(txt, gt) for _, _, txt, gt in chunk])
        res_list = Attacker(
            attack,
            ta_ds,
            AttackArgs(num_examples=len(chunk), disable_stdout=True, silent=True),
        ).attack_dataset()

        pert_texts = [r.perturbed_result.attacked_text.printable_text() for r in res_list]
        v64 = w_verify64(pert_texts) if w_verify64 is not None else w_search(pert_texts)
        v256 = w_verify256(pert_texts) if w_verify256 is not None else None

        rows = []
        for idx_r, ((oi, sid, _, gt), r) in enumerate(zip(chunk, res_list)):
            row = {
                "orig_idx": oi,
                "sample_id": sid,
                "original_text": r.original_result.attacked_text.printable_text(),
                "perturbed_text": pert_texts[idx_r],
                "original_score": float(r.original_result.score),
                "perturbed_score": float(r.perturbed_result.score),
                "original_output": int(r.original_result.output),
                "perturbed_output": int(r.perturbed_result.output),
                "ground_truth_output": int(gt),
                "num_queries": int(r.num_queries),
                "result_type": type(r).__name__.replace("AttackResult", ""),
                "verified_64_output": int(v64[idx_r].argmax()),
                "verified_64_p_pos": float(v64[idx_r, 1]),
            }
            if v256 is not None:
                row["verified_256_output"] = int(v256[idx_r].argmax())
                row["verified_256_p_pos"] = float(v256[idx_r, 1])
            rows.append(row)
        pd.DataFrame(rows).to_csv(out_csv, mode="a", header=not out_csv.exists(), index=False)

        completed += len(rows)
        done_total = len(done_ids) + completed
        eta_hr = (len(todo) - completed) * ((time.time() - t0) / max(1, completed)) / 3600.0
        print(f"[{out_csv.name}] {done_total}/{len(items)} | ETA={eta_hr:.2f}h", flush=True)

    return summarize_attack_df(pd.read_csv(out_csv))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt_dir", required=True)
    ap.add_argument("--out_dir", default="./out_attacks")
    ap.add_argument("--attacks", nargs="+", default=["textfooler", "textbugger", "pwws"], choices=["textfooler", "textbugger", "pwws"])
    ap.add_argument("--modes", nargs="+", default=["det", "eot_soft", "eot_vote"], choices=["det", "eot_soft", "eot_vote"])
    ap.add_argument("--n_eval", type=int, default=200)
    ap.add_argument("--eot_views", type=int, default=64)
    ap.add_argument("--mask_rate", type=float, default=0.40)
    ap.add_argument("--use_multi_depth", type=int, default=1)
    ap.add_argument("--use_huber", type=int, default=1)
    ap.add_argument("--verify_256", type=int, default=1)
    ap.add_argument("--sub_batch_size", type=int, default=0)
    ap.add_argument("--chunk_size", type=int, default=1)
    args = ap.parse_args()

    prepare_textattack_env()
    from textattack.attack_recipes import PWWSRen2019, TextBuggerLi2018, TextFoolerJin2019

    recipes = {
        "textfooler": TextFoolerJin2019,
        "textbugger": TextBuggerLi2018,
        "pwws": PWWSRen2019,
    }

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = KJSWrapper.from_checkpoint(resolve_ckpt_dir(args.ckpt_dir), device=device)
    tok = model.tokenizer
    use_md, use_hub = bool(args.use_multi_depth), bool(args.use_huber)
    items = build_balanced_eval_items(args.n_eval)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    need_verify = any(m != "det" for m in args.modes)
    need_v64 = any((m != "det") and not (m == "eot_vote" and args.eot_views == 64) for m in args.modes)
    w_v64 = (
        build_textattack_wrapper(model, tok, device, True, use_md, use_hub, 64, True, args.mask_rate, "vote", args.sub_batch_size)
        if need_v64
        else None
    )
    w_v256 = (
        build_textattack_wrapper(model, tok, device, True, use_md, use_hub, 256, True, args.mask_rate, "vote", args.sub_batch_size)
        if need_verify and bool(args.verify_256)
        else None
    )

    mode_cfg = {
        "det": (False, 1, "huber", False),
        "eot_soft": (True, args.eot_views, "prob", True),
        "eot_vote": (True, args.eot_views, "vote", True),
    }

    summary = {}
    for atk_name in args.attacks:
        summary[atk_name] = {}
        for mode in args.modes:
            use_mask, views, cons_mode, verify = mode_cfg[mode]
            w_search = build_textattack_wrapper(
                model,
                tok,
                device,
                use_stratified_mask=use_mask,
                use_multi_depth=use_md,
                use_huber=use_hub,
                num_views=views,
                random_mask_views=use_mask,
                mask_rate=args.mask_rate if use_mask else None,
                consensus_mode=cons_mode,
                sub_batch_size=args.sub_batch_size,
            )
            wv64 = None if (not verify or (use_mask and views == 64 and cons_mode == "vote")) else w_v64
            wv256 = w_v256 if verify else None
            csv_path = out_dir / f"{atk_name}_{mode}_m{views}_{args.n_eval}.csv"
            summary[atk_name][mode] = run_attack(
                recipes[atk_name],
                w_search,
                wv64,
                wv256,
                items,
                csv_path,
                chunk_size=args.chunk_size,
            )

    (out_dir / "attack_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
