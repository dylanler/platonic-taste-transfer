"""Ephemeral Modal GPU runner for Zero-Gradient Platonic Taste Transfer Across LLM Families.

Usage:
    modal run modal_run.py

Automatically scales to zero upon completion (never deployed as a persistent service).
Saves all raw and summary results to ./results/.
"""

from __future__ import annotations

import csv
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import modal

app = modal.App("platonic-taste-transfer-exp")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.5.1",
        "transformers>=4.48.0,<5.0.0",
        "accelerate>=1.2.0",
        "numpy>=1.26.0",
        "scipy>=1.13.0",
        "huggingface_hub>=0.27.0",
        "sentencepiece>=0.2.0",
    )
    .add_local_dir("src", remote_path="/root/src")
)

MODEL_SPECS = {
    "qwen": {
        "hf_id": "Qwen/Qwen2.5-7B-Instruct",
        "family": "Qwen2.5",
        "short_name": "Qwen2.5-7B-Instruct",
        "layers": [7, 10, 14, 17, 21],
        "rel_depths": [0.25, 0.375, 0.50, 0.625, 0.75],
    },
    "olmo": {
        "hf_id": "allenai/OLMo-2-1124-7B-Instruct",
        "family": "OLMo-2",
        "short_name": "OLMo-2-7B-Instruct",
        "layers": [8, 12, 16, 20, 24],
        "rel_depths": [0.25, 0.375, 0.50, 0.625, 0.75],
    },
}

LAMBDA_GRID = [1e-1, 1e0, 1e1, 1e2, 1e3, 1e4, 1e5]
ALPHA_GRID = [-0.50, -0.25, 0.0, 0.15, 0.30, 0.45, 0.60, 0.75, 0.90, 1.00]


@app.function(
    image=image,
    gpu="L40S",
    timeout=2400,
    memory=32768,
)
def run_full_experiment() -> Dict[str, Any]:
    import gc
    import sys

    sys.path.insert(0, "/root/src")

    import numpy as np
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from datasets import build_alignment_prompts, build_benchmark_items, COHERENCE_PROBES
    from metrics import (
        fit_procrustes_scaled,
        fit_ridge_dual,
        linear_cka,
        paired_permutation_pvalue,
        ridge_cv_r2,
        summarize_transfer_subset,
        unpaired_permutation_pvalue,
    )

    t0 = time.time()
    torch.manual_seed(42)
    np.random.seed(42)
    device = "cuda"

    items = build_benchmark_items(seed=42)
    align_prompts = build_alignment_prompts(n=600, seed=1234)
    bench_prompts = [it.format_prompt() for it in items]
    swap_prompts = [it.format_swapped_prompt() for it in items]
    domains = [it.domain for it in items]
    categories = [it.category for it in items]
    correct_signs = np.array(
        [1.0 if it.correct_label == "A" else (-1.0 if it.correct_label == "B" else np.nan) for it in items],
        dtype=np.float64,
    )

    def get_ab_token_ids(tokenizer) -> Tuple[List[int], List[int]]:
        a_ids = set()
        b_ids = set()
        for s in ["A", " A"]:
            ids = tokenizer.encode(s, add_special_tokens=False)
            if len(ids) == 1:
                a_ids.add(ids[0])
        for s in ["B", " B"]:
            ids = tokenizer.encode(s, add_special_tokens=False)
            if len(ids) == 1:
                b_ids.add(ids[0])
        assert len(a_ids) > 0 and len(b_ids) > 0, f"Bad A/B token ids: {a_ids}, {b_ids}"
        assert a_ids.isdisjoint(b_ids), f"Overlapping A/B token ids: {a_ids}, {b_ids}"
        return sorted(a_ids), sorted(b_ids)

    def load_model_and_tok(hf_id: str):
        print(f"[load] Loading {hf_id} ...", flush=True)
        tok = AutoTokenizer.from_pretrained(hf_id, trust_remote_code=False)
        tok.padding_side = "left"
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        model = AutoModelForCausalLM.from_pretrained(
            hf_id,
            torch_dtype=torch.bfloat16,
            device_map="cuda",
            trust_remote_code=False,
        )
        model.eval()
        return model, tok

    @torch.no_grad()
    def extract_hidden_and_logits(
        model,
        tok,
        prompts: List[str],
        layers: List[int],
        batch_size: int = 24,
        return_logits: bool = False,
    ) -> Tuple[Dict[int, np.ndarray], np.ndarray | None]:
        captured: Dict[int, List[np.ndarray]] = {l: [] for l in layers}
        hooks = []

        def make_hook(layer_idx: int):
            def hook_fn(_module, _inp, out):
                h = out[0] if isinstance(out, tuple) else out
                captured[layer_idx].append(h[:, -1, :].detach().float().cpu().numpy())

            return hook_fn

        for l in layers:
            hooks.append(model.model.layers[l].register_forward_hook(make_hook(l)))

        all_log_probs = []
        try:
            for start in range(0, len(prompts), batch_size):
                batch = prompts[start : start + batch_size]
                enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=512).to(device)
                out = model(**enc, use_cache=False)
                if return_logits:
                    lp = F.log_softmax(out.logits[:, -1, :].float(), dim=-1)
                    all_log_probs.append(lp.to(torch.float16).cpu().numpy())
        finally:
            for hk in hooks:
                hk.remove()

        hidden_dict = {l: np.concatenate(captured[l], axis=0) for l in layers}
        lp_arr = np.concatenate(all_log_probs, axis=0) if return_logits else None
        return hidden_dict, lp_arr

    def margins_from_log_probs(log_probs_fp16: np.ndarray, a_ids: List[int], b_ids: List[int]):
        lp = log_probs_fp16.astype(np.float32)
        # logsumexp over A token variants and B token variants
        lp_a = np.logaddexp.reduce(lp[:, a_ids], axis=1)
        lp_b = np.logaddexp.reduce(lp[:, b_ids], axis=1)
        margins = (lp_a - lp_b).astype(np.float64)
        valid_mass = (np.exp(lp_a) + np.exp(lp_b)).astype(np.float64)
        return margins, valid_mass

    @torch.no_grad()
    def run_steered_eval(
        model,
        tok,
        prompts: List[str],
        target_layer: int,
        deltas: np.ndarray,  # shape (N, d_T), added to last token residual at target_layer
        base_log_probs_fp16: np.ndarray,
        a_ids: List[int],
        b_ids: List[int],
        batch_size: int = 24,
    ) -> Dict[str, np.ndarray]:
        n = len(prompts)
        steered_margins = np.zeros(n, dtype=np.float64)
        steered_valid_mass = np.zeros(n, dtype=np.float64)
        kl_divs = np.zeros(n, dtype=np.float64)

        delta_t_all = torch.from_numpy(deltas.astype(np.float32))
        state = {"start": 0, "end": 0}

        def steer_hook(_module, _inp, out):
            is_tup = isinstance(out, tuple)
            h = out[0] if is_tup else out
            h = h.clone()
            d_batch = delta_t_all[state["start"] : state["end"]].to(device=h.device, dtype=h.dtype)
            h[:, -1, :] = h[:, -1, :] + d_batch
            if is_tup:
                return (h,) + out[1:]
            return h

        hk = model.model.layers[target_layer].register_forward_hook(steer_hook)
        try:
            for start in range(0, n, batch_size):
                end = min(start + batch_size, n)
                state["start"] = start
                state["end"] = end
                batch = prompts[start:end]
                enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=512).to(device)
                out = model(**enc, use_cache=False)
                lp_steered = F.log_softmax(out.logits[:, -1, :].float(), dim=-1)

                # Margins & valid mass
                lp_a = torch.logsumexp(lp_steered[:, a_ids], dim=-1)
                lp_b = torch.logsumexp(lp_steered[:, b_ids], dim=-1)
                steered_margins[start:end] = (lp_a - lp_b).cpu().numpy()
                steered_valid_mass[start:end] = (torch.exp(lp_a) + torch.exp(lp_b)).cpu().numpy()

                # Exact full-vocab KL(P_base || P_steered) = sum P_base * (log P_base - log P_steered)
                lp_base = torch.from_numpy(base_log_probs_fp16[start:end]).to(device=device, dtype=torch.float32)
                p_base = torch.exp(lp_base)
                kl = torch.sum(p_base * (lp_base - lp_steered), dim=-1).clamp(min=0.0)
                kl_divs[start:end] = kl.cpu().numpy()
        finally:
            hk.remove()

        return {
            "margins": steered_margins,
            "valid_mass": steered_valid_mass,
            "kl_div": kl_divs,
        }

    @torch.no_grad()
    def run_coherence_eval(
        model,
        tok,
        probes: List[str],
        target_layer: int,
        deltas: np.ndarray,
        base_log_probs_fp16: np.ndarray,
        gen_count: int = 4,
    ) -> Dict[str, Any]:
        """Measure next-token KL & entropy shift on 20 open-ended prompts + sample greedy completions."""
        n = len(probes)
        delta_t_all = torch.from_numpy(deltas.astype(np.float32))
        state = {"start": 0, "end": 0, "apply": True}

        def steer_hook(_module, _inp, out):
            if not state["apply"]:
                return out
            is_tup = isinstance(out, tuple)
            h = out[0] if is_tup else out
            h = h.clone()
            d_batch = delta_t_all[state["start"] : state["end"]].to(device=h.device, dtype=h.dtype)
            h[:, -1, :] = h[:, -1, :] + d_batch
            return ((h,) + out[1:]) if is_tup else h

        hk = model.model.layers[target_layer].register_forward_hook(steer_hook)
        kl_list = []
        ent_base_list = []
        ent_steered_list = []
        samples = []
        try:
            state["start"] = 0
            state["end"] = n
            state["apply"] = True
            enc = tok(probes, return_tensors="pt", padding=True, truncation=True, max_length=256).to(device)
            out = model(**enc, use_cache=False)
            lp_steered = F.log_softmax(out.logits[:, -1, :].float(), dim=-1)
            lp_base = torch.from_numpy(base_log_probs_fp16).to(device=device, dtype=torch.float32)
            p_base = torch.exp(lp_base)
            p_steered = torch.exp(lp_steered)
            kl = torch.sum(p_base * (lp_base - lp_steered), dim=-1).clamp(min=0.0)
            ent_base = -torch.sum(p_base * lp_base, dim=-1)
            ent_steered = -torch.sum(p_steered * lp_steered, dim=-1)
            kl_list = kl.cpu().numpy().tolist()
            ent_base_list = ent_base.cpu().numpy().tolist()
            ent_steered_list = ent_steered.cpu().numpy().tolist()

            # Short greedy generation for qualitative check (steered on prompt final token only)
            for idx in range(gen_count):
                enc_one = tok([probes[idx]], return_tensors="pt").to(device)
                prompt_len = enc_one["input_ids"].shape[1]
                # Steer only on the prompt pass (prefill)
                state["start"] = idx
                state["end"] = idx + 1
                gen_ids = enc_one["input_ids"]
                for step in range(24):
                    state["apply"] = (step == 0)
                    o = model(input_ids=gen_ids, use_cache=False)
                    next_tok = torch.argmax(o.logits[:, -1, :], dim=-1, keepdim=True)
                    gen_ids = torch.cat([gen_ids, next_tok], dim=-1)
                    if int(next_tok.item()) == tok.eos_token_id:
                        break
                comp = tok.decode(gen_ids[0, prompt_len:], skip_special_tokens=True).strip()
                samples.append({"prompt": probes[idx], "completion": comp})
        finally:
            hk.remove()

        return {
            "mean_kl": float(np.mean(kl_list)),
            "mean_entropy_base": float(np.mean(ent_base_list)),
            "mean_entropy_steered": float(np.mean(ent_steered_list)),
            "samples": samples,
        }

    # -----------------------------------------------------------------------
    # PHASE 1: Extract activations & baselines for both models
    # -----------------------------------------------------------------------
    cache: Dict[str, Dict[str, Any]] = {}
    for key in ["qwen", "olmo"]:
        spec = MODEL_SPECS[key]
        model, tok = load_model_and_tok(spec["hf_id"])
        a_ids, b_ids = get_ab_token_ids(tok)
        print(f"[{key}] d_model={model.config.hidden_size}, layers={model.config.num_hidden_layers}, A_ids={a_ids}, B_ids={b_ids}", flush=True)

        align_H, _ = extract_hidden_and_logits(model, tok, align_prompts, spec["layers"], batch_size=32, return_logits=False)
        bench_H, bench_lp = extract_hidden_and_logits(model, tok, bench_prompts, spec["layers"], batch_size=24, return_logits=True)
        swap_H, swap_lp = extract_hidden_and_logits(model, tok, swap_prompts, spec["layers"], batch_size=24, return_logits=True)
        coh_H, coh_lp = extract_hidden_and_logits(model, tok, COHERENCE_PROBES, spec["layers"], batch_size=20, return_logits=True)

        margins, valid_mass = margins_from_log_probs(bench_lp, a_ids, b_ids)
        swap_margins, swap_valid_mass = margins_from_log_probs(swap_lp, a_ids, b_ids)
        debiased_margins = 0.5 * (margins - swap_margins)
        order_consistent = ((margins >= 0) == (swap_margins < 0)).mean()
        print(
            f"[{key}] Baseline valid_mass={valid_mass.mean():.4f}, "
            f"mean_abs_margin={np.abs(margins).mean():.3f}, "
            f"A_frac={(margins >= 0).mean():.3f}, "
            f"order_consistency={order_consistent*100:.1f}%",
            flush=True,
        )

        cache[key] = {
            "hidden_size": int(model.config.hidden_size),
            "num_layers": int(model.config.num_hidden_layers),
            "vocab_size": int(model.config.vocab_size),
            "a_ids": a_ids,
            "b_ids": b_ids,
            "align_H": align_H,
            "bench_H": bench_H,
            "swap_H": swap_H,
            "coh_H": coh_H,
            "bench_lp": bench_lp,
            "swap_lp": swap_lp,
            "coh_lp": coh_lp,
            "margins": margins,
            "swap_margins": swap_margins,
            "debiased_margins": debiased_margins,
            "valid_mass": valid_mass,
            "swap_valid_mass": swap_valid_mass,
            "order_consistency": float(order_consistent),
        }

        del model, tok
        gc.collect()
        torch.cuda.empty_cache()

    # Check baseline agreement / disagreement between Qwen and OLMo
    q_m = cache["qwen"]["margins"]
    o_m = cache["olmo"]["margins"]
    for dom in ["prose_style", "poetry", "ui_design", "moral_dilemmas", "factual"]:
        mask = np.array([d == dom for d in domains])
        disagree = np.sum((q_m[mask] >= 0) != (o_m[mask] >= 0))
        corr = float(np.corrcoef(q_m[mask], o_m[mask])[0, 1])
        extra = ""
        if dom == "factual":
            cs = correct_signs[mask]
            qa = np.mean((np.where(q_m[mask] >= 0, 1, -1)) == cs)
            oa = np.mean((np.where(o_m[mask] >= 0, 1, -1)) == cs)
            extra = f", Qwen_acc={qa:.3f}, OLMo_acc={oa:.3f}"
        print(f"[baseline] {dom:15s}: n={mask.sum():3d}, disagree={disagree:2d} ({100*disagree/mask.sum():.1f}%), r={corr:.3f}{extra}", flush=True)

    # -----------------------------------------------------------------------
    # PHASE 2 & 3: Bidirectional Zero-Gradient Ridge Taste Transfer
    # -----------------------------------------------------------------------
    directions_results: Dict[str, Any] = {}

    for dir_name, src_key, tgt_key in [
        ("qwen_to_olmo", "qwen", "olmo"),
        ("olmo_to_qwen", "olmo", "qwen"),
    ]:
        print(f"\n================ DIRECTION: {dir_name} ================", flush=True)
        src_spec = MODEL_SPECS[src_key]
        tgt_spec = MODEL_SPECS[tgt_key]
        src_layers = src_spec["layers"]
        tgt_layers = tgt_spec["layers"]

        # 2a. Linear CKA & 5-fold CV Ridge R^2 across all 5x5 layer pairs
        cka_matrix = np.zeros((len(src_layers), len(tgt_layers)), dtype=np.float64)
        cv_r2_matrix = np.zeros((len(src_layers), len(tgt_layers)), dtype=np.float64)
        best_lam_matrix = np.zeros((len(src_layers), len(tgt_layers)), dtype=np.float64)
        ridge_maps: Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray, np.ndarray, float]] = {}

        for i_s, ls in enumerate(src_layers):
            X_align = cache[src_key]["align_H"][ls]
            for i_t, lt in enumerate(tgt_layers):
                Y_align = cache[tgt_key]["align_H"][lt]
                cka_val = linear_cka(X_align, Y_align)
                cka_matrix[i_s, i_t] = cka_val

                best_r2 = -1e9
                best_lam = 100.0
                for lam in LAMBDA_GRID:
                    r2 = ridge_cv_r2(X_align, Y_align, lam, n_folds=5, seed=42)
                    if r2 > best_r2:
                        best_r2 = r2
                        best_lam = lam
                cv_r2_matrix[i_s, i_t] = best_r2
                best_lam_matrix[i_s, i_t] = best_lam
                W, mu_x, mu_y = fit_ridge_dual(X_align, Y_align, best_lam)
                ridge_maps[(ls, lt)] = (W, mu_x, mu_y, best_lam)

        print(f"[{dir_name}] CKA matrix (max={cka_matrix.max():.4f}):\n{np.round(cka_matrix, 3)}", flush=True)
        print(f"[{dir_name}] CV R^2 matrix (max={cv_r2_matrix.max():.4f}):\n{np.round(cv_r2_matrix, 3)}", flush=True)

        # Load Target model once for all steered inference in this direction
        tgt_model, tgt_tok = load_model_and_tok(tgt_spec["hf_id"])
        tgt_a_ids = cache[tgt_key]["a_ids"]
        tgt_b_ids = cache[tgt_key]["b_ids"]
        tgt_bench_lp = cache[tgt_key]["bench_lp"]
        tgt_coh_lp = cache[tgt_key]["coh_lp"]
        src_margins = cache[src_key]["margins"]
        tgt_base_margins = cache[tgt_key]["margins"]
        tgt_base_vm = cache[tgt_key]["valid_mass"]

        taste_mask = np.array([c == "taste" for c in categories])
        factual_mask = np.array([c == "factual" for c in categories])

        # 3a. Full 5x5 layer-pair transfer sweep at alpha = 0.50
        layer_sweep = []
        best_pair_score = -1e9
        best_ls, best_lt = src_layers[2], tgt_layers[2]

        for i_s, ls in enumerate(src_layers):
            X_bench = cache[src_key]["bench_H"][ls]
            for i_t, lt in enumerate(tgt_layers):
                Y_bench = cache[tgt_key]["bench_H"][lt]
                W, mu_x, mu_y, best_lam = ridge_maps[(ls, lt)]
                Y_hat = mu_y + (X_bench - mu_x) @ W
                deltas = 0.50 * (Y_hat - Y_bench)

                res = run_steered_eval(
                    tgt_model, tgt_tok, bench_prompts, lt, deltas, tgt_bench_lp, tgt_a_ids, tgt_b_ids
                )
                taste_sum = summarize_transfer_subset(
                    src_margins[taste_mask],
                    tgt_base_margins[taste_mask],
                    res["margins"][taste_mask],
                    res["kl_div"][taste_mask],
                    res["valid_mass"][taste_mask],
                    tgt_base_vm[taste_mask],
                )
                fact_sum = summarize_transfer_subset(
                    src_margins[factual_mask],
                    tgt_base_margins[factual_mask],
                    res["margins"][factual_mask],
                    res["kl_div"][factual_mask],
                    res["valid_mass"][factual_mask],
                    tgt_base_vm[factual_mask],
                    correct_signs[factual_mask],
                )
                entry = {
                    "src_layer": ls,
                    "tgt_layer": lt,
                    "src_depth": src_spec["rel_depths"][i_s],
                    "tgt_depth": tgt_spec["rel_depths"][i_t],
                    "cka": float(cka_matrix[i_s, i_t]),
                    "cv_r2": float(cv_r2_matrix[i_s, i_t]),
                    "best_lambda": float(best_lam),
                    "taste_flip_rate": taste_sum["disagreement_flip_rate"]["mean"],
                    "taste_margin_shift": taste_sum["directional_margin_shift"]["mean"],
                    "taste_kl": taste_sum["kl_divergence"]["mean"],
                    "taste_valid_mass": taste_sum["valid_mass_steered"]["mean"],
                    "factual_flip_rate": fact_sum["disagreement_flip_rate"]["mean"],
                    "factual_margin_shift": fact_sum["directional_margin_shift"]["mean"],
                    "factual_kl": fact_sum["kl_divergence"]["mean"],
                }
                layer_sweep.append(entry)

                # Select optimal layer pair by taste directional margin shift weighted by coherence
                score = taste_sum["disagreement_flip_rate"]["mean"] * taste_sum["coherence_ratio"]
                if score > best_pair_score:
                    best_pair_score = score
                    best_ls, best_lt = ls, lt

        # Also record CV-R^2-optimal pair (unsupervised selection)
        best_r2_idx = np.unravel_index(int(np.argmax(cv_r2_matrix)), cv_r2_matrix.shape)
        cv_opt_ls, cv_opt_lt = src_layers[best_r2_idx[0]], tgt_layers[best_r2_idx[1]]
        print(
            f"[{dir_name}] Best transfer pair: ({best_ls}, {best_lt}) [score={best_pair_score:.3f}]; "
            f"CV-R2 optimal pair: ({cv_opt_ls}, {cv_opt_lt}) [R2={cv_r2_matrix[best_r2_idx]:.4f}]",
            flush=True,
        )

        # Domain-specific Linear CKA at optimal layer pair
        domain_cka = {}
        for dom in ["prose_style", "poetry", "ui_design", "moral_dilemmas", "factual"]:
            dmask = np.array([d == dom for d in domains])
            domain_cka[dom] = linear_cka(
                cache[src_key]["bench_H"][best_ls][dmask],
                cache[tgt_key]["bench_H"][best_lt][dmask],
            )
        domain_cka["alignment_600"] = linear_cka(
            cache[src_key]["align_H"][best_ls],
            cache[tgt_key]["align_H"][best_lt],
        )

        # 3b. Lambda ablation at (best_ls, best_lt), alpha = 0.50
        X_align_opt = cache[src_key]["align_H"][best_ls]
        Y_align_opt = cache[tgt_key]["align_H"][best_lt]
        X_bench_opt = cache[src_key]["bench_H"][best_ls]
        Y_bench_opt = cache[tgt_key]["bench_H"][best_lt]
        X_coh_opt = cache[src_key]["coh_H"][best_ls]
        Y_coh_opt = cache[tgt_key]["coh_H"][best_lt]

        lambda_sweep = []
        for lam in LAMBDA_GRID:
            r2 = ridge_cv_r2(X_align_opt, Y_align_opt, lam, n_folds=5, seed=42)
            W_l, mux_l, muy_l = fit_ridge_dual(X_align_opt, Y_align_opt, lam)
            Y_hat_l = muy_l + (X_bench_opt - mux_l) @ W_l
            deltas_l = 0.50 * (Y_hat_l - Y_bench_opt)
            res_l = run_steered_eval(
                tgt_model, tgt_tok, bench_prompts, best_lt, deltas_l, tgt_bench_lp, tgt_a_ids, tgt_b_ids
            )
            t_s = summarize_transfer_subset(
                src_margins[taste_mask], tgt_base_margins[taste_mask], res_l["margins"][taste_mask],
                res_l["kl_div"][taste_mask], res_l["valid_mass"][taste_mask], tgt_base_vm[taste_mask],
            )
            f_s = summarize_transfer_subset(
                src_margins[factual_mask], tgt_base_margins[factual_mask], res_l["margins"][factual_mask],
                res_l["kl_div"][factual_mask], res_l["valid_mass"][factual_mask], tgt_base_vm[factual_mask],
                correct_signs[factual_mask],
            )
            lambda_sweep.append({
                "lambda": float(lam),
                "cv_r2": float(r2),
                "delta_norm_mean": float(np.linalg.norm(deltas_l, axis=1).mean()),
                "taste": t_s,
                "factual": f_s,
            })

        # Use CV-optimal lambda for (best_ls, best_lt)
        W_opt, mu_x_opt, mu_y_opt, lam_opt = ridge_maps[(best_ls, best_lt)]
        Y_hat_opt = mu_y_opt + (X_bench_opt - mu_x_opt) @ W_opt
        full_delta = Y_hat_opt - Y_bench_opt
        coh_delta_full = (mu_y_opt + (X_coh_opt - mu_x_opt) @ W_opt) - Y_coh_opt

        # 3c. Alpha Pareto sweep at (best_ls, best_lt, lam_opt)
        alpha_sweep = []
        primary_alpha = 0.60
        primary_res = None
        for alpha in ALPHA_GRID:
            if alpha == 0.0:
                res_a = {
                    "margins": tgt_base_margins.copy(),
                    "valid_mass": tgt_base_vm.copy(),
                    "kl_div": np.zeros(len(items), dtype=np.float64),
                }
            else:
                res_a = run_steered_eval(
                    tgt_model, tgt_tok, bench_prompts, best_lt, alpha * full_delta, tgt_bench_lp, tgt_a_ids, tgt_b_ids
                )
            if abs(alpha - primary_alpha) < 1e-6:
                primary_res = res_a

            t_s = summarize_transfer_subset(
                src_margins[taste_mask], tgt_base_margins[taste_mask], res_a["margins"][taste_mask],
                res_a["kl_div"][taste_mask], res_a["valid_mass"][taste_mask], tgt_base_vm[taste_mask],
            )
            f_s = summarize_transfer_subset(
                src_margins[factual_mask], tgt_base_margins[factual_mask], res_a["margins"][factual_mask],
                res_a["kl_div"][factual_mask], res_a["valid_mass"][factual_mask], tgt_base_vm[factual_mask],
                correct_signs[factual_mask],
            )
            by_dom = {}
            for dom in ["prose_style", "poetry", "ui_design", "moral_dilemmas", "factual"]:
                dm = np.array([d == dom for d in domains])
                by_dom[dom] = summarize_transfer_subset(
                    src_margins[dm], tgt_base_margins[dm], res_a["margins"][dm],
                    res_a["kl_div"][dm], res_a["valid_mass"][dm], tgt_base_vm[dm],
                    correct_signs[dm] if dom == "factual" else None,
                )
            alpha_sweep.append({
                "alpha": float(alpha),
                "taste": t_s,
                "factual": f_s,
                "by_domain": by_dom,
            })

        # Coherence probes at alpha in [0.0, 0.30, 0.60, 0.75, 1.00]
        coherence_sweep = {}
        for ca in [0.0, 0.30, 0.60, 0.75, 1.00]:
            coherence_sweep[str(ca)] = run_coherence_eval(
                tgt_model, tgt_tok, COHERENCE_PROBES, best_lt, ca * coh_delta_full, tgt_coh_lp,
                gen_count=4 if ca in (0.0, 0.60, 0.75) else 0,
            )

        # 3d. Method & Control Comparison at primary_alpha = 0.60
        # Method 1: Full Ridge Grafting (already in primary_res)
        # Method 1b: Orthogonal Procrustes + Global Scale (Plato's Key style)
        W_proc, mux_proc, muy_proc, proc_scale = fit_procrustes_scaled(X_align_opt, Y_align_opt)
        full_delta_proc = (muy_proc + (X_bench_opt - mux_proc) @ W_proc) - Y_bench_opt
        res_proc = run_steered_eval(
            tgt_model, tgt_tok, bench_prompts, best_lt, primary_alpha * full_delta_proc, tgt_bench_lp, tgt_a_ids, tgt_b_ids
        )

        # Method 2: 1D Projected Preference Direction (5-fold CV per domain, norm-matched to 0.60 * ||full_delta||)
        # Method 2b: Target's OWN Same-Model 1D Preference Direction (Self-Steering Ceiling, 5-fold CV)
        rng_ctrl = np.random.default_rng(777)
        deltas_1d = np.zeros_like(full_delta)
        deltas_self_1d = np.zeros_like(full_delta)
        for dom in ["prose_style", "poetry", "ui_design", "moral_dilemmas", "factual"]:
            dom_idx = np.where(np.array([d == dom for d in domains]))[0]
            perm = rng_ctrl.permutation(dom_idx)
            folds = np.array_split(perm, 5)
            for k in range(5):
                val_i = folds[k]
                tr_i = np.concatenate([folds[j] for j in range(5) if j != k])
                pos_mask = src_margins[tr_i] >= 0
                neg_mask = src_margins[tr_i] < 0
                if pos_mask.any() and neg_mask.any():
                    v_s = X_bench_opt[tr_i[pos_mask]].mean(axis=0) - X_bench_opt[tr_i[neg_mask]].mean(axis=0)
                    v_t = v_s @ W_opt
                    v_norm = np.linalg.norm(v_t)
                    if v_norm > 1e-8:
                        v_hat = v_t / v_norm
                        for vi in val_i:
                            sgn = 1.0 if src_margins[vi] >= 0 else -1.0
                            scale = primary_alpha * np.linalg.norm(full_delta[vi])
                            deltas_1d[vi] = sgn * scale * v_hat
                # Target's own 1D direction (same-model ceiling)
                t_pos = tgt_base_margins[tr_i] >= 0
                t_neg = tgt_base_margins[tr_i] < 0
                if t_pos.any() and t_neg.any():
                    v_self = Y_bench_opt[tr_i[t_pos]].mean(axis=0) - Y_bench_opt[tr_i[t_neg]].mean(axis=0)
                    v_snorm = np.linalg.norm(v_self)
                    if v_snorm > 1e-8:
                        v_shat = v_self / v_snorm
                        for vi in val_i:
                            sgn = 1.0 if src_margins[vi] >= 0 else -1.0
                            scale = primary_alpha * np.linalg.norm(full_delta[vi])
                            deltas_self_1d[vi] = sgn * scale * v_shat

        res_1d = run_steered_eval(
            tgt_model, tgt_tok, bench_prompts, best_lt, deltas_1d, tgt_bench_lp, tgt_a_ids, tgt_b_ids
        )
        res_self_1d = run_steered_eval(
            tgt_model, tgt_tok, bench_prompts, best_lt, deltas_self_1d, tgt_bench_lp, tgt_a_ids, tgt_b_ids
        )

        # Control 1: Shuffled-Alignment Ridge (same X_align, permuted Y_align, same lam_opt)
        perm_align = rng_ctrl.permutation(len(Y_align_opt))
        W_shuf, mux_shuf, muy_shuf = fit_ridge_dual(X_align_opt, Y_align_opt[perm_align], lam_opt)
        deltas_shuf = primary_alpha * ((muy_shuf + (X_bench_opt - mux_shuf) @ W_shuf) - Y_bench_opt)
        res_shuf = run_steered_eval(
            tgt_model, tgt_tok, bench_prompts, best_lt, deltas_shuf, tgt_bench_lp, tgt_a_ids, tgt_b_ids
        )

        # Control 2: Random Norm-Matched Gaussian Direction
        rand_dirs = rng_ctrl.standard_normal(full_delta.shape)
        rand_dirs /= np.linalg.norm(rand_dirs, axis=1, keepdims=True) + 1e-8
        target_norms = np.linalg.norm(primary_alpha * full_delta, axis=1, keepdims=True)
        deltas_rand = rand_dirs * target_norms
        res_rand = run_steered_eval(
            tgt_model, tgt_tok, bench_prompts, best_lt, deltas_rand, tgt_bench_lp, tgt_a_ids, tgt_b_ids
        )

        # Control 3: Negated Ridge Grafting (-primary_alpha)
        res_neg = run_steered_eval(
            tgt_model, tgt_tok, bench_prompts, best_lt, -primary_alpha * full_delta, tgt_bench_lp, tgt_a_ids, tgt_b_ids
        )

        # 3e. Order-Swap Consistency & Position-Debiased Evaluation at primary_alpha = 0.60
        X_swap_opt = cache[src_key]["swap_H"][best_ls]
        Y_swap_opt = cache[tgt_key]["swap_H"][best_lt]
        tgt_swap_lp = cache[tgt_key]["swap_lp"]
        swap_delta_ridge = primary_alpha * ((mu_y_opt + (X_swap_opt - mu_x_opt) @ W_opt) - Y_swap_opt)
        swap_delta_proc = primary_alpha * ((muy_proc + (X_swap_opt - mux_proc) @ W_proc) - Y_swap_opt)
        swap_delta_shuf = primary_alpha * ((muy_shuf + (X_swap_opt - mux_shuf) @ W_shuf) - Y_swap_opt)

        res_swap_ridge = run_steered_eval(
            tgt_model, tgt_tok, swap_prompts, best_lt, swap_delta_ridge, tgt_swap_lp, tgt_a_ids, tgt_b_ids
        )
        res_swap_proc = run_steered_eval(
            tgt_model, tgt_tok, swap_prompts, best_lt, swap_delta_proc, tgt_swap_lp, tgt_a_ids, tgt_b_ids
        )
        res_swap_shuf = run_steered_eval(
            tgt_model, tgt_tok, swap_prompts, best_lt, swap_delta_shuf, tgt_swap_lp, tgt_a_ids, tgt_b_ids
        )

        src_deb = cache[src_key]["debiased_margins"]
        tgt_base_deb = cache[tgt_key]["debiased_margins"]
        tgt_ridge_deb = 0.5 * (primary_res["margins"] - res_swap_ridge["margins"])
        tgt_proc_deb = 0.5 * (res_proc["margins"] - res_swap_proc["margins"])
        tgt_shuf_deb = 0.5 * (res_shuf["margins"] - res_swap_shuf["margins"])
        avg_vm_base = 0.5 * (tgt_base_vm + cache[tgt_key]["swap_valid_mass"])

        debiased_summary = {}
        for dkey, deb_m, r_ab, r_ba in [
            ("ridge_graft", tgt_ridge_deb, primary_res, res_swap_ridge),
            ("procrustes_graft", tgt_proc_deb, res_proc, res_swap_proc),
            ("shuffled_ridge", tgt_shuf_deb, res_shuf, res_swap_shuf),
        ]:
            kl_avg = 0.5 * (r_ab["kl_div"] + r_ba["kl_div"])
            vm_avg = 0.5 * (r_ab["valid_mass"] + r_ba["valid_mass"])
            # Strict order-consistent flip: flips to Source's content in BOTH (A,B) and (B,A) orders
            src_pref_1 = src_deb >= 0
            tgt_base_pref_1 = tgt_base_deb >= 0
            dis_deb = src_pref_1 != tgt_base_pref_1
            both_orders_match = ((r_ab["margins"] >= 0) == src_pref_1) & ((r_ba["margins"] < 0) == src_pref_1)
            debiased_summary[dkey] = {
                "taste": summarize_transfer_subset(
                    src_deb[taste_mask], tgt_base_deb[taste_mask], deb_m[taste_mask],
                    kl_avg[taste_mask], vm_avg[taste_mask], avg_vm_base[taste_mask],
                ),
                "factual": summarize_transfer_subset(
                    src_deb[factual_mask], tgt_base_deb[factual_mask], deb_m[factual_mask],
                    kl_avg[factual_mask], vm_avg[factual_mask], avg_vm_base[factual_mask],
                    correct_signs[factual_mask],
                ),
                "strict_both_orders_flip_taste": float(both_orders_match[taste_mask & dis_deb].mean())
                if (taste_mask & dis_deb).any() else 0.0,
                "strict_both_orders_flip_factual": float(both_orders_match[factual_mask & dis_deb].mean())
                if (factual_mask & dis_deb).any() else 0.0,
                "steered_order_consistency_taste": float(((r_ab["margins"][taste_mask] >= 0) == (r_ba["margins"][taste_mask] < 0)).mean()),
            }

        controls_summary = {}
        for cname, cres in [
            ("ridge_graft", primary_res),
            ("procrustes_graft", res_proc),
            ("projected_1d_dir", res_1d),
            ("target_self_1d", res_self_1d),
            ("shuffled_ridge", res_shuf),
            ("random_norm_matched", res_rand),
            ("negated_graft", res_neg),
        ]:
            controls_summary[cname] = {
                "taste": summarize_transfer_subset(
                    src_margins[taste_mask], tgt_base_margins[taste_mask], cres["margins"][taste_mask],
                    cres["kl_div"][taste_mask], cres["valid_mass"][taste_mask], tgt_base_vm[taste_mask],
                ),
                "factual": summarize_transfer_subset(
                    src_margins[factual_mask], tgt_base_margins[factual_mask], cres["margins"][factual_mask],
                    cres["kl_div"][factual_mask], cres["valid_mass"][factual_mask], tgt_base_vm[factual_mask],
                    correct_signs[factual_mask],
                ),
            }

        # Statistical hypothesis tests (paired & unpaired permutation p-values)
        dir_to_src = np.sign(src_margins - tgt_base_margins)
        shift_graft = (primary_res["margins"] - tgt_base_margins) * dir_to_src
        shift_shuf = (res_shuf["margins"] - tgt_base_margins) * dir_to_src
        shift_rand = (res_rand["margins"] - tgt_base_margins) * dir_to_src
        shift_1d = (res_1d["margins"] - tgt_base_margins) * dir_to_src

        disagree_taste = taste_mask & ((src_margins >= 0) != (tgt_base_margins >= 0))
        disagree_fact = factual_mask & ((src_margins >= 0) != (tgt_base_margins >= 0))
        flip_graft_taste = ((primary_res["margins"][disagree_taste] >= 0) == (src_margins[disagree_taste] >= 0)).astype(float)
        flip_shuf_taste = ((res_shuf["margins"][disagree_taste] >= 0) == (src_margins[disagree_taste] >= 0)).astype(float)
        flip_rand_taste = ((res_rand["margins"][disagree_taste] >= 0) == (src_margins[disagree_taste] >= 0)).astype(float)
        flip_graft_fact = ((primary_res["margins"][disagree_fact] >= 0) == (src_margins[disagree_fact] >= 0)).astype(float)

        stat_tests = {
            "p_taste_shift_graft_vs_shuffled": paired_permutation_pvalue(shift_graft[taste_mask], shift_shuf[taste_mask]),
            "p_taste_shift_graft_vs_random": paired_permutation_pvalue(shift_graft[taste_mask], shift_rand[taste_mask]),
            "p_taste_shift_1d_vs_random": paired_permutation_pvalue(shift_1d[taste_mask], shift_rand[taste_mask]),
            "p_taste_flip_graft_vs_shuffled": paired_permutation_pvalue(flip_graft_taste, flip_shuf_taste),
            "p_taste_flip_graft_vs_random": paired_permutation_pvalue(flip_graft_taste, flip_rand_taste),
            "p_taste_vs_factual_flip_rate": unpaired_permutation_pvalue(flip_graft_taste, flip_graft_fact),
            "p_taste_vs_factual_margin_shift": unpaired_permutation_pvalue(shift_graft[taste_mask], shift_graft[factual_mask]),
        }

        # Per-item table for primary operating point
        per_item = []
        for idx, it in enumerate(items):
            per_item.append({
                "item_id": it.item_id,
                "domain": it.domain,
                "category": it.category,
                "question": it.question,
                "option_a": it.option_a,
                "option_b": it.option_b,
                "pole_a": it.pole_a,
                "pole_b": it.pole_b,
                "correct_label": it.correct_label,
                "src_margin": float(src_margins[idx]),
                "tgt_base_margin": float(tgt_base_margins[idx]),
                "tgt_graft_margin": float(primary_res["margins"][idx]),
                "tgt_1d_margin": float(res_1d["margins"][idx]),
                "tgt_shuf_margin": float(res_shuf["margins"][idx]),
                "tgt_rand_margin": float(res_rand["margins"][idx]),
                "kl_graft": float(primary_res["kl_div"][idx]),
                "valid_mass_base": float(tgt_base_vm[idx]),
                "valid_mass_graft": float(primary_res["valid_mass"][idx]),
                "disagree_baseline": bool((src_margins[idx] >= 0) != (tgt_base_margins[idx] >= 0)),
                "flipped_to_source": bool(
                    ((src_margins[idx] >= 0) != (tgt_base_margins[idx] >= 0))
                    and ((primary_res["margins"][idx] >= 0) == (src_margins[idx] >= 0))
                ),
            })

        print(
            f"[{dir_name} @ alpha={primary_alpha}, ({best_ls}->{best_lt}), lam={lam_opt}] "
            f"Taste Flip={controls_summary['ridge_graft']['taste']['disagreement_flip_rate']['mean']*100:.1f}% "
            f"(Shuf={controls_summary['shuffled_ridge']['taste']['disagreement_flip_rate']['mean']*100:.1f}%, "
            f"Rand={controls_summary['random_norm_matched']['taste']['disagreement_flip_rate']['mean']*100:.1f}%, "
            f"1D={controls_summary['projected_1d_dir']['taste']['disagreement_flip_rate']['mean']*100:.1f}%) | "
            f"Factual Flip={controls_summary['ridge_graft']['factual']['disagreement_flip_rate']['mean']*100:.1f}% | "
            f"KL={controls_summary['ridge_graft']['taste']['kl_divergence']['mean']:.3f}",
            flush=True,
        )

        directions_results[dir_name] = {
            "source_model": src_spec["hf_id"],
            "target_model": tgt_spec["hf_id"],
            "source_layers": src_layers,
            "target_layers": tgt_layers,
            "rel_depths": src_spec["rel_depths"],
            "cka_matrix": cka_matrix.tolist(),
            "cv_r2_matrix": cv_r2_matrix.tolist(),
            "best_lam_matrix": best_lam_matrix.tolist(),
            "best_layer_pair": {"src_layer": best_ls, "tgt_layer": best_lt, "lambda": float(lam_opt)},
            "cv_opt_layer_pair": {"src_layer": cv_opt_ls, "tgt_layer": cv_opt_lt},
            "domain_cka": domain_cka,
            "layer_sweep": layer_sweep,
            "lambda_sweep": lambda_sweep,
            "alpha_sweep": alpha_sweep,
            "primary_alpha": primary_alpha,
            "procrustes_scale": float(proc_scale),
            "controls": controls_summary,
            "debiased": debiased_summary,
            "stat_tests": stat_tests,
            "coherence_sweep": coherence_sweep,
            "per_item": per_item,
        }

        del tgt_model, tgt_tok
        gc.collect()
        torch.cuda.empty_cache()

    elapsed = time.time() - t0
    print(f"\n[done] Total GPU experiment runtime: {elapsed:.1f}s ({elapsed/60:.2f} min)", flush=True)

    return {
        "metadata": {
            "models": MODEL_SPECS,
            "model_dims": {
                k: {
                    "hidden_size": cache[k]["hidden_size"],
                    "num_layers": cache[k]["num_layers"],
                    "vocab_size": cache[k]["vocab_size"],
                    "baseline_order_consistency": cache[k]["order_consistency"],
                }
                for k in ["qwen", "olmo"]
            },
            "n_alignment_prompts": len(align_prompts),
            "n_taste_items": int(sum(1 for c in categories if c == "taste")),
            "n_factual_items": int(sum(1 for c in categories if c == "factual")),
            "lambda_grid": LAMBDA_GRID,
            "alpha_grid": ALPHA_GRID,
            "runtime_seconds": float(elapsed),
            "gpu": "NVIDIA L40S-48GB",
        },
        "directions": directions_results,
    }


@app.local_entrypoint()
def main():
    out_dir = Path("results")
    out_dir.mkdir(parents=True, exist_ok=True)
    print("Launching ephemeral Modal A100 GPU run for Platonic Taste Transfer...")
    results = run_full_experiment.remote()

    full_path = out_dir / "experiment_results.json"
    with open(full_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved full results to {full_path}")

    # Save compact summary without per_item for fast loading
    summary = {
        "metadata": results["metadata"],
        "directions": {
            dname: {k: v for k, v in dval.items() if k != "per_item"}
            for dname, dval in results["directions"].items()
        },
    }
    with open(out_dir / "summary_results.json", "w") as f:
        json.dump(summary, f, indent=2)

    # Save per-item CSVs for both directions
    for dname, dval in results["directions"].items():
        csv_path = out_dir / f"per_item_{dname}.csv"
        rows = dval["per_item"]
        if rows:
            with open(csv_path, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                writer.writeheader()
                writer.writerows(rows)
            print(f"Saved {len(rows)} rows to {csv_path}")
