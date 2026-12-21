"""Run Hall of Fame evaluation across all registered submissions and render LEADERBOARD.md."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import yaml

from eval.evaluate_bpb import evaluate_submission


def fmt_params(n: int | None) -> str:
    if n is None:
        return "-"
    if n >= 1e9:
        return f"{n / 1e9:.2f}B"
    return f"{n / 1e6:.1f}M"


def render_markdown(entries: list[dict], out_path: Path, mode: str = "test") -> None:
    """Render ranked Hall of Fame Markdown leaderboard + per-domain breakdown."""
    # Sort valid submissions first by primary_bpb/combined_bpb ascending (lower is better)
    def primary_score(e: dict):
        return e.get("primary_bpb") if e.get("primary_bpb") is not None else e.get("combined_bpb")

    def sort_key(e: dict):
        passed = e.get("tokenizer_integrity", {}).get("integrity_passed", False)
        bpb = primary_score(e)
        return (0 if passed else 1, bpb if bpb is not None else 999.0)

    ranked = sorted(entries, key=sort_key)

    baseline_bpb = None
    for e in ranked:
        if e.get("is_baseline") and primary_score(e) is not None:
            baseline_bpb = primary_score(e)
            break

    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    is_val = mode == "val"
    title_suffix = "Validation Leaderboard (Live)" if is_val else "Final Leaderboard (Private Test)"
    metric_note = (
        "> **Primary Metric**: **Macro Validation BPB** across all public `val` domains (lower is better, tokenizer-agnostic). Final rankings will be computed on instructor-private `test_id` + `test_ood`."
        if is_val
        else "> **Primary Metric**: **Combined BPB** = `0.5 × Macro Test-ID BPB + 0.5 × Macro Test-OOD BPB` (lower is better, tokenizer-agnostic)."
    )

    lines = [
        f"# Polish Small LM Competition — Hall of Fame: {title_suffix}",
        "",
        f"_Last updated: {now}_",
        "",
        metric_note,
        "> Models must be trained **from scratch** exclusively on the competition `train` split.",
        "",
        "## Overall Leaderboard",
        "",
    ]

    if is_val:
        lines.extend([
            "| Rank | Team | Model | Val BPB | Δ vs Baseline | Params | Vocab | GPU-h | Eval tok/s | Tokenizer |",
            "|---:|---|---|---:|---:|---:|---:|---:|---:|:---:|",
        ])
    else:
        lines.extend([
            "| Rank | Team | Model | Combined BPB | Test-ID BPB | Test-OOD BPB | Δ vs Baseline | Params | Vocab | GPU-h | Eval tok/s | Tokenizer |",
            "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|",
        ])

    for idx, e in enumerate(ranked, 1):
        passed = e.get("tokenizer_integrity", {}).get("integrity_passed", False)
        tok_badge = "PASS" if passed else "FLAGGED"
        pbpb = primary_score(e)
        if baseline_bpb is not None and pbpb is not None:
            delta = pbpb - baseline_bpb
            delta_str = f"{delta:+.4f}" if not e.get("is_baseline") else "0.0000"
        else:
            delta_str = "-"

        team = f"**{e['team']}**" if e.get("is_baseline") else e["team"]
        model_label = f"`{e['model_name']}`"
        if is_val:
            pbpb_str = f"**{pbpb:.4f}**" if pbpb is not None else str(pbpb)
            lines.append(
                f"| {idx} | {team} | {model_label} | {pbpb_str} | {delta_str} | "
                f"{fmt_params(e.get('total_params'))} | {e.get('vocab_size', '-')} | "
                f"{e.get('reported_gpu_hours', '-')} | {e.get('eval_tokens_per_sec', '-')} | {tok_badge} |"
            )
        else:
            id_bpb = e.get("test_id_bpb")
            ood_bpb = e.get("test_ood_bpb")
            lines.append(
                f"| {idx} | {team} | {model_label} | "
                f"**{pbpb:.4f}** | {id_bpb:.4f} | {ood_bpb:.4f} | {delta_str} | "
                f"{fmt_params(e.get('total_params'))} | {e.get('vocab_size', '-')} | "
                f"{e.get('reported_gpu_hours', '-')} | {e.get('eval_tokens_per_sec', '-')} | {tok_badge} |"
                if pbpb is not None and id_bpb is not None and ood_bpb is not None
                else f"| {idx} | {team} | {model_label} | {pbpb} | {id_bpb} | {ood_bpb} | {delta_str} | "
                f"{fmt_params(e.get('total_params'))} | {e.get('vocab_size', '-')} | "
                f"{e.get('reported_gpu_hours', '-')} | {e.get('eval_tokens_per_sec', '-')} | {tok_badge} |"
            )

    # Collect all domains across splits for the breakdown matrix
    split_keys = ("val",) if is_val else ("test_id", "test_ood")
    all_domains: list[tuple[str, str]] = []
    seen_doms: set[tuple[str, str]] = set()
    for e in ranked:
        for sname in split_keys:
            for dom in sorted(e.get("splits", {}).get(sname, {}).get("per_domain", {}).keys()):
                if (sname, dom) not in seen_doms:
                    seen_doms.add((sname, dom))
                    all_domains.append((sname, dom))

    if all_domains:
        lines.extend([
            "",
            "## Per-Domain BPB Breakdown",
            "",
            "| Model | " + " | ".join(dom for _, dom in all_domains) + " |",
            "|---|" + "|".join("---:" for _ in all_domains) + "|",
        ])
        for e in ranked:
            vals = []
            for sname, dom in all_domains:
                d_bpb = (
                    e.get("splits", {})
                    .get(sname, {})
                    .get("per_domain", {})
                    .get(dom, {})
                    .get("bpb")
                )
                vals.append(f"{d_bpb:.4f}" if d_bpb is not None else "-")
            lines.append(f"| `{e['model_name']}` | " + " | ".join(vals) + " |")

    # Integrity audit table
    lines.extend([
        "",
        "## Tokenizer Integrity & Notes",
        "",
        "| Model | `<unk>` Rate | Roundtrip Ratio | Status | Notes |",
        "|---|---:|---:|:---:|---|",
    ])
    for e in ranked:
        ti = e.get("tokenizer_integrity", {})
        status = "PASS" if ti.get("integrity_passed") else "FLAGGED"
        lines.append(
            f"| `{e['model_name']}` | {ti.get('unk_rate', '-')} | "
            f"{ti.get('roundtrip_char_ratio', '-')} | {status} | {e.get('notes', '')} |"
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[hall_of_fame] Wrote leaderboard to {out_path}")


def maybe_plot(entries: list[dict], plot_path: Path, mode: str = "test") -> None:
    """Optionally generate a BPB comparison bar chart if matplotlib is installed."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return

    valid = [e for e in entries if (e.get("primary_bpb") or e.get("combined_bpb")) is not None]
    if not valid:
        return
    valid.sort(key=lambda e: e.get("primary_bpb") or e.get("combined_bpb"))
    labels = [f"{e['model_name']}\n({e['team']})" for e in valid]

    x = range(len(valid))
    fig, ax = plt.subplots(figsize=(max(6, len(valid) * 1.6), 4.5))
    if mode == "val":
        val_vals = [e.get("val_bpb") or e.get("primary_bpb") or 0.0 for e in valid]
        ax.bar(list(x), val_vals, 0.5, label="Val BPB")
        ax.set_title("Polish Small LM Competition — Validation Hall of Fame")
    else:
        width = 0.35
        id_vals = [e.get("test_id_bpb") or 0.0 for e in valid]
        ood_vals = [e.get("test_ood_bpb") or 0.0 for e in valid]
        ax.bar([i - width / 2 for i in x], id_vals, width, label="Test-ID BPB")
        ax.bar([i + width / 2 for i in x], ood_vals, width, label="Test-OOD BPB")
        ax.set_title("Polish Small LM Competition — Final Hall of Fame")
    ax.set_ylabel("Bits Per Byte (lower is better)")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, rotation=15, ha="right")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
    print(f"[hall_of_fame] Saved plot to {plot_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate registered submissions and build Hall of Fame.")
    parser.add_argument("--registry", type=Path, default=Path("hall_of_fame/submissions.yaml"))
    parser.add_argument("--test-dir", type=Path, default=Path("data/processed/private"))
    parser.add_argument(
        "--mode",
        choices=["val", "test"],
        default="test",
        help="'val' evaluates public val split (live HoF); 'test' evaluates private test_id+test_ood (final).",
    )
    parser.add_argument("--results-dir", type=Path, default=Path("hall_of_fame/results"))
    parser.add_argument("--markdown-out", type=Path, default=Path("hall_of_fame/LEADERBOARD.md"))
    parser.add_argument("--max-ctx", type=int, default=1024)
    parser.add_argument("--max-docs-per-domain", type=int, default=None)
    parser.add_argument("--force", action="store_true", help="Re-evaluate even if cached result exists.")
    args = parser.parse_args()

    reg = yaml.safe_load(args.registry.read_text(encoding="utf-8"))
    submissions = reg.get("submissions") or []
    args.results_dir.mkdir(parents=True, exist_ok=True)

    all_entries: list[dict] = []
    for sub in submissions:
        sub_id = sub["id"]
        res_file = args.results_dir / f"{sub_id}.{args.mode}.json"
        if res_file.exists() and not args.force:
            print(f"[hall_of_fame] Using cached result for {sub_id} ({args.mode}): {res_file}")
            eval_res = json.loads(res_file.read_text(encoding="utf-8"))
        else:
            eval_res = evaluate_submission(
                model_path_or_repo=sub["repo_id"],
                test_dir=args.test_dir,
                revision=sub.get("revision"),
                max_ctx=args.max_ctx,
                max_docs_per_domain=args.max_docs_per_domain,
                trust_remote_code=bool(sub.get("trust_remote_code", False)),
                mode=args.mode,
            )
            res_file.write_text(json.dumps(eval_res, indent=2, ensure_ascii=False), encoding="utf-8")

        merged = {
            "id": sub_id,
            "team": sub.get("team", sub_id),
            "model_name": sub.get("model_name", sub_id),
            "repo_id": sub["repo_id"],
            "reported_gpu_hours": sub.get("reported_gpu_hours"),
            "is_baseline": bool(sub.get("is_baseline", False)),
            "notes": sub.get("notes", ""),
            **eval_res,
        }
        all_entries.append(merged)

    (args.results_dir / f"leaderboard.{args.mode}.json").write_text(
        json.dumps(all_entries, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    render_markdown(all_entries, args.markdown_out, mode=args.mode)
    maybe_plot(all_entries, args.markdown_out.with_name(f"leaderboard_{args.mode}_plot.png"), mode=args.mode)


if __name__ == "__main__":
    main()
