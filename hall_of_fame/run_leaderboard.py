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


def render_markdown(entries: list[dict], out_path: Path) -> None:
    """Render ranked Hall of Fame Markdown leaderboard + per-domain breakdown."""
    # Sort valid submissions first by combined_bpb ascending (lower is better)
    def sort_key(e: dict):
        passed = e.get("tokenizer_integrity", {}).get("integrity_passed", False)
        bpb = e.get("combined_bpb")
        return (0 if passed else 1, bpb if bpb is not None else 999.0)

    ranked = sorted(entries, key=sort_key)

    baseline_bpb = None
    for e in ranked:
        if e.get("is_baseline") and e.get("combined_bpb") is not None:
            baseline_bpb = e["combined_bpb"]
            break

    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines = [
        "# Polish Small LM Competition — Hall of Fame",
        "",
        f"_Last updated: {now}_",
        "",
        "> **Primary Metric**: **Combined BPB** = `0.5 × Macro Test-ID BPB + 0.5 × Macro Test-OOD BPB` (lower is better, tokenizer-agnostic).",
        "> Models must be trained **from scratch** exclusively on the competition `train` split.",
        "",
        "## Overall Leaderboard",
        "",
        "| Rank | Team | Model | Combined BPB | Test-ID BPB | Test-OOD BPB | Δ vs Baseline | Params | Vocab | GPU-h | Eval tok/s | Tokenizer |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|",
    ]

    for idx, e in enumerate(ranked, 1):
        passed = e.get("tokenizer_integrity", {}).get("integrity_passed", False)
        tok_badge = "PASS" if passed else "FLAGGED"
        cbpb = e.get("combined_bpb")
        id_bpb = e.get("test_id_bpb")
        ood_bpb = e.get("test_ood_bpb")
        if baseline_bpb is not None and cbpb is not None:
            delta = cbpb - baseline_bpb
            delta_str = f"{delta:+.4f}" if not e.get("is_baseline") else "0.0000"
        else:
            delta_str = "-"

        team = f"**{e['team']}**" if e.get("is_baseline") else e["team"]
        model_label = f"`{e['model_name']}`"
        lines.append(
            f"| {idx} | {team} | {model_label} | "
            f"**{cbpb:.4f}** | {id_bpb:.4f} | {ood_bpb:.4f} | {delta_str} | "
            f"{fmt_params(e.get('total_params'))} | {e.get('vocab_size', '-')} | "
            f"{e.get('reported_gpu_hours', '-')} | {e.get('eval_tokens_per_sec', '-')} | {tok_badge} |"
            if cbpb is not None and id_bpb is not None and ood_bpb is not None
            else f"| {idx} | {team} | {model_label} | {cbpb} | {id_bpb} | {ood_bpb} | {delta_str} | "
            f"{fmt_params(e.get('total_params'))} | {e.get('vocab_size', '-')} | "
            f"{e.get('reported_gpu_hours', '-')} | {e.get('eval_tokens_per_sec', '-')} | {tok_badge} |"
        )

    # Collect all domains across splits for the breakdown matrix
    all_domains: list[tuple[str, str]] = []
    seen_doms: set[tuple[str, str]] = set()
    for e in ranked:
        for sname in ("test_id", "test_ood"):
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


def maybe_plot(entries: list[dict], plot_path: Path) -> None:
    """Optionally generate a BPB comparison bar chart if matplotlib is installed."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return

    valid = [e for e in entries if e.get("combined_bpb") is not None]
    if not valid:
        return
    valid.sort(key=lambda e: e["combined_bpb"])
    labels = [f"{e['model_name']}\n({e['team']})" for e in valid]
    id_vals = [e.get("test_id_bpb") or 0.0 for e in valid]
    ood_vals = [e.get("test_ood_bpb") or 0.0 for e in valid]

    x = range(len(valid))
    width = 0.35
    fig, ax = plt.subplots(figsize=(max(6, len(valid) * 1.6), 4.5))
    ax.bar([i - width / 2 for i in x], id_vals, width, label="Test-ID BPB")
    ax.bar([i + width / 2 for i in x], ood_vals, width, label="Test-OOD BPB")
    ax.set_ylabel("Bits Per Byte (lower is better)")
    ax.set_title("Polish Small LM Competition — Hall of Fame")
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
        res_file = args.results_dir / f"{sub_id}.json"
        if res_file.exists() and not args.force:
            print(f"[hall_of_fame] Using cached result for {sub_id}: {res_file}")
            eval_res = json.loads(res_file.read_text(encoding="utf-8"))
        else:
            eval_res = evaluate_submission(
                model_path_or_repo=sub["repo_id"],
                test_dir=args.test_dir,
                revision=sub.get("revision"),
                max_ctx=args.max_ctx,
                max_docs_per_domain=args.max_docs_per_domain,
                trust_remote_code=bool(sub.get("trust_remote_code", False)),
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

    (args.results_dir / "leaderboard.json").write_text(
        json.dumps(all_entries, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    render_markdown(all_entries, args.markdown_out)
    maybe_plot(all_entries, args.markdown_out.with_name("leaderboard_plot.png"))


if __name__ == "__main__":
    main()
