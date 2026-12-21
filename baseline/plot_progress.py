"""Lightweight live training progress plotter (PNG + mobile auto-refresh HTML + terminal ASCII).

Zero external tracking servers (no MLflow/W&B). Serve the output directory with:
    python -m http.server 8080 -d <model_dir>
and open http://localhost:8080 (auto-refreshes every 30s, mobile-friendly).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

SPARK_CHARS = "▁▂▃▄▅▆▇█"


def load_log(log_path: Path) -> tuple[list[dict], list[dict]]:
    train_rows: list[dict] = []
    val_rows: list[dict] = []
    if not log_path.exists():
        return train_rows, val_rows
    for line in log_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if "train_loss" in rec:
            train_rows.append(rec)
        if "val_loss" in rec:
            val_rows.append(rec)
    return train_rows, val_rows


def sparkline(values: list[float], width: int = 36) -> str:
    if not values:
        return "-"
    if len(values) > width:
        step = len(values) / width
        values = [values[int(i * step)] for i in range(width)]
    lo, hi = min(values), max(values)
    span = max(hi - lo, 1e-9)
    return "".join(SPARK_CHARS[min(len(SPARK_CHARS) - 1, int((v - lo) / span * (len(SPARK_CHARS) - 1)))] for v in values)


def write_mobile_html(out_dir: Path, train_rows: list[dict], val_rows: list[dict]) -> Path:
    latest_t = train_rows[-1] if train_rows else {}
    latest_v = val_rows[-1] if val_rows else {}
    best_bpb = min((r["val_bpb_est"] for r in val_rows if "val_bpb_est" in r), default=None)
    step = latest_t.get("step", "-")
    tokens_m = (latest_t.get("tokens_seen", 0) / 1e6) if latest_t else 0.0
    t_loss = latest_t.get("train_loss", "-")
    v_loss = latest_v.get("val_loss", "-")
    v_bpb = latest_v.get("val_bpb_est", "-")
    tok_s = latest_t.get("tok_per_sec", "-")
    eta = latest_t.get("eta_min", "-")

    html = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta http-equiv="refresh" content="30">
  <title>SLM Training Progress</title>
  <style>
    body {{ font-family: system-ui, sans-serif; margin: 12px; background: #111; color: #eee; }}
    img {{ max-width: 100%; height: auto; border-radius: 8px; background: #fff; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(130px, 1fr)); gap: 8px; margin: 12px 0; }}
    .card {{ background: #1e1e1e; padding: 10px; border-radius: 8px; }}
    .lbl {{ font-size: 12px; color: #aaa; }}
    .val {{ font-size: 18px; font-weight: 700; }}
  </style>
</head>
<body>
  <h3 style="margin:0 0 8px">Polish SLM Training (auto-refresh 30s)</h3>
  <div class="grid">
    <div class="card"><div class="lbl">Step</div><div class="val">{step}</div></div>
    <div class="card"><div class="lbl">Tokens</div><div class="val">{tokens_m:.1f}M</div></div>
    <div class="card"><div class="lbl">Train Loss</div><div class="val">{t_loss}</div></div>
    <div class="card"><div class="lbl">Val Loss</div><div class="val">{v_loss}</div></div>
    <div class="card"><div class="lbl">Val BPB (best)</div><div class="val">{v_bpb} ({best_bpb if best_bpb is not None else '-'})</div></div>
    <div class="card"><div class="lbl">Speed / ETA</div><div class="val">{tok_s} tok/s | {eta}m</div></div>
  </div>
  <img src="progress.png?step={step}" alt="Training loss and BPB curve">
</body>
</html>
"""
    html_path = out_dir / "index.html"
    html_path.write_text(html, encoding="utf-8")
    return html_path


def render_progress(log_path: Path, out_dir: Path | None = None, print_ascii: bool = False) -> Path | None:
    """Render progress.png + index.html next to train_log.jsonl (graceful if matplotlib missing)."""
    out_dir = out_dir or log_path.parent
    train_rows, val_rows = load_log(log_path)
    if not train_rows and not val_rows:
        return None

    if print_ascii:
        t_losses = [r["train_loss"] for r in train_rows]
        v_bpbs = [r["val_bpb_est"] for r in val_rows if "val_bpb_est" in r]
        latest = train_rows[-1] if train_rows else {}
        print(f"Step {latest.get('step', '-')} | {latest.get('tokens_seen', 0)/1e6:.1f}M tok | {latest.get('tok_per_sec', '-')} tok/s | ETA {latest.get('eta_min', '-')}m")
        print(f"Train loss ({t_losses[0]:.2f} -> {t_losses[-1]:.2f}): {sparkline(t_losses)}")
        if v_bpbs:
            print(f"Val BPB    ({v_bpbs[0]:.3f} -> {v_bpbs[-1]:.3f}, best {min(v_bpbs):.3f}): {sparkline(v_bpbs)}")

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 6.5), sharex=True)

    if train_rows:
        tx = [r["step"] for r in train_rows]
        ty = [r["train_loss"] for r in train_rows]
        ax1.plot(tx, ty, label=f"Train Loss ({ty[-1]:.3f})", linewidth=1.8, color="#2563eb")
    if val_rows:
        vx = [r["step"] for r in val_rows]
        vy = [r["val_loss"] for r in val_rows]
        ax1.plot(vx, vy, "o-", label=f"Val Loss ({vy[-1]:.3f})", linewidth=2.0, markersize=4, color="#dc2626")
    ax1.set_ylabel("Loss (nats)")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(loc="upper right")

    if val_rows:
        vx = [r["step"] for r in val_rows if "val_bpb_est" in r]
        vb = [r["val_bpb_est"] for r in val_rows if "val_bpb_est" in r]
        if vx:
            best_b = min(vb)
            ax2.plot(vx, vb, "s-", label=f"Val BPB (now {vb[-1]:.3f}, best {best_b:.3f})", linewidth=2.0, markersize=5, color="#059669")
    ax2.set_xlabel("Step")
    ax2.set_ylabel("Bits Per Byte (BPB)")
    ax2.grid(True, linestyle="--", alpha=0.35)
    if ax2.get_legend_handles_labels()[0]:
        ax2.legend(loc="upper right")

    latest = train_rows[-1] if train_rows else {}
    tok_m = latest.get("tokens_seen", 0) / 1e6
    fig.suptitle(
        f"Polish SLM Training — step {latest.get('step', '-')} ({tok_m:.1f}M tok, {latest.get('tok_per_sec', '-')} tok/s)",
        fontsize=11,
        fontweight="bold",
    )
    fig.tight_layout()

    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / "progress.png"
    tmp_path = out_dir / "progress.tmp.png"
    fig.savefig(tmp_path, dpi=140)
    plt.close(fig)
    tmp_path.replace(png_path)

    write_mobile_html(out_dir, train_rows, val_rows)
    return png_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Render loss & BPB progress PNG + mobile HTML from train_log.jsonl.")
    parser.add_argument("--log", type=Path, required=True, help="Path to train_log.jsonl")
    parser.add_argument("--out-dir", type=Path, default=None, help="Output dir (defaults to log parent dir)")
    parser.add_argument("--ascii", action="store_true", help="Print compact Unicode sparkline to terminal")
    args = parser.parse_args()

    png = render_progress(args.log, out_dir=args.out_dir, print_ascii=args.ascii)
    if png:
        print(f"[plot] Updated {png} and {png.with_name('index.html')}")


if __name__ == "__main__":
    main()
