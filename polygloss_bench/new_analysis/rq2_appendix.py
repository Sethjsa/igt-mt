"""
polygloss_bench/new_analysis/rq2_appendix.py — RQ2 analyses kept out of the
main text.

The main RQ2 analysis is E4/E5/E6 (see rq2.py). These three were part of
the earlier draft and still back paragraphs in the paper, so they stay
runnable and reproducible here rather than being deleted:

  A1 (old step 7)   Symmetry of oracle *gain* — headroom-normalised
                    MT (G1−B2)/(100−B2) vs IGT (B1−G2)/B1.
  A2 (old step 8)   Substitution: oracle gain ~ BPC + scale + typology.
                    "Gold signal helps most where exposure is low."
  A3 (old step 10)  Self-penalty audit restricted to the well-formed-gloss
                    subset — does the S1 penalty survive when the model's own
                    gloss is usable?

Statistical content is unchanged: these call the original implementations in
polygloss_bench/rq2_analysis.py, which is not modified.

Outputs → polygloss_bench/analysis/new/rq2/appendix/

Usage:
  python polygloss_bench/new_analysis/rq2_appendix.py
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from polygloss_bench.new_analysis import config as cfg
from polygloss_bench.new_analysis.common import load_dataframe, save_json, star, write_text, zscore_inplace

cfg.apply_plot_style()

from polygloss_bench.rq2_analysis import run_step7, run_step8, run_step10  # noqa: E402

Z_COLS = ["src_bpc", "log_params", "l2v_dist", "mpw"]


def summary(a1: dict, a2: dict, a3: dict) -> str:
    lines = ["", "=" * 78, "RQ2 APPENDIX", "=" * 78]

    tc = a1.get("task_coef_igt_minus_mt", {})
    lines.append(f"  A1 oracle-gain symmetry: mean gain MT {a1.get('mt_gain_mean', float('nan')):+.3f} "
                 f"vs IGT {a1.get('igt_gain_mean', float('nan')):+.3f}; "
                 f"task β(IGT−MT) {tc.get('coef', float('nan')):+.3f} "
                 f"p={tc.get('p', float('nan')):.3g}{star(tc.get('p', 1))}")
    for side in ("MT", "IGT"):
        c = a2.get(side, {}).get("coefs", {}).get("bpc", {})
        if c:
            lines.append(f"  A2 substitution ({side:<3}): β_BPC {c['coef']:+.4f} "
                         f"p={c['p']:.3g}{star(c['p'])}  "
                         f"(positive = larger gain where exposure is lower)")
    s_all, s_wf = a3.get("s1_penalty_all", {}), a3.get("s1_penalty_wellformed", {})
    p_wf = s_wf.get("p", float("nan"))
    lines.append(f"  A3 self-penalty: all {s_all.get('coef', float('nan')):+.3f}, "
                 f"well-formed subset {s_wf.get('coef', float('nan')):+.3f} "
                 f"(n={a3.get('n_wf', 0)}/{a3.get('n_all', 0)}), p={p_wf:.3g}"
                 f" → {'persists' if p_wf < cfg.ALPHA else 'attenuated/absent'}")
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description="RQ2 appendix — old steps 7/8/10")
    p.add_argument("--dataframe", default=None)
    p.add_argument("--output_dir", default=str(cfg.ANALYSIS_OUT / "rq2" / "appendix"))
    args = p.parse_args()
    odir = Path(args.output_dir)
    odir.mkdir(parents=True, exist_ok=True)

    df = load_dataframe(Path(args.dataframe) if args.dataframe else None)
    zscore_inplace(df, Z_COLS)

    a1 = run_step7(df, odir);   save_json(a1, odir / "a1_oracle_gain_symmetry.json")
    a2 = run_step8(df, odir)    # writes its own JSON
    a3 = run_step10(df, odir);  save_json(a3, odir / "a3_self_penalty_audit.json")

    s = summary(a1, a2, a3)
    print(s)
    write_text(s, odir / "rq2_appendix_summary.txt")
    print(f"\n[rq2-appendix] Done → {odir}/")


if __name__ == "__main__":
    main()
