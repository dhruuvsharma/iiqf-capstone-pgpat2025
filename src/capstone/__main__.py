"""Command line: python -m capstone <command>."""

from __future__ import annotations

import argparse
import sys

from .config import load_config


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="capstone", description="IIQF capstone: an equity research process for ten NSE stocks")
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("run", help="run phases A to H straight through, then draw the figures")
    p.add_argument("--refresh", action="store_true", help="download from Yahoo Finance instead of using the saved snapshot")
    p = sub.add_parser("agents", help="run the same phases as agents with checks and human gates")
    p.add_argument("--interactive", action="store_true", help="stop at each human gate and ask")
    p.add_argument("--reuse", action="store_true", help="re-check the saved run instead of recomputing it")
    p = sub.add_parser("approve", help="sign and release the draft recommendation")
    p.add_argument("--name", required=True, help="who has read it")
    p = sub.add_parser("recommend", help="rank the stocks for one investor")
    p.add_argument("--profile", choices=["conservative", "balanced", "growth"], required=True)
    p.add_argument("--horizon", type=int, help="months (default: the profile's)")
    p.add_argument("--max-drawdown", type=float, help="percent, for example 20 (default: the profile's)")
    p.add_argument("--universe", help="comma-separated subset, for example RELIANCE,INFY,LT,NTPC")
    sub.add_parser("other-stocks", help="robustness check: repeat phases A to G on six other stocks")
    sub.add_parser("figures", help="redraw every figure from the saved run")
    sub.add_parser("report", help="rebuild the Word report from the saved run")
    sub.add_parser("guide", help="rebuild the Word project guide from the saved run")
    a = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    cfg = load_config()
    try:
        return COMMANDS[a.command](cfg, a)
    except (ValueError, FileNotFoundError, RuntimeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


def _run(cfg, a) -> int:
    from . import pipeline, plots

    plots.draw_all(cfg, pipeline.run_all(cfg, a.refresh))
    return 0


def _agents(cfg, a) -> int:
    from . import pipeline, plots
    from .agents import Supervisor, ask_in_terminal

    state = pipeline.load_state(cfg) if a.reuse else {}
    boss = Supervisor(cfg, ask_in_terminal if a.interactive else None)
    state = boss.run(state, reuse=a.reuse)
    if not boss.halted and not a.reuse:
        pipeline.save_state(cfg, state)
        plots.draw_all(cfg, state)
    print("\n" + boss.report(state))
    return 1 if boss.halted else 0


def _approve(cfg, a) -> int:
    from .agents import sign_off

    print(sign_off(cfg, a.name))
    return 0


def _recommend(cfg, a) -> int:
    from . import pipeline
    from .recommend import Investor, recommend, render

    s = pipeline.load_state(cfg)
    universe = [t if t.endswith(".NS") else f"{t}.NS" for t in a.universe.upper().replace(" ", "").split(",")] if a.universe else None
    who = Investor.create(cfg, a.profile, a.horizon, a.max_drawdown / 100 if a.max_drawdown else None, universe)
    rec = recommend(cfg, who, s["A"]["stocks"], s["H"]["measures"], s["H"]["drivers"], s["model_version"])
    print(render(rec, s["H"]["names"]))
    return 0


def _figures(cfg, a) -> int:
    from . import pipeline, plots

    print("\n".join(str(p) for p in plots.draw_all(cfg, pipeline.load_state(cfg))))
    return 0


def _report(cfg, a) -> int:
    from . import pipeline, report

    print(report.build(cfg, pipeline.load_state(cfg)))
    return 0


def _other_stocks(cfg, a) -> int:
    from . import replication

    print(replication.run(cfg).to_string())
    return 0


def _guide(cfg, a) -> int:
    from . import guide, pipeline

    print(guide.build(cfg, pipeline.load_state(cfg)))
    return 0


COMMANDS = {"run": _run, "agents": _agents, "approve": _approve, "recommend": _recommend, "figures": _figures, "report": _report, "guide": _guide, "other-stocks": _other_stocks}

if __name__ == "__main__":
    raise SystemExit(main())
