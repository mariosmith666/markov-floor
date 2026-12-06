"""CLI: python -m markov_floor {fetch,backtest,trade,floor,kill,unkill}"""
from __future__ import annotations

import argparse
import json
import logging
import time

from .config import load_config, resolve, trade_tokens


def main(argv=None):
    ap = argparse.ArgumentParser(prog="markov_floor")
    ap.add_argument("--config", default=None)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch", help="download + cache price data")
    f.add_argument("--refresh", action="store_true")
    b = sub.add_parser("backtest", help="walk-forward backtest, metrics + equity PNG")
    b.add_argument("--tokens", nargs="*")
    b.add_argument("--refresh", action="store_true")
    t = sub.add_parser("trade", help="one trading cycle (DRY RUN unless every live gate is open)")
    t.add_argument("--live", action="store_true", help="request live mode (also needs config + env gates)")
    t.add_argument("--no-quotes", action="store_true", help="dry run without calling Jupiter quote API")
    t.add_argument("--signals-only", action="store_true", help="compute signals, place no (paper) orders")
    t.add_argument("--loop", type=int, default=0, help="repeat every N minutes")
    rs = sub.add_parser("research", help="v0.2: select thresholds on first half, report held-out + full, v0.1 vs v0.2")
    rs.add_argument("--refresh", action="store_true")
    pc = sub.add_parser("paper-cycle", help="unattended idempotent DRY-RUN cycle (for a 4h schedule); never live")
    pc.add_argument("--no-quotes", action="store_true")
    pc.add_argument("--force", action="store_true", help="trade even if this bar was already processed")
    r3 = sub.add_parser("study", help="v0.3 rolling-origin study over the wide universe -> reports/v0.3/")
    r3.add_argument("--refresh", action="store_true")
    cv = sub.add_parser("coverage", help="v0.3 data coverage + exchange-vs-onchain price check")
    cv.add_argument("--refresh", action="store_true")
    uf = sub.add_parser("updown-fetch", help="BTC Up/Down: Coinbase 1m BTC + resolved Polymarket markets/price history")
    uf.add_argument("--days", type=int, default=30)
    uf.add_argument("--durations", default="15m,1h")
    sub.add_parser("updown-study", help="BTC Up/Down: calibration + real-quote and simulated backtests -> reports/updown/")
    up = sub.add_parser("updown-paper", help="BTC Up/Down: read-only paper loop on live Polymarket books (no orders, no keys)")
    up.add_argument("--minutes", type=float, default=60)
    up.add_argument("--durations", default="5m,15m")
    up.add_argument("--poll", type=float, default=10)
    up.add_argument("--edge", type=float, default=0.04)
    ms = sub.add_parser("updown-maker-sim", help="conservative maker-fill sim over ALL recorded books/trades -> reports/updown/maker/")
    ms.add_argument("--seeds", type=int, default=50)
    sub.add_parser("updown-recorder-status", help="show recorder heartbeat, data size and gaps")
    sub.add_parser("floor", help="show the floor dashboard from the last snapshot")
    sub.add_parser("kill", help="create kill-switch file (stops all trading)")
    sub.add_parser("unkill", help="remove kill-switch file")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = load_config(a.config)

    if a.cmd == "fetch":
        from .data import load_prices
        for sym in trade_tokens(cfg):
            df = load_prices(cfg, sym, refresh=a.refresh)
            print(f"{sym:<5} {len(df):>5} bars  {df.index[0]} -> {df.index[-1]}  last {df['close'].iloc[-1]:.6g}")
    elif a.cmd == "backtest":
        from .backtest import plot_equity, walk_forward
        from .data import load_prices
        results = []
        for sym in a.tokens or trade_tokens(cfg):
            df = load_prices(cfg, sym, refresh=a.refresh)
            try:
                res = walk_forward(df["close"], cfg["model"], cfg["backtest"], sym)
            except ValueError as e:
                print(f"skip {sym}: {e}")
                continue
            results.append(res)
            res.frame.to_csv(resolve(cfg, f"reports/{sym}_backtest.csv"))
        out = resolve(cfg, "reports")
        out.mkdir(exist_ok=True)
        png = plot_equity(results, str(out / "equity_curves.png"))
        metrics = {r.symbol: r.metrics for r in results}
        (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
        print(f"{'token':<6}{'bars':>6}{'ret':>9}{'CAGR':>9}{'Sharpe':>8}{'MaxDD':>8}{'win':>7}{'trades':>7}{'inMkt':>7} | {'B&H ret':>8}{'B&H Sh':>7}{'B&H DD':>8}")
        for s, m in metrics.items():
            print(f"{s:<6}{m['bars']:>6}{m['total_return']:>9.1%}{m['cagr']:>9.1%}{m['sharpe']:>8.2f}{m['max_drawdown']:>8.1%}"
                  f"{m['win_rate']:>7.0%}{m['n_trades']:>7}{m['time_in_market']:>7.0%} | {m['bh_total_return']:>8.1%}"
                  f"{m['bh_sharpe']:>7.2f}{m['bh_max_drawdown']:>8.1%}")
        print(f"\nequity chart: {png}\nmetrics: {out / 'metrics.json'}")
    elif a.cmd == "trade":
        from .dashboard import render
        from .execution.engine import run_cycle
        while True:
            run_cycle(cfg, cli_live=a.live, execute=not a.signals_only, use_quotes=not a.no_quotes)
            print(render(cfg))
            if not a.loop:
                break
            time.sleep(a.loop * 60)
    elif a.cmd == "research":
        from .research import run_research
        res = run_research(cfg, refresh=a.refresh)
        print((resolve(cfg, "reports/v0.2/comparison.md")).read_text())
        print(f"chart: {res['chart']}")
    elif a.cmd == "paper-cycle":
        logging.getLogger().setLevel(logging.WARNING)
        from .paper import paper_cycle
        print(paper_cycle(cfg, use_quotes=not a.no_quotes, force=a.force))
    elif a.cmd == "study":
        from .research3 import run_study
        res = run_study(cfg, refresh=a.refresh)
        print(resolve(cfg, "reports/v0.3/report.md").read_text())
        print(f"chart: {res['chart']}")
    elif a.cmd == "coverage":
        from .coverage import coverage
        print(coverage(cfg, a.refresh).to_string(index=False))
    elif a.cmd == "updown-fetch":
        from pathlib import Path
        from .updown.btcdata import load_btc_1m
        from .updown.pmhistory import fetch_history
        load_btc_1m(Path("data/updown/btc_1m.parquet"))
        for d in a.durations.split(","):
            fetch_history(d, a.days, Path("data/updown"))
    elif a.cmd == "updown-study":
        import json
        from .updown.study import run_study
        print(json.dumps(run_study(), indent=1, default=str)[:4000])
    elif a.cmd == "updown-paper":
        from pathlib import Path
        from .updown.live import load_model, run_live
        from .updown.report import live_report
        from .updown.strategy import StratParams
        run_live(load_model(Path("data/updown/live_model.pkl")), tuple(a.durations.split(",")), a.minutes, a.poll,
                 StratParams(edge_threshold=a.edge))
        print(live_report(Path("reports/updown")))
    elif a.cmd == "updown-maker-sim":
        import json
        from .updown.makersim import main as maker_main
        s = maker_main(seeds=a.seeds)
        print(open("reports/updown/maker/summary.md").read())
    elif a.cmd == "updown-recorder-status":
        import subprocess
        print(open("data/updown/rec/status.json").read())
        print(subprocess.run(["du", "-sh", "data/updown/rec"], capture_output=True, text=True).stdout)
        try:
            print(open("data/updown/rec/gaps.csv").read()[-2000:])
        except FileNotFoundError:
            print("no gaps logged")
    elif a.cmd == "floor":
        from .dashboard import render
        print(render(cfg))
    elif a.cmd in ("kill", "unkill"):
        p = resolve(cfg, cfg["execution"].get("kill_switch_file", "state/KILL"))
        p.parent.mkdir(parents=True, exist_ok=True)
        if a.cmd == "kill":
            p.write_text("stop\n")
            print(f"kill switch ON: {p}")
        else:
            p.unlink(missing_ok=True)
            print(f"kill switch off: {p}")


if __name__ == "__main__":
    main()
