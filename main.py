"""Runs an AS vs naive Monte Carlo comparison with gamma sensitivity sweep."""

import numpy as np

from src import analysis
from src.backtest import run_backtest_comparison
from src import config as config_lib
from src import market
from src import monte_carlo
from src import naive_quoting
from src import plotting
from src import quoting
from src import sweep

GRAPH_DIR = "assets/graphs"


def print_summary(
    as_results: monte_carlo.MonteCarloResults,
    naive_results: monte_carlo.MonteCarloResults,
) -> None:
    """Prints PnL and inventory statistics for both strategies.

    Args:
        as_results: Monte Carlo results for the AS strategy.
        naive_results: Monte Carlo results for the naive strategy.
    """
    for name, results in (("AS", as_results), ("Naive", naive_results)):
        pnl = results.terminal_pnl
        summary = sweep.summarise_run(results)
        terminal_inventory = results.inventory_paths[:, -1]
        inventory_variance = summary["inventory_variance"]

        print(f"{name} median terminal PnL: {np.median(pnl)}")
        print(f"{name} terminal PnL std. dev.: {np.std(pnl, ddof=1)}")
        print(f"{name} Sharpe: {analysis.sharpe_ratio(pnl):.3f}")
        print(f"{name} mean inventory variance: {inventory_variance}")
        print(
            f"{name} terminal inventory std. dev.: "
            f"{np.std(terminal_inventory, ddof=1)}"
        )


def main():
    """Runs the AS vs naive Monte Carlo comparison and gamma sweep.

    Prints summary statistics for each strategy, then displays the terminal
    PnL and inventory distributions, a representative run, and the gamma
    sweep risk/return tradeoff plots. Each figure is also saved to
    assets/graphs.
    """
    config = config_lib.SimulationConfig(
        s0=100.0,
        mu=0.0,
        sigma=0.005,
        T=1.0,
        n_steps=1000,
        A=150.0,
        k=1.5,
    )
    gamma = 2
    n_runs = 1000
    delta = quoting.optimal_spread(0, gamma, config) / 2

    as_fn = quoting.make_as_strategy(gamma, config)
    naive_fn = naive_quoting.make_naive_strategy(delta)

    as_results, naive_results = monte_carlo.run_monte_carlo(
        as_fn, naive_fn, config, n_runs
    )
    print_summary(as_results, naive_results)

    sweep_results = sweep.sweep_gamma([0.01, 0.5, 1, 2, 5], config, n_runs)

    run_idx = analysis.find_shared_representative_run(as_results, naive_results)
    prices = market.simulate_gbm(config, seed=run_idx)

    plotting.plot_pnl_distribution(
        as_results, naive_results, f"{GRAPH_DIR}/pnl_distribution.png"
    )
    plotting.plot_inventory_distribution(
        as_results, naive_results, f"{GRAPH_DIR}/inventory_distribution.png"
    )
    plotting.plot_representative_run(
        prices, as_results, naive_results, run_idx, config.T,
        f"{GRAPH_DIR}/representative_run.png",
    )
    plotting.plot_gamma_sweep(sweep_results, f"{GRAPH_DIR}/gamma_sweep.png")


if __name__ == "__main__":
    main()
    run_backtest_comparison.run_lob_backtest()
