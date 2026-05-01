from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from zkquant_v2.calendar import expand_to_trading_calendar
from zkquant_v2.config import LabelConfig, SystemConfig
from zkquant_v2.data_loader import (
    add_factor_adjusted_prices,
    assert_no_dynamic_adjusted_source,
    load_market_tables,
    load_price_csv_dir,
    merge_market_tables,
)
from zkquant_v2.data_registry import (
    add_asof_metadata,
    assert_asof_ready,
    assert_feature_columns_are_clean,
    validate_label_timeline,
)
from zkquant_v2.execution import AuctionFillConfig, add_auction_fill_features
from zkquant_v2.features import FeatureConfig, add_baseline_features, feature_columns_for_config
from zkquant_v2.labels import make_open_to_open_labels
from zkquant_v2.universe import add_tradability_flags, filter_mainboard


@dataclass(frozen=True)
class TrainingFrame:
    frame: pd.DataFrame
    feature_columns: list[str]
    target_columns: list[str]
    rows_loaded: int
    rows_after_universe: int


def build_training_frame(
    csv_dir: str | Path | None = None,
    max_files: int | None = None,
    min_money: float = 20_000_000.0,
    label_config: LabelConfig | None = None,
    feature_config: FeatureConfig | None = None,
    decision_time: str = "18:00:00",
    expand_calendar: bool = False,
    suspend_csv: str | Path | None = None,
    limit_csv: str | Path | None = None,
    auction_open_csv: str | Path | None = None,
    auction_close_csv: str | Path | None = None,
    auction_nav: float = 100_000.0,
    auction_target_weight: float = 1.0 / 3.0,
    auction_participation_rate: float = 0.05,
) -> TrainingFrame:
    """Build a clean training table from raw daily CSV files."""

    cfg = SystemConfig()
    source_dir = Path(csv_dir) if csv_dir is not None else cfg.raw_csv_dir
    prices = load_price_csv_dir(source_dir, max_files=max_files)
    assert_no_dynamic_adjusted_source(prices)
    rows_loaded = len(prices)

    universe = filter_mainboard(prices)
    if expand_calendar:
        universe = expand_to_trading_calendar(universe)
    suspend_table, limit_table, auction_open_table, auction_close_table = load_market_tables(
        suspend_csv=suspend_csv,
        limit_csv=limit_csv,
        auction_open_csv=auction_open_csv,
        auction_close_csv=auction_close_csv,
    )
    universe = merge_market_tables(
        universe,
        suspend_table=suspend_table,
        limit_table=limit_table,
        auction_open_table=auction_open_table,
        auction_close_table=auction_close_table,
    )
    universe = add_asof_metadata(universe, decision_time=decision_time)
    assert_asof_ready(universe)
    universe = add_factor_adjusted_prices(universe)
    universe = add_tradability_flags(universe, min_money=min_money)
    auction_cfg = AuctionFillConfig(participation_rate=auction_participation_rate)
    if "auction_open_volume" in universe.columns:
        universe = add_auction_fill_features(
            universe,
            nav=auction_nav,
            target_weight=auction_target_weight,
            price_col="open",
            auction_volume_col="auction_open_volume",
            locked_col="limit_lock_open",
            output_col="auction_open_fill_rate",
            order_shares_col="auction_open_order_shares_est",
            config=auction_cfg,
        )
    if "auction_close_volume" in universe.columns:
        universe = add_auction_fill_features(
            universe,
            nav=auction_nav,
            target_weight=auction_target_weight,
            price_col="close",
            auction_volume_col="auction_close_volume",
            locked_col="limit_lock_close",
            output_col="auction_close_fill_rate",
            order_shares_col="auction_close_order_shares_est",
            config=auction_cfg,
        )
    rows_after_universe = len(universe)
    featured = add_baseline_features(universe, config=feature_config)
    labeled = make_open_to_open_labels(featured, config=label_config)

    feature_columns = [col for col in feature_columns_for_config(feature_config) if col in labeled.columns]
    assert_feature_columns_are_clean(feature_columns)
    if not labeled.empty:
        validate_label_timeline(labeled)

    target_columns = [
        "y_open_to_open",
        "y_net",
        "y_hit",
        "y_bad",
        "y_fill_rate",
        "y_unfilled_rate",
        "y_fillable",
        "y_fill_fail",
        "y_utility",
    ]
    return TrainingFrame(
        frame=labeled.reset_index(drop=True),
        feature_columns=feature_columns,
        target_columns=target_columns,
        rows_loaded=rows_loaded,
        rows_after_universe=rows_after_universe,
    )
