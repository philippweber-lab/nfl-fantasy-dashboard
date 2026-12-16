"""Cross-check model recommendations against independent sources.

Each external source casts a vote per recommendation: True (agrees), False (disagrees) or None
(no vote: player not ranked or not trending, or source unavailable). The model itself always
agrees with its own recommendation and is counted as one vote, so "3/4" means model + 2 of 3
external sources agree.

confidence
    high         >= 2 external votes and >= 2/3 of them agree
    medium       >= 1/2 of the external votes agree
    low          less than half agree
    unconfirmed  no external source has a vote
"""

from __future__ import annotations

import polars as pl

from pipelines import config

SOURCE_COLS: dict[str, pl.DataType] = {
    "fp_ecr": pl.Float64,
    "fp_pos_rank": pl.Utf8,
    "fp_proj": pl.Float64,
    "sleeper_adds": pl.Int64,
    "sleeper_drops": pl.Int64,
    "fc_value": pl.Int64,
}
CONFIDENCE_ORDER = {"high": 0, "medium": 1, "low": 2, "unconfirmed": 3}


def ensure_source_cols(df: pl.DataFrame) -> pl.DataFrame:
    """Add missing source columns as nulls so every function works without the sources."""
    missing = [
        pl.lit(None, dtype=t).alias(c) for c, t in SOURCE_COLS.items() if c not in df.columns
    ]
    return df.with_columns(missing) if missing else df


def beats(
    a: pl.Expr,
    b: pl.Expr,
    *,
    higher_is_better: bool,
    worst: float,
    unknown: pl.Expr | None = None,
) -> pl.Expr:
    """True if a is better than b. A missing value counts as `worst` (e.g. unranked) unless both
    are missing or `unknown` is true - then the comparison is unknown (None).

    `unknown` covers values that are missing for a reason other than "worse": FantasyPros' weekly
    rankings leave out players on bye, which says nothing about their rest-of-season value."""
    a2 = a.cast(pl.Float64).fill_null(worst)
    b2 = b.cast(pl.Float64).fill_null(worst)
    cmp = (a2 > b2) if higher_is_better else (a2 < b2)
    missing = a.is_null() & b.is_null()
    if unknown is not None:
        missing = missing | unknown.fill_null(False)
    return pl.when(missing).then(pl.lit(None, dtype=pl.Boolean)).otherwise(cmp)


def unranked_on_bye(ecr: pl.Expr, on_bye: pl.Expr) -> pl.Expr:
    """Missing weekly rank because the player's team has a bye (not because he's bad)."""
    return ecr.is_null() & on_bye.fill_null(False)


def trend_vote(up: pl.Expr, down: pl.Expr) -> pl.Expr:
    """Sleeper vote from 24 h add/drop counts: True if `up` is heavy (>= SLEEPER_MIN_ADDS) and
    larger than `down`, False if `down` is heavy and larger, otherwise None. A player who isn't
    trending gets no vote: "no hype" is not a disagreement. If the source failed to load, every
    count is 0, so every vote is None as well."""
    up, down = up.fill_null(0), down.fill_null(0)
    n = config.SLEEPER_MIN_ADDS
    return (
        pl.when((up >= n) & (up > down))
        .then(pl.lit(True))
        .when((down >= n) & (down > up))
        .then(pl.lit(False))
        .otherwise(pl.lit(None, dtype=pl.Boolean))
    )


def summarize(df: pl.DataFrame, signal_cols: list[str]) -> pl.DataFrame:
    """Count agreeing votes and derive a confidence label."""
    agree_ext = pl.sum_horizontal([pl.col(c).cast(pl.Int32).fill_null(0) for c in signal_cols])
    total_ext = pl.sum_horizontal([pl.col(c).is_not_null().cast(pl.Int32) for c in signal_cols])
    ratio = agree_ext / total_ext
    return df.with_columns(
        sources_agree=(agree_ext + 1).cast(pl.Int32),
        sources_total=(total_ext + 1).cast(pl.Int32),
        confidence=pl.when(total_ext == 0)
        .then(pl.lit("unconfirmed"))
        .when((total_ext >= 2) & (ratio >= 2 / 3))
        .then(pl.lit("high"))
        .when(ratio >= 0.5)
        .then(pl.lit("medium"))
        .otherwise(pl.lit("low")),
    ).with_columns(
        _confidence_rank=pl.col("confidence").replace_strict(CONFIDENCE_ORDER, return_dtype=pl.Int8)
    )


def market_view(give_value: pl.Expr, get_value: pl.Expr) -> tuple[pl.Expr, pl.Expr]:
    """FantasyCalc check for a trade: relative value difference and a label."""
    hi = pl.max_horizontal(give_value, get_value).cast(pl.Float64)
    delta = ((get_value - give_value).cast(pl.Float64) / hi).round(3)
    tol = config.MARKET_FAIR_TOLERANCE
    label = (
        pl.when(give_value.is_null() | get_value.is_null())
        .then(pl.lit(None, dtype=pl.Utf8))
        .when(delta.abs() <= tol)
        .then(pl.lit("fair"))
        .when(delta > tol)
        .then(pl.lit("favors you"))
        .otherwise(pl.lit("favors them"))
    )
    return delta, label
