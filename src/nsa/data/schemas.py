"""Pandera schemas for processed datasets."""

import pandera.pandas as pa

NewsSchema = pa.DataFrameSchema(
    {
        "ts_source": pa.Column("datetime64[ns]", nullable=False),
        "ticker_raw": pa.Column(str, nullable=False),
        "title": pa.Column(str, nullable=False),
        "title_norm": pa.Column(str, nullable=False),
        "headline_hash": pa.Column(str, pa.Check.str_matches(r"^[0-9a-f]{40}$"), nullable=False),
        "publisher": pa.Column(str, nullable=True),
        "url": pa.Column(str, nullable=True),
        "source_file": pa.Column(str, nullable=False),
    },
    strict=True,
    coerce=False,
)
