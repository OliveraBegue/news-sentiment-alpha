"""Ingest FNSPID news CSVs into year-partitioned Parquet.

The CSVs are huge (5.7 GB and 23 GB) and contain multi-line quoted articles, so everything is
streamed: DuckDB parses the CSV and yields Arrow batches, Python normalizes titles and hashes
them into a staging Parquet file, and DuckDB deduplicates and writes the partitioned output.
Nothing is ever materialized in pandas.
"""

from __future__ import annotations

import csv
import hashlib
import json
import shutil
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

MEMORY_LIMIT = "8GB"
_QUOTE_MAP = str.maketrans(
    {"\u2018": "'", "\u2019": "'", "\u201a": "'", "\u201b": "'",
     "\u201c": '"', "\u201d": '"', "\u201e": '"', "\u201f": '"'}
)  # fmt: skip
_COLUMNS = ("Date", "Article_title", "Stock_symbol", "Publisher", "Url")


def normalize_title(s: str) -> str:
    """Lowercase, map typographic quotes to ASCII, collapse whitespace and strip."""
    return " ".join(s.translate(_QUOTE_MAP).lower().split())


def headline_hash(title_norm: str) -> str:
    return hashlib.sha1(title_norm.encode("utf-8")).hexdigest()


@dataclass
class IngestReport:
    """Row accounting. rows_written = read - rejected - null_ticker - empty_title - duplicate.

    Each parsed row is counted under the FIRST reason that applies, in this order: unparseable
    timestamp (``rows_rejected_bad_format``) -> null ticker (``rows_null_ticker``) -> empty title
    (``rows_empty_title``) -> date outside ``[valid_from, valid_to]`` (``rows_rejected_date``).
    A row lacking a ticker or a title is therefore never counted as a date reject, so
    ``rows_rejected_date`` only counts rows that would otherwise have been kept. CSV-level
    rejects (``rows_rejected_csv``) never reach this classification.
    """

    rows_read: int = 0
    rows_rejected: int = 0  # = rows_rejected_csv + rows_rejected_bad_format + rows_rejected_date
    rows_rejected_csv: int = 0
    rows_rejected_bad_format: int = 0  # timestamp not exactly 'YYYY-MM-DD HH:MM:SS[ UTC]'
    rows_rejected_date: int = 0  # parsed timestamp outside the valid date range
    rows_null_ticker: int = 0
    rows_empty_title: int = 0
    rows_duplicate: int = 0
    rows_written: int = 0
    by_file: dict[str, int] = field(default_factory=dict)
    # Diagnostics from the nasdaq file's `Unnamed: 0` index (None when the column is absent).
    nasdaq_index_max_plus_one: int | None = None
    nasdaq_index_n_distinct: int | None = None

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")


_STAGE_SCHEMA = pa.schema(
    [
        ("ts_source", pa.timestamp("ns")),
        ("ticker_raw", pa.string()),
        ("title", pa.string()),
        ("title_norm", pa.string()),
        ("headline_hash", pa.string()),
        ("publisher", pa.string()),
        ("url", pa.string()),
        ("source_file", pa.string()),
        ("ord", pa.int64()),
    ]
)


def manifest_download_date(raw_dir: Path) -> date | None:
    """Latest ``downloaded_at`` date of the FNSPID news files in ``raw_dir/MANIFEST.json``.

    Returns None when the manifest is absent or lists no news file; no news item can be dated
    after the day the files were downloaded.
    """
    path = Path(raw_dir) / "MANIFEST.json"
    if not path.is_file():
        return None
    entries = json.loads(path.read_text(encoding="utf-8"))
    days = [
        date.fromisoformat(e["downloaded_at"][:10])
        for e in entries
        if "Stock_news" in e["file"] and e.get("downloaded_at")
    ]
    return max(days) if days else None


def _nullify(v: str | None) -> str | None:
    return v if v is not None and v.strip() != "" else None


def _stage_file(
    con: duckdb.DuckDBPyConnection,
    path: Path,
    idx: int,
    writer: pq.ParquetWriter,
    rep: IngestReport,
    parallel: bool,
    buffer_size: int | None,
    valid_from: date,
    valid_to: date | None,
) -> None:
    """Stream one CSV into the staging Parquet, updating the report counters."""
    rej, scan = f"rej_{idx}", f"rej_scan_{idx}"
    with open(path, encoding="utf-8", newline="") as fh:
        has_index = "Unnamed: 0" in next(csv.reader(fh))
    idx_sel = ', try_cast("Unnamed: 0" AS DOUBLE) AS idx' if has_index else ""
    extra = f", buffer_size={buffer_size}" if buffer_size else ""
    cols = ", ".join(f'"{c}"' for c in _COLUMNS)
    query = f"""
        SELECT {cols},
               try_strptime(regexp_replace(trim("Date"), ' UTC$', ''),
                            '%Y-%m-%d %H:%M:%S') AS ts{idx_sel}
        FROM read_csv(?, header=true, all_varchar=true, quote='"', escape='"',
                      ignore_errors=true, store_rejects=true,
                      rejects_table='{rej}', rejects_scan='{scan}',
                      parallel={str(parallel).lower()}{extra})
    """
    cur = con.cursor()
    reader = cur.sql(query, params=[str(path)]).to_arrow_reader(100_000)
    name = path.name
    good = 0
    ord_base = idx * 10**12
    seq = 0
    idx_chunks: list[np.ndarray] = []
    for batch in reader:
        d = batch.to_pydict()
        n = batch.num_rows
        rep.rows_read += n
        if has_index:
            iv = np.array([v for v in d["idx"] if v is not None], dtype=np.float64)
            idx_chunks.append(iv)
        keep: dict[str, list] = {f.name: [] for f in _STAGE_SCHEMA}
        for i in range(n):
            seq += 1
            # Precedence (see IngestReport): bad timestamp -> null ticker -> empty title ->
            # date range. The first failing check wins; later checks never see the row.
            ts = d["ts"][i]
            if ts is None:
                rep.rows_rejected_bad_format += 1
                continue
            ticker = _nullify(d["Stock_symbol"][i])
            if ticker is None:
                rep.rows_null_ticker += 1
                continue
            title = d["Article_title"][i] or ""
            norm = normalize_title(title)
            if not norm:
                rep.rows_empty_title += 1
                continue
            if ts.date() < valid_from or (valid_to and ts.date() > valid_to):
                rep.rows_rejected_date += 1  # out of range; only rows that would be kept
                continue  # valid_from is inclusive at 00:00:00 (2008-12-31 23:59:59 rejected)
            keep["ts_source"].append(ts)
            keep["ticker_raw"].append(ticker.strip())
            keep["title"].append(title)
            keep["title_norm"].append(norm)
            keep["headline_hash"].append(headline_hash(norm))
            keep["publisher"].append(_nullify(d["Publisher"][i]))
            keep["url"].append(_nullify(d["Url"][i]))
            keep["source_file"].append(name)
            keep["ord"].append(ord_base + seq)
            good += 1
        if good and keep["ord"]:
            writer.write_table(pa.table(keep, schema=_STAGE_SCHEMA))
    reader.close()
    # CSV-level rejects (wrong column count, bad quoting): not returned by the scan above.
    n_rej = cur.execute(
        f"SELECT count(DISTINCT (file_id, line)) FROM {rej} "
        f"WHERE scan_id IN (SELECT scan_id FROM {scan})"
    ).fetchone()[0]
    cur.close()
    rep.rows_read += n_rej
    rep.rows_rejected_csv += n_rej
    if has_index:
        allv = np.concatenate(idx_chunks) if idx_chunks else np.array([], dtype=np.float64)
        if allv.size:
            rep.nasdaq_index_max_plus_one = int(allv.max()) + 1
            rep.nasdaq_index_n_distinct = int(np.unique(allv).size)


def ingest_news(
    csv_paths: list[Path],
    out_dir: Path,
    tmp_dir: Path | None = None,
    memory_limit: str = MEMORY_LIMIT,
    parallel: bool = False,
    buffer_size: int | None = None,
    valid_from: date = date(2009, 1, 1),
    valid_to: date | None = None,
) -> IngestReport:
    """Ingest FNSPID news CSVs into Parquet partitioned by `year` under `out_dir`.

    Rows are deduplicated on (ticker_raw, headline_hash, ts_source) across all files, keeping
    the first occurrence in `csv_paths` order.

    Rejection precedence for each parsed row: unparseable timestamp
    (``rows_rejected_bad_format``) -> null ticker -> empty title -> calendar date outside
    ``[valid_from, valid_to]``, both inclusive (``rows_rejected_date``; ``valid_to=None``: no
    upper bound). Rows lacking a ticker or a title are never counted as date rejects.
    """
    out_dir = Path(out_dir)
    tmp_dir = Path(tmp_dir) if tmp_dir else out_dir.parent / ".ingest_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("year=*"):  # idempotent re-runs: drop stale partitions
        shutil.rmtree(old)
    stage = tmp_dir / "news_stage.parquet"
    rep = IngestReport()
    con = duckdb.connect()
    try:
        con.execute(f"PRAGMA memory_limit='{memory_limit}'")
        con.execute(f"PRAGMA temp_directory='{(tmp_dir / 'spill').as_posix()}'")
        with pq.ParquetWriter(stage, _STAGE_SCHEMA) as writer:
            for idx, path in enumerate(csv_paths):
                _stage_file(
                    con, Path(path), idx, writer, rep, parallel, buffer_size, valid_from, valid_to
                )
        rep.rows_duplicate = con.execute(
            "SELECT count(*) - count(DISTINCT (ticker_raw, headline_hash, ts_source)) "
            "FROM read_parquet(?)",
            [str(stage)],
        ).fetchone()[0]
        con.execute(
            """
            COPY (
              SELECT ts_source, ticker_raw, title, title_norm, headline_hash, publisher, url,
                     source_file, year(ts_source) AS year
              FROM read_parquet(?)
              QUALIFY row_number() OVER (
                  PARTITION BY ticker_raw, headline_hash, ts_source ORDER BY ord) = 1
            ) TO ? (FORMAT PARQUET, PARTITION_BY (year), OVERWRITE_OR_IGNORE)
            """,
            [str(stage), out_dir.as_posix()],
        )
        for name, n in con.execute(
            "SELECT source_file, count(*) FROM read_parquet(?) GROUP BY 1 ORDER BY 1",
            [str(out_dir / "**" / "*.parquet")],
        ).fetchall():
            rep.by_file[name] = n
        for path in csv_paths:
            rep.by_file.setdefault(Path(path).name, 0)
        rep.rows_written = sum(rep.by_file.values())
        rep.rows_rejected = (
            rep.rows_rejected_csv + rep.rows_rejected_bad_format + rep.rows_rejected_date
        )
        expected = (
            rep.rows_read
            - rep.rows_rejected
            - rep.rows_null_ticker
            - rep.rows_empty_title
            - rep.rows_duplicate
        )
        if rep.rows_written != expected:
            raise RuntimeError(f"row accounting mismatch: written={rep.rows_written} != {expected}")
    finally:
        con.close()
        shutil.rmtree(tmp_dir, ignore_errors=True)
    return rep
