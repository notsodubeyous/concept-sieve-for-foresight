"""Reading and writing files. Every writer writes to a temporary file first and
renames it at the end, so an interrupted run never leaves a half-written output
that a later run would mistake for a finished one."""

import gzip
import json

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


def write_jsonl_gz(records, path):
    """Write an iterable of dicts as gzipped JSON lines. Returns the number of records written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    count = 0
    with gzip.open(tmp_path, "wt", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1
    tmp_path.replace(path)
    return count


def read_jsonl_gz(path):
    """Yield one dict per line of a gzipped JSON lines file."""
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def write_parquet(df, path):
    """Write a whole DataFrame to Parquet."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    df.to_parquet(tmp_path, index=False)
    tmp_path.replace(path)
    return len(df)


def read_parquet(path, columns=None):
    return pd.read_parquet(path, columns=columns)


def iter_parquet_batches(path, batch_size, columns=None):
    """Yield DataFrames of at most batch_size rows, without loading the whole file."""
    parquet_file = pq.ParquetFile(path)
    for batch in parquet_file.iter_batches(batch_size=batch_size, columns=columns):
        yield batch.to_pandas()


class ParquetChunkWriter:
    """Write a large table to Parquet in chunks.

    Usage:
        with ParquetChunkWriter(path, schema) as writer:
            writer.write(rows)   # rows: list of dicts or a DataFrame
    """

    def __init__(self, path, schema):
        self.path = path
        self.tmp_path = path.with_name(path.name + ".tmp")
        self.schema = schema
        self.rows_written = 0
        path.parent.mkdir(parents=True, exist_ok=True)
        self.writer = pq.ParquetWriter(self.tmp_path, schema)

    def write(self, rows):
        if isinstance(rows, pd.DataFrame):
            table = pa.Table.from_pandas(rows, schema=self.schema, preserve_index=False)
        else:
            table = pa.Table.from_pylist(rows, schema=self.schema)
        if table.num_rows:
            self.writer.write_table(table)
            self.rows_written += table.num_rows

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.writer.close()
        if exc_type is None:
            self.tmp_path.replace(self.path)
        else:
            self.tmp_path.unlink(missing_ok=True)
        return False


def read_parquet_for_docs(path, doc_ids, columns=None):
    """Read only the rows of the given documents from a Parquet file with a doc_id column."""
    table = pq.read_table(path, columns=columns, filters=[("doc_id", "in", list(doc_ids))])
    return table.to_pandas()
