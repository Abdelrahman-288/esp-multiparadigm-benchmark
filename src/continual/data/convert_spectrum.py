"""Chunked converter from raw spectrum.csv to float32 spectrum.npy.

Never loads the entire 1.8GB CSV into memory. Creates a memory-mapped numpy array
and writes chunk-by-chunk to guarantee minimal RAM usage.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from tqdm import tqdm


def convert_csv_to_npy(
    csv_path: Path,
    npy_path: Path,
    expected_rows: int = 6032,
    expected_cols: int = 12103,
    chunk_size: int = 250,
    delimiter: str = ";"
) -> Path:
    """Converts large ASCII spectrum CSV to float32 .npy in streaming chunks.

    Args:
        csv_path: Path to raw spectrum.csv
        npy_path: Destination path for spectrum.npy
        expected_rows: Expected total row count (default: 6032)
        expected_cols: Expected frequency bins (default: 12103)
        chunk_size: Number of rows processed per chunk
        delimiter: CSV separator (default: ';')

    Returns:
        Path to generated npy file.
    """
    csv_path = Path(csv_path)
    npy_path = Path(npy_path)

    if not csv_path.exists():
        raise FileNotFoundError(f"Source spectrum CSV not found: {csv_path}")

    npy_path.parent.mkdir(parents=True, exist_ok=True)
    temp_npy_path = npy_path.with_suffix(".tmp.npy")

    print(f"Creating memory-mapped destination: {temp_npy_path} ({expected_rows} x {expected_cols} float32)...")
    # Pre-allocate binary npy file with header
    # Using open and np.lib.format.open_memmap
    mmap_arr = np.lib.format.open_memmap(
        str(temp_npy_path),
        mode="w+",
        dtype=np.float32,
        shape=(expected_rows, expected_cols)
    )

    rows_written = 0
    print(f"Streaming {csv_path} in chunks of {chunk_size} rows...")

    # Read CSV in chunks
    chunk_iter = pd.read_csv(
        csv_path,
        sep=delimiter,
        header=None,
        chunksize=chunk_size,
        dtype=np.float32,
        engine="c"
    )

    with tqdm(total=expected_rows, desc="Converting spectrum CSV -> NPY", unit="rows") as pbar:
        for chunk in chunk_iter:
            num_rows = len(chunk)
            if rows_written + num_rows > expected_rows:
                raise ValueError(
                    f"CSV has more rows than expected {expected_rows}. Found {rows_written + num_rows}."
                )
            mmap_arr[rows_written : rows_written + num_rows, :] = chunk.values
            rows_written += num_rows
            pbar.update(num_rows)

    mmap_arr.flush()
    del mmap_arr  # Close memmap file descriptor

    if rows_written != expected_rows:
        raise ValueError(f"Incomplete conversion: wrote {rows_written} of expected {expected_rows} rows.")

    # Atomic rename
    if npy_path.exists():
        npy_path.unlink()
    temp_npy_path.rename(npy_path)
    print(f"Successfully converted and saved {npy_path} ({npy_path.stat().st_size / (1024*1024):.2f} MB).")
    return npy_path


if __name__ == "__main__":
    from src.continual.utils.paths import get_data_dir

    data_dir = get_data_dir()
    csv_file = data_dir / "spectrum.csv"
    npy_file = data_dir / "spectrum.npy"

    if npy_file.exists():
        print(f"Target {npy_file} already exists ({npy_file.stat().st_size} bytes). Skipping.")
        sys.exit(0)

    convert_csv_to_npy(csv_file, npy_file)
