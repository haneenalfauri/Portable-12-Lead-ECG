"""Download and load the PTB-XL dataset (Wagner et al., 2020; PhysioNet, CC BY 4.0).

Only the 100 Hz version of the waveforms is used (10 s per ECG, shape 12 x 1000).
Records are downloaded file by file and cached, so a subset can be used for a
quick run and the rest added later.
"""

from __future__ import annotations

import ast
import concurrent.futures as cf
import random
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

BASE_URL = "https://physionet.org/files/ptb-xl/1.0.3/"
ZIP_URL = "https://www.physionet.org/content/ptb-xl/get-zip/1.0.3/"
SUPERCLASSES = ("NORM", "MI", "STTC", "CD", "HYP")


def _download(url: str, dest: Path, retries: int = 6) -> None:
    """Download one file, retrying with backoff when the server is busy (5xx / 429)."""
    if dest.exists() and dest.stat().st_size > 0:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(retries):
        try:
            urllib.request.urlretrieve(url, tmp)
            tmp.rename(dest)
            return
        except (urllib.error.HTTPError, urllib.error.URLError, ConnectionError, TimeoutError) as err:
            code = getattr(err, "code", None)
            if code is not None and code < 500 and code != 429:
                raise
            if attempt == retries - 1:
                raise
            time.sleep(2 ** attempt + random.random())


def download_zip(root: str | Path) -> Path:
    """Download the whole dataset as one zip (about 1.7 GB) and extract it.

    Much faster than fetching thousands of small files. Returns the folder that
    contains ``ptbxl_database.csv``; later calls reuse the extracted copy.
    """
    root = Path(root)
    done_marker = root / ".zip_extracted"
    if done_marker.exists():
        return Path(done_marker.read_text().strip())

    root.mkdir(parents=True, exist_ok=True)
    zip_path = root / "ptb-xl-1.0.3.zip"
    if not zip_path.exists():
        tmp = zip_path.with_suffix(".zip.part")
        with urllib.request.urlopen(ZIP_URL) as resp, open(tmp, "wb") as out:
            done, step = 0, 200 * 2**20
            while chunk := resp.read(2**20):
                out.write(chunk)
                done += len(chunk)
                if done % step < 2**20:
                    print(f"  {done / 2**30:.1f} GB downloaded")
        tmp.rename(zip_path)

    print("extracting...")
    with zipfile.ZipFile(zip_path) as zf:
        members = [m for m in zf.namelist() if "/records500/" not in m]   # 100 Hz is enough
        zf.extractall(root, members=members)
    zip_path.unlink()
    folder = next(p for p in root.glob("*/ptbxl_database.csv")).parent
    done_marker.write_text(str(folder))
    return folder


def load_metadata(root: str | Path) -> pd.DataFrame:
    """Download (if needed) and read ptbxl_database.csv with diagnostic superclasses."""
    root = Path(root)
    for name in ("ptbxl_database.csv", "scp_statements.csv"):
        _download(BASE_URL + name, root / name)

    meta = pd.read_csv(root / "ptbxl_database.csv", index_col="ecg_id")
    meta["scp_codes"] = meta["scp_codes"].apply(ast.literal_eval)
    scp = pd.read_csv(root / "scp_statements.csv", index_col=0)
    scp = scp[scp["diagnostic"] == 1]

    def superclasses(codes: dict) -> list[str]:
        return sorted({scp.loc[c, "diagnostic_class"] for c in codes if c in scp.index})

    meta["superclasses"] = meta["scp_codes"].apply(superclasses)
    return meta


def download_records(meta: pd.DataFrame, root: str | Path, workers: int = 4) -> None:
    """Download the 100 Hz waveform files for the rows in ``meta``.

    Files already on disk are skipped, so an interrupted download can simply be
    restarted. A few parallel connections keep PhysioNet's servers happy.
    """
    root = Path(root)
    jobs = []
    for rel in meta["filename_lr"]:
        for ext in (".hea", ".dat"):
            jobs.append((BASE_URL + rel + ext, root / (rel + ext)))
    todo = [j for j in jobs if not (j[1].exists() and j[1].stat().st_size > 0)]
    print(f"{len(jobs) - len(todo)} files already downloaded, {len(todo)} to go")
    with cf.ThreadPoolExecutor(workers) as pool:
        for k, _ in enumerate(pool.map(lambda j: _download(*j), todo), start=1):
            if k % 2000 == 0:
                print(f"  {k}/{len(todo)} files")


def load_signals(meta: pd.DataFrame, root: str | Path) -> np.ndarray:
    """Return waveforms of shape (n, 12, 1000) in the standard lead order."""
    import wfdb

    root = Path(root)
    out = []
    for rel in meta["filename_lr"]:
        sig, info = wfdb.rdsamp(str(root / rel))
        order = [info["sig_name"].index(n) for n in
                 ("I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6")]
        out.append(sig[:, order].T)
    return np.nan_to_num(np.stack(out)).astype(np.float32)


def select_records(meta: pd.DataFrame, n: int | None = None, seed: int = 0,
                   drop_problems: bool = True) -> pd.DataFrame:
    """Pick records for the experiment.

    Recordings flagged by the PTB-XL validators for electrode problems are
    dropped, since their lead placement may already be wrong. With ``n`` set,
    a random subset is returned, stratified by the recommended fold.
    """
    m = meta
    if drop_problems and "electrodes_problems" in m:
        m = m[m["electrodes_problems"].isna()]
    if n is not None and n < len(m):
        m = m.groupby("strat_fold", group_keys=False).apply(
            lambda g: g.sample(n=max(1, round(n * len(g) / len(m))), random_state=seed)
        )
    return m.sort_index()
