"""
Tải dữ liệu CGM ShanghaiT1DM / ShanghaiT2DM (Zhao và cộng sự, Scientific Data 2023; figshare 20444397) và gộp
thành một bảng dài: patient, record, type (T1/T2), time, cgm (mg/dL).

    python scripts/fetch_shanghai.py

12 bệnh nhân típ 1 và 100 bệnh nhân típ 2 đeo cảm biến FreeStyle Libre, 15 phút một lần đo.
"""

import hashlib
import io
import sys
import urllib.request
import warnings
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd  # noqa: E402

from src.config import BASE_DIR  # noqa: E402

URL = "https://ndownloader.figshare.com/files/38259264"
MD5 = "ecadc819dd20aeb92d60ce41ceb16fd2"  # figshare công bố
ZIP = BASE_DIR / "data" / "download" / "shanghai" / "shanghai.zip"
OUT = BASE_DIR / "data" / "output" / "datasets" / "shanghai_cgm.csv"


def download() -> Path:
    if not ZIP.exists() or ZIP.stat().st_size == 0:
        print(f"  tải {URL}")
        with urllib.request.urlopen(URL, timeout=120) as r:
            data = r.read()
        if hashlib.md5(data).hexdigest() != MD5:
            raise RuntimeError("File tải về không khớp mã md5 của figshare")
        ZIP.parent.mkdir(parents=True, exist_ok=True)
        ZIP.write_bytes(data)
    return ZIP


def load(rebuild: bool = False) -> pd.DataFrame:
    if OUT.exists() and not rebuild:
        return pd.read_csv(OUT, parse_dates=["time"], dtype={"patient": str})
    warnings.filterwarnings("ignore", message="The xlrd engine")
    rows = []
    with zipfile.ZipFile(download()) as z:
        for name in sorted(z.namelist()):
            parts = name.split("/")
            if len(parts) != 3 or not parts[1].startswith("Shanghai_T") or ".xls" not in parts[2] or "~$" in parts[2]:
                continue
            d = pd.read_excel(io.BytesIO(z.read(name)))
            col = next(c for c in d.columns if str(c).startswith("CGM"))
            record = parts[2].split(".")[0]
            rows.append(pd.DataFrame({"patient": record.split("_")[0], "record": record, "type": parts[1][9:11],
                                      "time": pd.to_datetime(d["Date"]), "cgm": pd.to_numeric(d[col], errors="coerce")}))
    df = pd.concat(rows, ignore_index=True).dropna(subset=["cgm"])
    df = df.sort_values(["record", "time"]).reset_index(drop=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)
    return df


if __name__ == "__main__":
    cgm = load(rebuild=True)
    print(f"Đã lưu {OUT}: {len(cgm):,} lần đo, {cgm.record.nunique()} bản ghi, {cgm.patient.nunique()} bệnh nhân")
