"""Download a daily UCAR CDAAC Metop-A precise orbit

The default date is the observation in Nygren et al. (2012) and Markkanen
et al. (2013). The downloaded SP3 can be used by the tests and examples

https://www.cosmic.ucar.edu/what-we-do/data-processing-center/data
"""

import argparse
import datetime as dt
import io
import tarfile
from pathlib import Path
from urllib.request import urlopen

ARCHIVE = "https://data.cosmic.ucar.edu/gnss-ro/metopa/repro2016/level1b"
OBSERVATION_DATE = dt.date(2010, 12, 1)


def download_orbit(date: dt.date, output_dir: Path) -> Path:
    """Extract the precision orbit from the Metop-A repro2016 daily archive."""
    year, day = date.strftime("%Y/%j").split("/")
    url = f"{ARCHIVE}/{year}/{day}/leoOrb_repro2016_{year}_{day}.tar.gz"
    with urlopen(url, timeout=30) as response:
        archive = io.BytesIO(response.read())

    with tarfile.open(fileobj=archive, mode="r:gz") as tar:
        [member] = [member for member in tar.getmembers() if member.isfile() and member.name.endswith("_sp3")]
        stream = tar.extractfile(member)
        if stream is None:
            raise ValueError(f"No SP3 data in {url}")
        payload = stream.read()

    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / Path(member.name).name
    path.write_bytes(payload)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", type=dt.date.fromisoformat, default=OBSERVATION_DATE)
    parser.add_argument("--output-dir", type=Path, default=Path("."))
    args = parser.parse_args()
    print(download_orbit(args.date, args.output_dir))


if __name__ == "__main__":
    main()
