"""Download the fixed UCI dataset and verify the CSV used in the experiments."""

from pathlib import Path
import hashlib
import io
from urllib.request import urlopen
import zipfile

URL = "https://archive.ics.uci.edu/static/public/967/phiusiil+phishing+url+dataset.zip"
FILENAME = "PhiUSIIL_Phishing_URL_Dataset.csv"
SHA256 = "a236549cd369cd80bd478ff8e1779cbf44c58d5c3f79f7a51a1adbed7d06d1c6"


def main():
    target = Path("work") / FILENAME
    if target.exists():
        data = target.read_bytes()
    else:
        with urlopen(URL, timeout=120) as response:
            archive = response.read()
        with zipfile.ZipFile(io.BytesIO(archive)) as source:
            data = source.read(FILENAME)
    digest = hashlib.sha256(data).hexdigest()
    if digest != SHA256:
        raise ValueError(f"Dataset checksum mismatch: {digest}")
    target.parent.mkdir(exist_ok=True)
    target.write_bytes(data)
    print(f"Verified {target}: {digest}")


if __name__ == "__main__":
    main()
