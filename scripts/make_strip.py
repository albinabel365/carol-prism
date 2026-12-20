"""Download the public-domain carol from Wikimedia Commons and cut the 20-second strip.

    python scripts/make_strip.py

Source: File:U.S._Army_Band_-_O_Tannenbaum.ogg (Commons, licence: Public domain).
"""
import hashlib
import json
import sys
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from carol_lab import audio_io  # noqa: E402

TITLE = "File:U.S._Army_Band_-_O_Tannenbaum.ogg"
UA = {"User-Agent": "carol-fft-article/1.0 (educational script)"}
START, END, SR = 0.5, 20.5, 44100


def commons_info(title):
    q = urllib.parse.urlencode({"action": "query", "titles": title, "prop": "imageinfo",
                                "iiprop": "url|extmetadata", "format": "json"})
    req = urllib.request.Request("https://commons.wikimedia.org/w/api.php?" + q, headers=UA)
    page = next(iter(json.load(urllib.request.urlopen(req))["query"]["pages"].values()))
    ii = page["imageinfo"][0]
    return ii["url"], ii["extmetadata"]["LicenseShortName"]["value"]


def main():
    src = ROOT / "audio" / "source" / "o_tannenbaum_us_army_band.ogg"
    src.parent.mkdir(parents=True, exist_ok=True)
    if not src.exists():
        url, lic = commons_info(TITLE)
        print("licence on Commons:", lic)
        assert lic.lower().startswith("public domain"), lic
        req = urllib.request.Request(url, headers=UA)
        src.write_bytes(urllib.request.urlopen(req).read())
    print("sha256", hashlib.sha256(src.read_bytes()).hexdigest())
    x = audio_io.load(src, SR)
    strip = audio_io.fade(x[int(START * SR):int(END * SR)], SR)
    strip = audio_io.normalise_peak(strip, 0.89)
    out = ROOT / "audio" / "strip"
    out.mkdir(parents=True, exist_ok=True)
    audio_io.save_wav(out / "carol_strip.wav", strip, SR)
    audio_io.save_mp3(out / "carol_strip.mp3", strip, SR)
    print("strip", len(strip) / SR, "s ->", out)


if __name__ == "__main__":
    main()
