"""Download the CMS 'Medicare Inpatient Hospitals - by Provider and Service' public CSVs (data.cms.gov, no login).
URLs come from the public catalog https://data.cms.gov/data.json. Files go into their own new folder cms_data/raw (downloaded files are
untrusted data: they are only ever read as CSV text, never executed). Each file's size and sha256 are written to cms_data/raw/manifest.json."""
import hashlib, json, os, sys, time
import requests

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "..", "cms_data", "raw")
URLS = {
    2019: "https://data.cms.gov/sites/default/files/2023-05/6602e715-b301-4a38-954d-b8d5aec12b87/MUP_IHP_RY23_P03_V10_DY19_PRVSVC.CSV",
    2022: "https://data.cms.gov/sites/default/files/2024-05/7d1f4bcd-7dd9-4fd1-aa7f-91cd69e452d3/MUP_INP_RY24_P03_V10_DY22_PrvSvc.CSV",
    2023: "https://data.cms.gov/sites/default/files/2025-05/ca1c9013-8c7c-4560-a4a1-28cf7e43ccc8/MUP_INP_RY25_P03_V10_DY23_PrvSvc.CSV",
    2024: "https://data.cms.gov/sites/default/files/2026-04/828defb5-c9e6-4442-8c1b-f27bc0799daf/MUP_INP_RY26_P03_V10_DY24_PrvSvc.CSV",
}
os.makedirs(RAW, exist_ok=True)
mpath = os.path.join(RAW, "manifest.json")
man = json.load(open(mpath)) if os.path.exists(mpath) else {}
for year, url in URLS.items():
    dest = os.path.join(RAW, f"inpatient_{year}.csv")
    if str(year) in man and os.path.exists(dest) and os.path.getsize(dest) == man[str(year)]["bytes"]:
        print(year, "already downloaded", flush=True); continue
    for attempt in range(4):
        try:
            h, n = hashlib.sha256(), 0
            with requests.get(url, stream=True, timeout=(30, 120)) as r:
                r.raise_for_status()
                with open(dest + ".part", "wb") as f:
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk); h.update(chunk); n += len(chunk)
            assert n > 1_000_000, f"suspiciously small download: {n} bytes"
            os.replace(dest + ".part", dest)
            man[str(year)] = dict(url=url, bytes=n, sha256=h.hexdigest())
            json.dump(man, open(mpath, "w"), indent=1)
            print(year, f"{n/1e6:.1f} MB", flush=True); break
        except Exception as e:
            print(year, "attempt", attempt + 1, type(e).__name__, str(e)[:100], flush=True); time.sleep(5 * (attempt + 1))
    else:
        print(year, "FAILED"); sys.exit(1)
print("CMS_DOWNLOAD_DONE")
