import requests
import json
import time

# Try all known/guessed API endpoint patterns for the SIH portal
headers = {
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
    'Accept': 'application/json, text/plain, */*',
    'Referer': 'https://www.sih.gov.in/sih2026PS',
    'Origin': 'https://www.sih.gov.in'
}

endpoints = [
    "https://www.sih.gov.in/api2/getAllSIH2026PS",
    "https://www.sih.gov.in/api2/getPS/software",
    "https://www.sih.gov.in/api2/getAllPS2026",
    "https://www.sih.gov.in/api2/sih2026",
    "https://www.sih.gov.in/api/getAllSIH2026PS",
    "https://www.sih.gov.in/api/sih2026PS",
    "https://api.sih.gov.in/api2/getAllSIH2026PS",
    "https://sih.gov.in/api2/getAllSIH2026PS",
    "https://www.sih.gov.in/api2/getAllSIH2026PS?page=1&limit=50",
    "https://www.sih.gov.in/api2/getAllSIH2026PS?track=software",
]

for url in endpoints:
    try:
        r = requests.get(url, headers=headers, timeout=10)
        print(f"{r.status_code} | {url}")
        if r.status_code == 200:
            try:
                data = r.json()
                print(f"  -> JSON! Keys: {list(data.keys()) if isinstance(data, dict) else f'Array of {len(data)}'}")
                with open('found_api.json', 'w') as f:
                    json.dump(data, f)
                print("  -> Saved to found_api.json")
                break
            except:
                print(f"  -> Not JSON, content: {r.text[:200]}")
    except Exception as e:
        print(f"ERROR | {url} | {e}")
    time.sleep(0.5)
