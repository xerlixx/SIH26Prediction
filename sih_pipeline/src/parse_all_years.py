import urllib.request
import re
import pandas as pd
from bs4 import BeautifulSoup
from pathlib import Path

urls = {
    2024: 'https://web.archive.org/web/20250421135003/https://www.sih.gov.in/sih2024PS',
    2023: 'https://web.archive.org/web/20240417024821/https://sih.gov.in/sih2023PS',
    2022: 'https://web.archive.org/web/20230528225845/https://sih.gov.in/sih2022PS',
    2020: 'https://web.archive.org/web/20210919162521/https://www.sih.gov.in/sih2020PS'
}
headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36'}

out_dir = Path(__file__).parent.parent / "data" / "raw"
out_dir.mkdir(parents=True, exist_ok=True)

all_records = []

for year, url in urls.items():
    print(f"Fetching and parsing year {year} from {url}...")
    try:
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=45) as r:
            html = r.read().decode('utf-8', errors='ignore')
            
        soup = BeautifulSoup(html, 'html.parser')
        table = soup.find('table', {'id': 'dataTablePS'}) or soup.find('table')
        if not table:
            print(f"No table found for {year}")
            continue
            
        tbody = table.find('tbody') or table
        rows = tbody.find_all('tr', recursive=False)
        print(f"Processing {len(rows)} rows for {year}...")
        
        year_records = []
        for idx, row in enumerate(rows):
            tds = row.find_all('td', recursive=False)
            td_texts = [re.sub(r'\s+', ' ', td.get_text(strip=True)) for td in tds]
            if len(td_texts) < 4:
                continue
                
            if year in [2024, 2023, 2022]:
                org = td_texts[1] if len(td_texts) > 1 else ""
                full_content = td_texts[2] if len(td_texts) > 2 else ""
                title_parts = re.split(r'Problem Statement Details|Description', full_content)
                title = title_parts[0].strip() if title_parts else full_content[:150].strip()
                desc_match = re.search(r'Description(.*?)Organization', full_content)
                desc = desc_match.group(1).strip() if desc_match else title
                
                cat = td_texts[3] if len(td_texts) > 3 else "Software"
                ps_num = td_texts[4] if len(td_texts) > 4 else f"PS{year}_{idx+1}"
                sub_count_raw = td_texts[5] if len(td_texts) > 5 else "0"
                theme = td_texts[6] if len(td_texts) > 6 else "Miscellaneous"
            else: # 2020
                org = td_texts[0] if len(td_texts) > 0 else ""
                full_content = td_texts[1] if len(td_texts) > 1 else ""
                title_parts = re.split(r'Problem Statement Details|Description', full_content)
                title = title_parts[0].strip() if title_parts else full_content[:150].strip()
                desc_match = re.search(r'Description(.*?)Organization', full_content)
                desc = desc_match.group(1).strip() if desc_match else title
                
                cat = td_texts[2] if len(td_texts) > 2 else "Software"
                ps_num = td_texts[3] if len(td_texts) > 3 else f"PS{year}_{idx+1}"
                sub_count_raw = td_texts[4] if len(td_texts) > 4 else "0"
                theme = td_texts[5] if len(td_texts) > 5 else "Miscellaneous"

            if "organization" in org.lower() or "problem statement" in title.lower():
                continue

            sub_count_match = re.search(r'(\d+)', str(sub_count_raw))
            sub_count = int(sub_count_match.group(1)) if sub_count_match else 0
            
            rec = {
                "ps_number": ps_num,
                "title": title,
                "description": desc,
                "organization": org,
                "theme": theme,
                "category": cat,
                "submission_count": sub_count,
                "year": year,
                "source": "wayback_real",
                "global_index": idx,
                "total_ps_count": len(rows),
                "page_no": (idx // 10) + 1,
                "position_on_page": (idx % 10) + 1,
            }
            year_records.append(rec)
            
        df_year = pd.DataFrame(year_records)
        df_year = df_year.drop_duplicates(subset=["ps_number"], keep="first")
        csv_file = out_dir / f"sih_{year}_real.csv"
        df_year.to_csv(csv_file, index=False)
        print(f"Saved {len(df_year)} records for {year} to {csv_file}")
        all_records.extend(df_year.to_dict(orient="records"))
    except Exception as e:
        print(f"Error parsing year {year}: {e}")

print(f"\nAll years parsed! Total records extracted: {len(all_records)}")
