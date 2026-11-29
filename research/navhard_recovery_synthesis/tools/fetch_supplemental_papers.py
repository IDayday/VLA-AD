import concurrent.futures
import json
from pathlib import Path
import requests
from bs4 import BeautifulSoup

root = Path(__file__).resolve().parents[1]
ids = ['2611.27515', '2608.30122', '2606.14032', '2609.30818', '2610.36079',
       '2609.20756', '2609.01799', '2611.29205', '2610.13232', '2606.19836']
def fetch(identifier):
    out = root / 'literature' / 'papers'
    record = {'id': identifier, 'sources': []}
    for kind in ['abs', 'html']:
        url = 'https://arxiv.org/' + kind + '/' + identifier
        try:
            response = requests.get(url, timeout=(15, 50))
            response.raise_for_status()
            soup = BeautifulSoup(response.text, 'html.parser')
            for tag in soup(['script', 'style', 'nav', 'footer', 'header']):
                tag.decompose()
            main = soup.find('main') or soup
            text = main.get_text('\n', strip=True)
            (out / (identifier + '.' + kind + '.txt')).write_text(text)
            record['sources'].append({'url': url, 'characters': len(text), 'path': str((out / (identifier + '.' + kind + '.txt')).relative_to(root))})
        except Exception as error:
            record['sources'].append({'url': url, 'error': str(error)})
    print(json.dumps(record), flush=True)
    return record
with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
    records = list(pool.map(fetch, ids))
(root / 'literature/SUPPLEMENTAL_SOURCE_RECEIPT.json').write_text(json.dumps(records, indent=2))
