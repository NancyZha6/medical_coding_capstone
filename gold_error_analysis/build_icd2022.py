"""Build an offline reference snapshot from pinned official FY2022 April files.

Build-time only: python -m gold_error_analysis.build_icd2022 --source-dir DIR
Requires pypdf==6.1.3. Runtime inference needs no PDF parser or network access.
"""
import argparse
from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET

RELEASE = 'ICD-10-CM FY2022 April 1 update'
BASE = 'https://ftp.cdc.gov/pub/health_statistics/nchs/Publications/ICD10CM/2022/'
SOURCES = {
    'order.txt': (BASE + 'icd10cm_order_2022.txt', '6fd40ef6ab4860d3299578bf15fa7e2dba17d271efc3929c56b3353a45f22cc7'),
    'tabular.xml': (BASE + 'icd10cm_tabular_2022.xml', 'a75ebed3efc3d61a6641593fb575a1972c92cdef83eaa397990a428eda226248'),
    'index.xml': (BASE + 'icd10cm_index_2022.xml', 'ed499c12d22a41e556221f846d7f78a4a86c50043fdfd44b72afb53655f705e3'),
    'guidelines.pdf': ('https://www.cms.gov/files/document/fy-2022-icd-10-cm-coding-guidelines-updated-02012022.pdf', '6e8d7e2cae4a5db403ca3f819fb3b45df94d448e66449d2c608c2dcf7409f039'),
}


def text(node):
    return ''.join(node.itertext()).strip() if node is not None else ''


def build(source_dir, output_dir):
    from pypdf import PdfReader
    provenance = {}
    for name, (url, expected) in SOURCES.items():
        actual = hashlib.sha256((source_dir / name).read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f'Official snapshot hash mismatch: {name}')
        provenance[name] = {'url': url, 'sha256': actual}
    codes = {}
    for line in (source_dir / 'order.txt').read_text(encoding='utf-8-sig').splitlines():
        if not line.strip():
            continue
        code, flag = line[6:13].strip(), line[14:15]
        if not re.fullmatch(r'[A-Z][0-9][A-Z0-9]{1,5}', code) or flag not in {'0', '1'} or code in codes:
            raise ValueError('Malformed or duplicate official order entry')
        codes[code] = {'valid': flag == '1', 'description': line[77:].strip(), 'tabular_name': code,
                       'rule_ids': []}
    root = ET.parse(source_dir / 'tabular.xml').getroot()
    if root.findtext('version') != '2022':
        raise ValueError('Wrong tabular year')
    rules = {}
    tags = {'useAdditionalCode', 'codeAlso', 'codeFirst', 'excludes1', 'excludes2', 'includes',
            'inclusionTerm', 'sevenChrNote', 'sevenChrDef', 'notes'}
    def walk(node, inherited, location):
        name = node.findtext('name') or node.get('id') or node.tag
        path = location + '/' + node.tag + '[' + name + ']'
        active = list(inherited)
        for child in node:
            if child.tag not in tags:
                continue
            passages = list(child) or [child]
            for passage in passages:
                value = text(passage)
                if not value:
                    continue
                rid = f'T{len(rules)+1:05d}'
                rules[rid] = {'reference_id': rid, 'kind': child.tag, 'owner': name,
                              'text': value, 'location': path + '/' + child.tag,
                              'source_file': 'tabular.xml'}
                active.append(rid)
        if node.tag == 'diag':
            code = name.replace('.', '')
            if code not in codes:
                raise ValueError(f'Tabular/order mismatch: {name}')
            codes[code].update(tabular_name=name, rule_ids=active)
        for child in node:
            if child.tag in {'chapter', 'section', 'diag'}:
                walk(child, active, path)
    walk(root, [], '')
    index_root = ET.parse(source_dir / 'index.xml').getroot()
    if index_root.findtext('version') != '2022':
        raise ValueError('Wrong index year')
    index = defaultdict(list)
    def index_walk(node, parents):
        title = text(node.find('title'))
        chain = parents + ([title] if title else [])
        code = (node.findtext('code') or '').strip().replace('.', '')
        if code in codes:
            entry = ' > '.join(chain)
            if entry not in index[code]:
                index[code].append(entry)
        for child in node:
            if child.tag in {'mainTerm', 'term'}:
                index_walk(child, chain)
    for letter in index_root.findall('letter'):
        for term in letter.findall('mainTerm'):
            index_walk(term, [])
    pdf = PdfReader(source_dir / 'guidelines.pdf')
    pages = [p.extract_text() for p in pdf.pages]
    if len(pages) != 115 or '2022' not in pages[0] or 'April 1, 2022' not in pages[0]:
        raise ValueError('Wrong guideline edition')
    sections = [
        ('G_IB_7', [13, 14], '7. Multiple coding for a single condition', '8. Acute and Chronic Conditions'),
        ('G_IB_9', [14], '9. Combination Code', '10. Sequela'),
        ('G_IA_12', [9, 10], '12. Excludes Notes', '13. Etiology/manifestation'),
        ('G_IA_13', [10, 11], '13. Etiology/manifestation', '14. “And”'),
    ]
    general_ids = []
    for rid, numbers, start, end in sections:
        value = '\n'.join(pages[n-1] for n in numbers)
        begin = value.index(start)
        value = value[begin:value.index(end, begin + len(start))].strip()
        rules[rid] = {'reference_id': rid, 'kind': 'guideline', 'owner': rid[2:], 'text': value,
                      'location': {'section': rid[2:].replace('_', '.'), 'pdf_pages': numbers},
                      'source_file': 'guidelines.pdf'}
        general_ids.append(rid)
    search_ids = []
    for page_number, value in enumerate(pages[6:], 7):
        start, index_number = 0, 0
        while start < len(value):
            end = min(start + 1500, len(value))
            if end < len(value):
                boundary = value.rfind('\n', start + 900, end)
                if boundary >= 0:
                    end = boundary + 1
            rid = f'P{page_number:03d}C{index_number:02d}'
            rules[rid] = {'reference_id': rid, 'kind': 'guideline', 'owner': f'PDF page {page_number}',
                          'text': value[start:end], 'location': {'pdf_page': page_number, 'start_char': start, 'end_char': end},
                          'source_file': 'guidelines.pdf'}
            search_ids.append(rid)
            if end == len(value):
                break
            start, index_number = end - 180, index_number + 1
    bank = {'release': RELEASE, 'sources': provenance, 'codes': codes, 'rules': rules,
            'index': dict(index), 'general_rule_ids': general_ids, 'search_rule_ids': search_ids}
    output_dir.mkdir(parents=True, exist_ok=True)
    packed = gzip.compress(json.dumps(bank, ensure_ascii=False, sort_keys=True).encode(), mtime=0)
    (output_dir / 'reference.json.gz').write_bytes(packed)
    manifest = {'release': RELEASE, 'sha256': hashlib.sha256(packed).hexdigest(), 'sources': provenance,
                'entries': len(codes), 'valid_codes': sum(c['valid'] for c in codes.values()),
                'rules': len(rules), 'index_entries': sum(map(len, index.values()))}
    (output_dir / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, default=Path(__file__).parent / 'references/icd2022')
    parser.add_argument('--download', action='store_true', help='Download public pinned official sources before building')
    args = parser.parse_args()
    if args.download:
        import httpx
        args.source_dir.mkdir(parents=True, exist_ok=True)
        for name, (url, expected) in SOURCES.items():
            path = args.source_dir / name
            if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == expected:
                continue
            response = httpx.get(url, timeout=180, follow_redirects=True)
            response.raise_for_status()
            if hashlib.sha256(response.content).hexdigest() != expected:
                raise ValueError(f'Official source changed: {name}')
            path.write_bytes(response.content)
    build(args.source_dir, args.output_dir)
