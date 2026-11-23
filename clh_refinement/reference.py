"""Gold-independent retrieval over the existing pinned FY2022 official bank."""
from collections import Counter, defaultdict
import math
import re

from gold_error_analysis.icd2022 import code_check, load_reference, normalize, resolve_rule

STOP = {'the', 'and', 'with', 'without', 'other', 'unspecified', 'disease', 'condition', 'of', 'in', 'to', 'a', 'an'}


def words(text):
    return set(re.findall(r'[a-z0-9]{2,}', text.lower())) - STOP


class OfficialRetriever:
    """Small lexical candidate retriever; no gold, Qdrant service, or embeddings required.

    Uses official descriptions plus Alphabetic Index paths. Retrieval absence is
    never interpreted as absence of a valid code or a clinical diagnosis.
    """
    def __init__(self, directory=None):
        self.bank, self.manifest = load_reference() if directory is None else load_reference(directory)
        self.postings, self.terms, self.labels, self.description_terms = defaultdict(set), {}, {}, {}
        for key, entry in self.bank['codes'].items():
            if not entry['valid']:
                continue
            paths = self.bank['index'].get(key, [])
            terms = words(entry['description'] + ' ' + ' '.join(
                str(p.get('path', p)) if isinstance(p, dict) else str(p) for p in paths))
            self.terms[key] = terms
            self.description_terms[key] = words(entry['description'])
            self.labels[key] = entry['tabular_name']
            for word in terms:
                self.postings[word].add(key)
        self.idf = {w: math.log(1 + len(self.terms)/(1+len(ids))) for w, ids in self.postings.items()}

    def checks(self, codes):
        return [code_check(c, self.bank) for c in codes]

    def valid_only(self, codes):
        return [c for c in codes if code_check(c, self.bank)['status'] == 'valid']

    def retrieve(self, query, affected_codes=(), limit=8):
        query_terms = words(query)
        scores = Counter()
        for word in sorted(query_terms):
            for key in self.postings.get(word, ()):
                scores[key] += self.idf[word] / math.sqrt(max(1, len(self.terms[key])))
                if word in self.description_terms[key]:
                    scores[key] += 5 * self.idf[word] / math.sqrt(max(1, len(self.description_terms[key])))
        # Include nearby valid codes for comparison, using an affected code's family.
        families = {normalize(c)[:3] for c in affected_codes if normalize(c)}
        for key in self.terms:
            if key[:3] in families and scores.get(key, 0):
                scores[key] += 0.5
        ranked = sorted(scores, key=lambda key: (-scores[key], key))[:limit]
        return [{'code': self.labels[key], 'description': self.bank['codes'][key]['description'],
                 'retrieval_score': round(scores[key], 6), 'source': 'official_FY2022_description_and_index'} for key in ranked]

    def context(self, codes):
        rule_ids = set(self.bank['general_rule_ids'])
        for code in codes:
            entry = self.bank['codes'].get(normalize(code))
            if entry:
                rule_ids.update(entry['rule_ids'])
        # Only text, kind and owner go to the model. Full provenance is resolved on disk.
        return {'release': self.bank['release'], 'code_checks': self.checks(codes),
                'rules': {rid: {k: self.bank['rules'][rid][k] for k in ('kind', 'owner', 'text')}
                          for rid in sorted(rule_ids)},
                'limits': 'Scoped retrieval, not exhaustive guideline review. Excludes2 alone is not a prohibition. No sequencing task.'}

    def rule_provenance(self, ids):
        return {rid: resolve_rule(rid, self.bank) for rid in ids}
