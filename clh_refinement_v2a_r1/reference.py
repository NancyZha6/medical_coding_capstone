"""Same FY2022 bank/ranking; verification gets bounded official provenance."""
from clh_refinement.reference import OfficialRetriever as V1Retriever
from gold_error_analysis.icd2022 import normalize


def canonical(code, bank):
    key = normalize(code)
    return key[:3] + ('.'+key[3:] if len(key)>3 else '') if key in bank['codes'] else code


def canonical_codes(codes, bank):
    return sorted({canonical(c, bank) for c in codes})


class OfficialRetriever(V1Retriever):
    def __init__(self, directory=None):
        super().__init__(directory)
        # Formatting only. Candidate scores, order, count and identities stay V1.
        self.labels = {key:canonical(value,self.bank) for key,value in self.labels.items()}

    def verification_context(self, codes):
        context = self.context(codes)
        conventions = dict(context['rules'])
        for code in sorted(set(codes)):
            key = normalize(code)
            for i, path in enumerate(self.bank['index'].get(key, [])[:6]):
                conventions[f'IDX:{key}:{i}'] = {'kind':'alphabetic_index',
                    'owner':code, 'text':path, 'source_file':'index.xml',
                    **self.bank['sources']['index.xml']}
        # These short extracts are from the existing pinned official PDF, not new resources.
        targets = {
            'CTX:inpatient_uncertain':('If the diagnosis documented at the time of discharge',
                                     'Note: This guideline is applicable only to inpatient admissions'),
            'CTX:unspecified':('Sign/symptom and “unspecified” codes have acceptable', None),
            'CTX:default_code':('A code listed next to a main term in the ICD-10-CM Alphabetic Index', None),
        }
        for cid,(needle,end) in targets.items():
            for rid, rule in sorted(self.bank['rules'].items()):
                text = rule['text']
                if rule.get('source_file') != 'guidelines.pdf' or needle not in text:
                    continue
                start = text.index(needle)
                # Do not use the outpatient uncertainty paragraph for the inpatient policy.
                if cid == 'CTX:inpatient_uncertain' and 'H. Uncertain Diagnosis' not in text[:start]:
                    continue
                stop = text.find(end, start) if end else -1
                excerpt = text[start:stop+len(end)+180] if stop>=0 else text[start:start+1600]
                conventions[cid] = {'kind':'official_guideline', 'owner':rule['owner'],
                    'text':excerpt, 'parent_reference_id':rid, 'source_file':'guidelines.pdf',
                    **self.bank['sources']['guidelines.pdf']}
                break
        context['conventions'] = conventions
        return context
