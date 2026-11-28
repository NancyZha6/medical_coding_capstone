"""FY2022-only lexical retrieval; qualifiers, aliases and exact Index anchors."""
from collections import Counter, defaultdict
import math
import re

from clh_refinement_v2a_r1.reference import OfficialRetriever as BaseReference

# General terminology, never admission IDs, reference labels or code answers.
ALIASES = {
    'copd':'chronic obstructive pulmonary disease', 'htn':'hypertension',
    'dm':'diabetes mellitus', 'dm1':'type 1 diabetes mellitus',
    'dm2':'type 2 diabetes mellitus', 't1dm':'type 1 diabetes mellitus',
    't2dm':'type 2 diabetes mellitus', 'picc':'peripherally inserted central venous catheter',
    'afib':'atrial fibrillation', 'a fib':'atrial fibrillation',
    'gerd':'gastroesophageal reflux disease', 'ckd':'chronic kidney disease',
    'aki':'acute kidney injury', 'bph':'benign prostatic hyperplasia',
    'pvd':'peripheral vascular disease', 'chf':'congestive heart failure',
}
STOP = {'the','and','of','in','to','a','an','disease','condition','nos','nec'}
ALIAS_RE = re.compile(r'\b(?:'+'|'.join(re.escape(k) for k in sorted(ALIASES,key=len,reverse=True))+r')\b')


def expand(text):
    result=text.casefold().replace('gastro-esophageal','gastroesophageal')
    return ALIAS_RE.sub(lambda m:ALIASES[m[0]],result)


def words(text):
    tokens=set(re.findall(r'[a-z]+|\d+(?:\.\d+)?',expand(text))) - STOP
    # Explicit type/stage qualifiers are features, not stop words or inferred diagnoses.
    for dimension,value in re.findall(r'\b(type|stage|grade)\s+(\d+(?:\.\d+)?)\b',expand(text)):
        tokens.add(dimension+'_'+value)
    return tokens


def mainterm(path):
    # Parenthesized nonessential modifiers can be absent from the documented term.
    return re.sub(r'\s+',' ',re.sub(r'\([^)]*\)',' ',path)).strip().casefold()


def anchor_forms(path):
    clean=mainterm(path).replace('>',' ')
    first=path.split('>')[0]
    aliases=mainterm(first).split(',')
    rest=mainterm('>'.join(path.split('>')[1:])).replace('>',' ')
    roots=[clean]
    if len(aliases)<=3:
        roots += [a.strip()+' '+rest for a in aliases if a.strip()]
    optional=re.findall(r'\(([^()]*)\)',path)
    result=[]
    for root in roots:
        result += [root]+[root+' '+modifier for modifier in optional]+[root+' '+' '.join(optional)]
    return result


class Retriever(BaseReference):
    def __init__(self, directory=None):
        super().__init__(directory)
        self.postings=defaultdict(set);self.terms={};self.descriptors={};self.anchors=defaultdict(set)
        for code,label in self.labels.items():
            desc=self.bank['codes'][code]['description']
            self.descriptors[code]=words(desc)
            paths=[str(p.get('path',p)) if isinstance(p,dict) else str(p) for p in self.bank['index'].get(code,[])]
            terms=words(desc+' '+' '.join(paths))
            self.terms[code]=terms
            for token in terms:self.postings[token].add(code)
            # Main headings/default paths are taken from the pinned official Index.
            for path in paths:
                for form in anchor_forms(path):
                    self.anchors[' '.join(sorted(words(form)))].add(code)
        self.idf={w:math.log(1+len(self.terms)/(1+len(ids))) for w,ids in self.postings.items()}

    def retrieve(self, query, affected_codes=(), limit=8):
        q=expand(query);tokens=words(q);scores=Counter()
        for token in sorted(tokens):
            for code in self.postings.get(token,()):
                # Avoid penalizing common default codes for having many Index paths.
                scores[code]+=self.idf[token]
                if token in self.descriptors[code]:scores[code]+=3*self.idf[token]
        anchors=self.anchors.get(' '.join(sorted(tokens)),set())
        for code in anchors:scores[code]+=100
        families={str(c).replace('.','').upper()[:3] for c in affected_codes}
        requested_type=re.search(r'\btype\s+([12])\b',q)
        query_tokens=words(q)
        for code in list(scores):
            desc=self.bank['codes'][code]['description'].casefold()
            d=self.descriptors[code]
            # Rank compatible qualifiers; do not change any evidence/coding decisions.
            if requested_type and re.search(r'\btype\s+[12]\b',desc) and not re.search(r'\btype\s+'+requested_type[1]+r'\b',desc):
                del scores[code];continue
            if not query_tokens.intersection({'pregnancy','pregnant','childbirth','puerperium','neonatal','newborn','maternal'}):
                if any(x in desc for x in ('in pregnancy','in childbirth','puerperium','neonatal','newborn')):
                    scores[code]-=30
            for modifier in ('left','right','bilateral','acute','chronic'):
                if modifier in tokens and modifier in d:scores[code]+=4
            if code[:3] in families:scores[code]+=2
            if 'history' in d and 'history' not in tokens:scores[code]-=8
            if not d.intersection(tokens) and not code in anchors:scores[code]-=10
            if d-{'unspecified'} == tokens:scores[code]+=50
            if len(code)==7 and code[-1]=='A' and 'initial encounter' in desc and not any(x in q for x in ('subsequent','sequela')):
                scores[code]+=1
        ordered=sorted(scores,key=lambda c:(-scores[c],c))
        ranked=[];siblings=[];groups=set()
        for code in ordered:
            desc=self.bank['codes'][code]['description'].casefold()
            group=code[:6] if len(code)==7 and any(x in desc for x in ('initial encounter','subsequent encounter','sequela')) else code
            if group in groups:siblings.append(code)
            else:ranked.append(code);groups.add(group)
            if len(ranked)>=limit:break
        ranked=(ranked+siblings)[:limit]
        return [{'code':self.labels[c], 'description':self.bank['codes'][c]['description'],
                 'retrieval_score':round(scores[c],6), 'source':'B1_pinned_FY2022_qualifier_and_index_retrieval',
                 'official_mainterm_anchor':c in anchors} for c in ranked]
