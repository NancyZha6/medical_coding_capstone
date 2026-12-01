"""Lossless JSON grammar-whitespace compaction; preserve every string byte."""
from copy import deepcopy
import json
from clh_refinement.data import Failure


def compact_messages(messages):
    result=deepcopy(messages)
    for item in result:
        if item['role']=='user':
            original=json.loads(item['content'])
            item['content']=json.dumps(original,ensure_ascii=False,separators=(',',':'))
            if json.loads(item['content'])!=original:
                raise Failure('encoding','Parsed request content changed during compaction')
    return result
