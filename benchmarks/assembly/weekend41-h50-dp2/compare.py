"""在每个完整更新上归并两个 rank，核对不同微批下的相同输入和参数轨迹。"""
import hashlib
import importlib.util
import json
from pathlib import Path
import statistics
import sys

root = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('historical_compare', root.parent/'full4-descent/comm-tune/compare.py')
historical = importlib.util.module_from_spec(spec)
spec.loader.exec_module(historical)

def load(path):
    rows = [json.loads((path/f'rank-{i}.json').read_text()) for i in range(2)]
    assert json.loads((path/'measured.json').read_text())['valid']
    groups = []
    for update in range(1, 7):
        records = [r for rank in rows for r in rank['records'] if r['update']==update]
        hashes = sorted(h for r in records for h in r['input_sample_sha256'])
        assert len(hashes)==32
        groups.append(dict(input_sha256=hashlib.sha256(''.join(hashes).encode()).hexdigest(),
                           loss=sum(r['loss']*r['samples'] for r in records)/32,
                           grad_norm=statistics.mean(r['grad_norm'] for r in records if r['sync'])))
    return rows, groups

def compare(left, right):
    a, ua = load(left)
    b, ub = load(right)
    result = dict(left=left.name, right=right.name,
                  same_input_multiset_each_update=[x['input_sha256']==y['input_sha256'] for x,y in zip(ua,ub)],
                  initial_weights_and_indices_equal=all(x[k]==y[k] for x,y in zip(a,b) for k in
                     ('master_initial_sample_sha256','master_indices_sha256','master_group_numel')))
    for k in ('loss','grad_norm'):
        result[k] = historical.difference([(str(i),x[k],y[k]) for i,(x,y) in enumerate(zip(ua,ub),1)],k)
    va,vb = [[v for _,v in historical.flatten([rank['master_sample_delta'] for rank in ranks])] for ranks in (a,b)]
    result['master_delta']=historical.difference([(str(i),x,y) for i,(x,y) in enumerate(zip(va,vb,strict=True))],'master_delta')
    return result

if __name__=='__main__':
    print(json.dumps(compare(Path(sys.argv[1]),Path(sys.argv[2])),ensure_ascii=False,indent=2))
