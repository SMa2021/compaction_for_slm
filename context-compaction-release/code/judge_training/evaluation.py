import copy
from pathlib import Path
import math
import statistics as st
from compaction_dpo.core import read,write,fingerprint
from compaction_dpo_branches.evaluation import answer
from tools.ablate_nll_source_headings import strip_source_headings


def summary(rows):
    return {'sources':len(rows),'mean_reader_nll':st.mean(r['reader_nll'] for r in rows),
        'ppl':math.exp(st.mean(r['reader_nll'] for r in rows)),
        'answer_f1':100*st.mean(st.mean(a['aliases']['answer_f1'] for a in r['answers']) for r in rows),
        'answer_em':100*st.mean(st.mean(a['aliases']['answer_em'] for a in r['answers']) for r in rows),
        'mean_retained_fraction':st.mean(r['memory_tokens']/r['original_source_tokens'] for r in rows),
        'mean_memory_tokens':st.mean(r['memory_tokens'] for r in rows),
        'failures':sum(not r['generation']['valid'] for r in rows)}


def evaluate(runtime,records,aliases,index,directory):
    directory=Path(directory);policy=runtime.adapter_digest('judge')
    if (directory/'dev.json').exists():
        saved=read(directory/'dev.json')
        if saved['policy']!=policy:raise ValueError('Stale dev cache')
        return saved
    rows=[]
    for variant in ('with_headings','without_headings'):
        for rec in records:
            path=directory/'dev-cache'/variant/(fingerprint(rec['id'])+'.json')
            if path.exists():
                row=read(path)
                if row['generation']['policy_sha256']!=policy:raise ValueError('Stale generation cache')
            else:
                writer_rec=copy.deepcopy(rec)
                if variant=='without_headings':writer_rec['source']=strip_source_headings(rec['source'])[0]
                writer_rec['source_tokens']=len(runtime.tok.encode(writer_rec['source'],add_special_tokens=False))
                print('JUDGE_ONLY_DEV_START',variant,rec['id'],flush=True)
                generation=runtime.generate_memory('judge',writer_rec,index,0,evaluation=True)
                memory=generation['memory'] if generation['valid'] else ''
                row={'source_id':rec['id'],'variant':variant,'generation':generation,
                    'original_source_tokens':rec['source_tokens'],'memory_tokens':generation['tokens'] if generation['valid'] else 0,
                    'reader_nll':runtime.qa_nll(rec,memory),'retrieval_only_nll':runtime.qa_nll(rec,''),
                    'answers':[answer(runtime,q,memory,directory/'answer-cache',aliases[q['id']]) for q in rec['qas']]}
                write(path,row)
            rows.append(row);print('JUDGE_ONLY_DEV',variant,rec['id'],row['reader_nll'],flush=True)
    result={'policy':policy,'global_round':index+1,'records':rows,
        'summary':{v:summary([r for r in rows if r['variant']==v]) for v in ('with_headings','without_headings')}}
    write(directory/'dev.json',result);return result
