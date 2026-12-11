"""Real-GPU DPO gradient/adapter isolation check; no compaction quality claim."""
import json
from pathlib import Path
import torch
from .core import Config,writer_messages,write
from .modeling import Runtime


def main():
    cfg=Config().validate(); runtime=Runtime(cfg)
    p=Path('artifacts/hop-memory-expanded-20261119-v1/panel.json')
    from tools.hop_memory_pilot_v2 import source_text
    record={'id':'gradient-probe','source':source_text(json.loads(p.read_text())[0])}
    record['source_tokens']=len(runtime.tok.encode(record['source'],add_special_tokens=False))
    a={'id':'a','memory':'The documents contain factual information.','tokens':7}
    b={'id':'b','memory':'The documents contain information.','tokens':6}
    for c in (a,b): c['tokens']=len(runtime.tok.encode(c['memory'],add_special_tokens=False))
    s,u=writer_messages(record['source'],cfg.memory_budget); prefix=runtime.ids(s,u)
    refs={c['id']:runtime.reference_logp(prefix,runtime.memory_tokens(c['memory'])) for c in (a,b)}
    pair={'id':'probe-pair','source_id':record['id'],'a':a,'b':b,'references':refs,
          'labels':{'judge':{'winner':'a'},'nll':{'winner':'b'}}}
    before=runtime.reference_logp(prefix,runtime.memory_tokens(a['memory']))
    torch.cuda.reset_peak_memory_stats()
    updates=[runtime.train_pairs(arm,[pair],{record['id']:record},0) for arm in ('judge','nll')]
    after=runtime.reference_logp(prefix,runtime.memory_tokens(a['memory']))
    assert abs(before-after)<1e-5
    path=Path('artifacts/compaction-dpo-ordinal-probe')
    hashes=runtime.save(path/'checkpoint',dict(cfg.lambdas))
    runtime.restore(path/'checkpoint/training.pt')
    assert all(runtime.adapter_digest(a)==hashes[a] for a in ('judge','nll'))
    result={'passed':True,'purpose':'DPO autograd/adapter feasibility only; manual probe labels are not training supervision.',
       'source_tokens':len(runtime.tok.encode(record['source'],add_special_tokens=False)),
       'updates':updates,'frozen_reference_logp_before':before,'frozen_reference_logp_after':after,
       'trainable_parameters':runtime.trainable_parameters,'adapter_hashes':hashes,
       'peak_allocated_gib':torch.cuda.max_memory_allocated()/2**30,'checkpoint_restore_verified':True}
    write(path/'report.json',result); print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__': main()
