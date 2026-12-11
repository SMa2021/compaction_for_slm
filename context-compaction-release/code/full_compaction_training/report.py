"""Consolidate the bounded inspection without launching further training."""
from pathlib import Path
from compaction_dpo.core import read,write

root=Path('artifacts/full-compaction-20261125')
data=read(root/'data-audit.json');arms={}
for arm in ('qwen','gpt','nll'):
    arms[arm]=read(root/arm/'INSPECTION_READY.json')
    if arm=='gpt':
        ledger=read(root/arm/'api-ledger.json')
        cost=sum(r['upper_cost_usd'] for r in ledger['requests'].values())
        arms[arm]['inspection_api_cost_usd']=cost
        arms[arm]['linear_pass_api_cost_estimate_usd']=cost/8*data['training_sources']
    seconds=arms[arm]['summary']['training_seconds']
    arms[arm]['linear_training_gpu_hours_per_pass']=seconds/8*data['training_sources']/3600
write(root/'INSPECTION_COMPLETE.json',{'data':data,'arms':arms,
    'next_action':'Inspect candidates, hop scores, labels, gradients, timing and cost before committing to the first 250-source blocks.',
    'estimate_caution':'Only eight initial-base sources per arm; length and accepted-pair rate can change during training.'})
print('INSPECTION_REPORT_READY',root/'INSPECTION_COMPLETE.json',flush=True)
