import argparse
import json
from compaction_dpo.__main__ import writer_lock
from .engine import config_from_file,run,validate_run


def main():
    p=argparse.ArgumentParser(description='Continue one Qwen writer with local or API preferences.')
    p.add_argument('command',choices=('run','validate','model-access'))
    p.add_argument('--config',required=True);p.add_argument('--api-budget-usd',type=float)
    p.add_argument('--stop-after-batches',type=int)
    a=p.parse_args();cfg=config_from_file(a.config)
    if a.stop_after_batches is not None and a.stop_after_batches<1:p.error('Positive batch count required')
    if a.command=='model-access':
        from .api import APIJudge
        result={'model_listed':APIJudge(cfg,cfg.output,a.api_budget_usd).models()}
    elif a.command=='validate':result=validate_run(cfg)
    else:
        with writer_lock(cfg.output):
            result=run(cfg,a.stop_after_batches,a.api_budget_usd)
            if result['complete']:result['validation']=validate_run(cfg)
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
