"""Explicit prepare, resumable train and artifact-validation entry points."""
import argparse
from contextlib import contextmanager
import json
from pathlib import Path


@contextmanager
def writer_lock(root):
    import fcntl
    root=Path(root); root.mkdir(parents=True,exist_ok=True)
    with (root/'writer.lock').open('a') as stream:
        try: fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError as ex: raise RuntimeError('Another process is writing this run') from ex
        try: yield
        finally: fcntl.flock(stream,fcntl.LOCK_UN)


def main():
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest='command',required=True)
    prepare=sub.add_parser('prepare-musique')
    prepare.add_argument('--input',required=True); prepare.add_argument('--output',required=True)
    prepare.add_argument('--model-config',default='configs/mised_qwen35_4b.json')
    prepare.add_argument('--retrieval-method',choices=('cached','bm25'),default='cached')
    prepare.add_argument('--retrieval-root'); prepare.add_argument('--retrieval-budget',type=int,default=512)
    prepare.add_argument('--max-source-tokens',type=int,default=6000)
    prepare.add_argument('--train',type=int,required=True); prepare.add_argument('--dev',type=int,required=True)
    prepare.add_argument('--test',type=int,default=0); prepare.add_argument('--seed',type=int,default=20261120)
    prepare.add_argument('--include-aliases',action='store_true')
    run=sub.add_parser('run'); run.add_argument('--config',required=True)
    run.add_argument('--stop-after-round',type=int,help='Stop after this many total rounds, preserving the original run signature for resume.')
    validate=sub.add_parser('validate'); validate.add_argument('--config',required=True)
    args=p.parse_args()
    if args.command=='prepare-musique':
        from transformers import AutoTokenizer
        from .core import read
        from .data import prepare_musique
        if min(args.train,args.dev)<1 or args.test<0: p.error('Positive train/dev and nonnegative test counts required')
        config=read(args.model_config)
        tok=AutoTokenizer.from_pretrained(config['model'],revision=config['revision'])
        data=prepare_musique(args.input,args.output,tok,{'train':args.train,'dev':args.dev,'test':args.test},
              args.retrieval_root,args.retrieval_budget,args.retrieval_method,args.max_source_tokens,args.seed,args.include_aliases)
        print(json.dumps({'output':args.output,'sources':{k:len(v) for k,v in data['splits'].items()},'provenance':data['provenance']},indent=2))
    else:
        from .engine import config_from_file,run as train,validate_run
        cfg=config_from_file(args.config)
        if args.command=='validate': print(json.dumps(validate_run(cfg),indent=2)); return
        if args.stop_after_round is not None and args.stop_after_round<1: p.error('Stopping round must be positive')
        with writer_lock(cfg.output):
            result=train(cfg,args.stop_after_round)
            if result['complete']: result['validation']=validate_run(cfg)
            print(json.dumps(result,indent=2))


if __name__=='__main__': main()
