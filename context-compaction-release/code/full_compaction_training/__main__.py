import argparse
from compaction_dpo.core import read
from .protocol import Config
from .engine import run

p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--through-epoch',type=int,default=0)
p.add_argument('--inspection',action='store_true');p.add_argument('--api-budget-usd',type=float,default=10.)
a=p.parse_args();run(Config(**read(a.config)),a.through_epoch,a.inspection,a.api_budget_usd)
