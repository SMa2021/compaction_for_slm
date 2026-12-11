"""Cached Responses-API preferences with explicit credentials and a spending cap."""
import json
import math
import os
from pathlib import Path
import urllib.error
import urllib.request

from compaction_dpo.core import JUDGE,judge_message,parse_judge,stable_judge_preference,fingerprint,read,write


class BudgetExceeded(RuntimeError):pass


def credential(cfg):
    if cfg.api_key_file:
        path=Path(cfg.api_key_file)
        if any(p=='.env' or p.startswith('.env.') for p in path.parts):raise ValueError('.env access prohibited')
        key=path.read_text().strip()
        if key.startswith(('OPENAI_API_KEY=','DIGITALOCEAN_MODEL_ACCESS_KEY=')):
            key=key.split('=',1)[1].strip().strip('\"\'')
    else:
        name=cfg.api_key_env or ('OPENAI_API_KEY' if cfg.provider=='openai' else 'DIGITALOCEAN_MODEL_ACCESS_KEY')
        key=os.environ.get(name,'').strip()
    if not key or '\n' in key or '\r' in key:raise ValueError('No usable API credential; provide an environment variable or non-.env key file')
    return key


def response_text(raw):
    if raw.get('status')!='completed':raise ValueError('API judgment incomplete or failed')
    texts=[c['text'] for item in raw.get('output',[]) if item.get('type')=='message'
        for c in item.get('content',[]) if c.get('type')=='output_text' and isinstance(c.get('text'),str)]
    text='\n'.join(texts).strip()
    if not text:raise ValueError('No final output_text; reasoning is not a judgment')
    parse_judge(text)
    return text


class APIJudge:
    # Standard short-context rates, verified 2026-11-24. Include cache-write upper rate.
    RATES={'gpt-6-luna':(.125,.5),'gpt-6.2-astra':(10.,40.),
        'gpt-5-mini':(.25,2.),'gpt-5.4-mini':(.75,4.5)}

    def __init__(self,cfg,root,budget_usd):
        if not budget_usd or not math.isfinite(budget_usd) or budget_usd<=0:raise ValueError('Explicit positive API spending cap required')
        name=cfg.api_model.removeprefix('openai-')
        if name not in self.RATES:raise ValueError('No verified price guard for this model')
        self.INPUT_UPPER_PER_MILLION,self.OUTPUT_PER_MILLION=self.RATES[name]
        self.cfg=cfg;self.root=Path(root);self.root.mkdir(parents=True,exist_ok=True)
        self.key=credential(cfg);self.budget=float(budget_usd)
        self.base='https://api.openai.com/v1' if cfg.provider=='openai' else 'https://inference.do-ai.run/v1'
        self.ledger_path=self.root/'api-ledger.json'
        self.ledger=read(self.ledger_path) if self.ledger_path.exists() else {'requests':{},'budget_history':[]}
        if not self.ledger['budget_history'] or self.ledger['budget_history'][-1]!=self.budget:
            self.ledger['budget_history'].append(self.budget);write(self.ledger_path,self.ledger)

    def models(self):
        req=urllib.request.Request(self.base+'/models',headers={'Authorization':'Bearer '+self.key})
        try:
            with urllib.request.urlopen(req,timeout=self.cfg.api_timeout_seconds) as r:raw=json.load(r)
        except urllib.error.HTTPError as e:raise RuntimeError(f'API model-list request returned HTTP {e.code}') from None
        ids=[r['id'] for r in raw.get('data',[])]
        write(self.root/'api-model-access.json',{'model':self.cfg.api_model,'listed':self.cfg.api_model in ids,
            'provider':self.cfg.provider,'matching_ids':[m for m in ids if 'gpt-6' in m or 'gpt-5' in m]})
        if self.cfg.api_model not in ids:raise RuntimeError('Requested model is not listed for this API credential')
        return True

    def prior_cost(self):
        return sum(r['upper_cost_usd'] for p in self.cfg.api_prior_ledgers for r in read(p)['requests'].values())

    def request(self,payload):
        request_id=fingerprint([self.base,payload]);cache=self.root/'api-cache'/(request_id+'.json')
        if cache.exists():return read(cache)['response']
        if request_id in self.ledger['requests']:raise RuntimeError('Unresolved prior API request; preserve reserved cost before retrying')
        # UTF-8 byte count is a deliberately loose token upper bound, plus framing.
        reservation=((len(json.dumps(payload,ensure_ascii=False).encode())+1024)*self.INPUT_UPPER_PER_MILLION+
                     self.cfg.api_max_output_tokens*self.OUTPUT_PER_MILLION)/1e6
        spent=self.prior_cost()+sum(r['upper_cost_usd'] for r in self.ledger['requests'].values())
        if spent+reservation>self.budget:
            write(self.root/'needs-budget.json',{'budget_usd':self.budget,'charged_upper_estimate':spent,'next_request_upper_estimate':reservation})
            raise BudgetExceeded('API spending cap would be exceeded; saved candidates and labels can be resumed')
        entry={'status':'reserved','upper_cost_usd':reservation,'model':self.cfg.api_model}
        self.ledger['requests'][request_id]=entry;write(self.ledger_path,self.ledger)
        req=urllib.request.Request(self.base+'/responses',data=json.dumps(payload).encode(),
            headers={'Authorization':'Bearer '+self.key,'Content-Type':'application/json'},method='POST')
        try:
            with urllib.request.urlopen(req,timeout=self.cfg.api_timeout_seconds) as r:raw=json.load(r)
        except urllib.error.HTTPError as e:
            entry['status']='http_error';entry['http_status']=e.code;write(self.ledger_path,self.ledger)
            # Never record Authorization headers or the credential in errors.
            message=e.read(16384).decode(errors='replace').replace(self.key,'[credential redacted]')
            entry['error_body']=message;write(self.ledger_path,self.ledger)
            raise RuntimeError(f'Judge API returned HTTP {e.code}: {message[:2000]}') from None
        except (TimeoutError,urllib.error.URLError,json.JSONDecodeError):
            entry['status']='usage_unknown';write(self.ledger_path,self.ledger)
            raise RuntimeError('Judge request failed; maximum reserved cost retained') from None
        usage=raw.get('usage') or {}
        if all(type(usage.get(k)) is int and usage[k]>=0 for k in ('input_tokens','output_tokens')):
            entry['upper_cost_usd']=(usage['input_tokens']*self.INPUT_UPPER_PER_MILLION+
                usage['output_tokens']*self.OUTPUT_PER_MILLION)/1e6
            entry['usage']=usage;entry['status']='usage_recorded'
        else:entry['status']='usage_unknown'
        write(cache,{'response':raw,'request_id':request_id,'model':self.cfg.api_model})
        write(self.ledger_path,self.ledger)
        return raw

    def judge_pair(self,record,a,b):
        outputs=[]
        for swapped in (False,True):
            attempts=[]
            for retry in range(2):
                system=JUDGE+(' Return the requested JSON preference and brief reason.' if retry else '')
                payload={'model':self.cfg.api_model,'input':[{'role':'system','content':system},
                    {'role':'user','content':judge_message(record,a,b,swapped)}],
                    'reasoning':{'effort':self.cfg.api_reasoning_effort},'max_output_tokens':self.cfg.api_max_output_tokens,
                    'store':False,'text':{'format':{'type':'json_schema','name':'memory_preference','strict':True,
                        'schema':{'type':'object','properties':{'reason':{'type':'string'},
                            'preference':{'type':'string','enum':['A','B','TIE','UNCERTAIN']}},
                            'required':['reason','preference'],'additionalProperties':False}}}}
                raw=self.request(payload)
                try:text=response_text(raw);error=None
                except ValueError as e:text='';error=str(e)
                attempts.append({'text':text,'error':error,'response_id':raw.get('id'),
                    'returned_model':raw.get('model'),'usage':raw.get('usage'),'request_id':fingerprint([self.base,payload])})
                if error is None:break
            outputs.append(attempts)
        try:
            if any(o[-1]['error'] for o in outputs):raise ValueError('No valid final judgment')
            preference=stable_judge_preference(outputs[0][-1]['text'],outputs[1][-1]['text'])
            return {'valid':True,'preference':preference,'outputs':outputs,'error':None,'provider':self.cfg.provider}
        except ValueError as e:return {'valid':False,'preference':None,'outputs':outputs,'error':str(e),'provider':self.cfg.provider}
