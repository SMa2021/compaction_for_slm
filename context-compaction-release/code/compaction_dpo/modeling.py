"""One NF4 base, two LoRA policies, frozen adapter-disabled evaluators/reference."""
from contextlib import contextmanager
import hashlib
import json
import math
from pathlib import Path
import random
import time

from .core import ARMS,READER,JUDGE,reader_message,writer_messages,fingerprint,parse_judge,memory_failure,ratio_margin


def tensor_digest(state):
    h=hashlib.sha256()
    for name,value in sorted(state.items()):
        t=value.detach().cpu().contiguous()
        h.update(name.encode()); h.update(str(t.dtype).encode()); h.update(str(tuple(t.shape)).encode())
        h.update(t.view(-1).view(__import__('torch').uint8).numpy().tobytes())
    return h.hexdigest()


def dpo_terms(chosen,rejected,ref_chosen,ref_rejected,beta,length_margin=0.):
    import torch
    # R-DPO Eq. 9, adapting raw length to retained/source ratio. The PLUS sign
    # downweights a longer winner and upweights a shorter winner.
    z=beta*((chosen-ref_chosen)-(rejected-ref_rejected))+length_margin
    return torch.nn.functional.softplus(-z),beta*torch.sigmoid(-z).detach()


def chunked_cross_entropy_sum(logits,targets,chunk_size=32):
    """FP32 summed CE with bounded temporary vocabulary tensors during backward.

    The dense FP32 log-softmax and its saved gradient can consume gigabytes for
    long memories. Save the original logits, then recompute each token block's
    exact softmax gradient. The incoming loss scale is applied before casting
    back to the logits dtype, as in cross_entropy(logits.float(), targets).
    """
    import torch
    import torch.nn.functional as F
    from torch.autograd.function import once_differentiable
    if logits.ndim!=2 or targets.shape!=(logits.shape[0],) or chunk_size<1:
        raise ValueError('Expected nonempty token-by-vocabulary logits and aligned targets')
    if not targets.numel(): raise ValueError('Empty completion')

    class ChunkedCE(torch.autograd.Function):
        @staticmethod
        def forward(ctx,x,y):
            ctx.save_for_backward(x,y)
            total=torch.zeros((),device=x.device,dtype=torch.float32)
            for start in range(0,len(y),chunk_size):
                total+=F.cross_entropy(x[start:start+chunk_size].float(),y[start:start+chunk_size],reduction='sum')
            return total

        @staticmethod
        @once_differentiable
        def backward(ctx,scale):
            x,y=ctx.saved_tensors
            grad=torch.empty_like(x)
            for start in range(0,len(y),chunk_size):
                end=min(start+chunk_size,len(y))
                block=x[start:end].float().softmax(dim=-1)
                block[torch.arange(end-start,device=y.device),y[start:end]]-=1
                block.mul_(scale)
                grad[start:end]=block
            return grad,None

    return ChunkedCE.apply(logits,targets)


def chunked_head_cross_entropy_sum(hidden,head,targets,chunk_size=32):
    """Project hidden-state blocks instead of retaining a full vocabulary tensor."""
    import torch
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint
    if hidden.ndim!=2 or targets.shape!=(len(hidden),) or not len(targets) or chunk_size<1:
        raise ValueError('Expected aligned hidden states and completion targets')
    def loss(block,labels):
        return F.cross_entropy(head(block).float(),labels,reduction='sum')
    terms=[]
    for start in range(0,len(targets),chunk_size):
        block=hidden[start:start+chunk_size]; labels=targets[start:start+chunk_size]
        terms.append(checkpoint(loss,block,labels,use_reentrant=False)
                     if torch.is_grad_enabled() and block.requires_grad else loss(block,labels))
    return torch.stack(terms).sum()


class Runtime:
    def __init__(self,cfg):
        import torch
        from peft import LoraConfig,get_peft_model,prepare_model_for_kbit_training,get_peft_model_state_dict,set_peft_model_state_dict
        from slm_baselines.modeling import load_model
        self.cfg=cfg; self.device='cuda:0'; self.base_cfg=json.loads(Path(cfg.model_config).read_text())
        torch.manual_seed(cfg.seed); torch.cuda.manual_seed_all(cfg.seed)
        model,self.tok=load_model(self.base_cfg)
        model=prepare_model_for_kbit_training(model,use_gradient_checkpointing=True,
                    gradient_checkpointing_kwargs={'use_reentrant':False})
        self.lora=LoraConfig(task_type='CAUSAL_LM',r=cfg.rank,lora_alpha=cfg.alpha,lora_dropout=0.,target_modules='all-linear',bias='none')
        self.model=get_peft_model(model,self.lora,adapter_name='judge')
        self.model.add_adapter('nll',self.lora)
        initial={k:v.detach().cpu().clone() for k,v in get_peft_model_state_dict(self.model,adapter_name='judge').items()}
        set_peft_model_state_dict(self.model,initial,adapter_name='nll')
        self.model.config.use_cache=False
        for module in self.model.modules():
            if isinstance(module,torch.nn.Dropout): module.p=0.
        self.parameters={}; self.optimizers={}
        for arm in ARMS:
            self.model.set_adapter(arm)
            named=[(n,p) for n,p in self.model.named_parameters() if p.requires_grad]
            if not named or any('lora_' not in n or f'.{arm}.' not in n for n,p in named): raise RuntimeError('Only the active LoRA may be trainable')
            self.parameters[arm]=[p for _,p in named]
            self.optimizers[arm]=torch.optim.AdamW(self.parameters[arm],lr=cfg.learning_rate)
        self.model.eval(); self.reference_checks={}
        if self.adapter_digest('judge')!=self.adapter_digest('nll'): raise RuntimeError('Adapters must share identical initialization')
        self.initial_digest=self.adapter_digest('judge')
        self.trainable_parameters={a:sum(p.numel() for p in ps) for a,ps in self.parameters.items()}

    def adapter_state(self,arm):
        from peft import get_peft_model_state_dict
        return {k:v.detach().cpu().clone() for k,v in get_peft_model_state_dict(self.model,adapter_name=arm).items()}

    def adapter_digest(self,arm): return tensor_digest(self.adapter_state(arm))

    @contextmanager
    def frozen(self):
        active=self.model.active_adapter; was_training=self.model.training
        self.model.eval()
        try:
            with self.model.disable_adapter(): yield
        finally:
            self.model.set_adapter(active); self.model.train(was_training)

    def ids(self,system,user):
        from slm_baselines.modeling import chat_ids
        return chat_ids(self.tok,system,user)

    def _logp(self,prefix,target):
        import torch
        import torch.nn.functional as F
        if not prefix or not target or len(prefix)+len(target)>self.cfg.max_sequence_tokens:
            raise ValueError('Prompt plus completion overflow; no truncation permitted')
        x=torch.tensor([prefix+target[:-1]],dtype=torch.long,device=self.device)
        y=torch.tensor(target,dtype=torch.long,device=self.device)
        with torch.autocast(device_type='cuda',dtype=torch.bfloat16):
            if len(target)>4096:
                if torch.is_grad_enabled():
                    # Preserve full long memories: offload saved activations,
                    # rather than imposing a smaller generation/token ceiling.
                    with torch.autograd.graph.save_on_cpu(pin_memory=True):
                        return self._bounded_head_logp(x,y)
                return self._bounded_head_logp(x,y)
            logits=self.model(input_ids=x,attention_mask=torch.ones_like(x),use_cache=False,logits_to_keep=len(target)).logits[0]
        if logits.shape[0]!=len(target): raise RuntimeError('Target logit alignment failure')
        # Long frozen-reference completions can exhaust memory too. Keep the
        # established dense path for short QA answers and the reference probe.
        if len(target)>256 or (torch.is_grad_enabled() and logits.requires_grad):
            return -chunked_cross_entropy_sum(logits,y)
        return -F.cross_entropy(logits.float(),y,reduction='sum')

    def _bounded_head_logp(self,x,y):
        """Same Qwen decoder/head, with bounded projection and CE intermediates.

        Qwen3_5ForCausalLM.forward calls this decoder, slices the final hidden
        states, then calls lm_head. Preserve that alignment and its active LoRA
        modules; checkpoint the frozen head by token block for long targets.
        """
        import torch
        head=self.model.get_output_embeddings()
        if any(p.requires_grad for p in head.parameters()):
            raise RuntimeError('Bounded projection expects the frozen Qwen output head')
        decoder=self.model.get_base_model().model
        hidden=decoder(input_ids=x,attention_mask=torch.ones_like(x),use_cache=False).last_hidden_state[0,-len(y):]
        return -chunked_head_cross_entropy_sum(hidden,head,y)

    def reference_logp(self,prefix,target):
        import torch
        with self.frozen(),torch.no_grad(): return float(self._logp(prefix,target))

    def memory_tokens(self,text): return self.tok.encode(text,add_special_tokens=False)+[self.tok.eos_token_id]

    def _generate(self,system,user,limit,seed,sample):
        import torch
        prefix=self.ids(system,user)
        if len(prefix)+limit>self.cfg.max_sequence_tokens: raise ValueError('Generation overflow; no truncation permitted')
        torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
        x=torch.tensor([prefix],dtype=torch.long,device=self.device)
        kwargs={'do_sample':True,'temperature':self.cfg.temperature,'top_p':self.cfg.top_p,'top_k':self.cfg.top_k} if sample else {'do_sample':False}
        self.model.eval(); torch.cuda.synchronize(); start=time.perf_counter()
        with torch.no_grad():
            out=self.model.generate(input_ids=x,attention_mask=torch.ones_like(x),max_new_tokens=limit,
                    num_beams=1,use_cache=True,pad_token_id=self.tok.pad_token_id,logits_to_keep=1,**kwargs)
        torch.cuda.synchronize(); generated=out[0,len(prefix):].tolist()
        eos=self.model.generation_config.eos_token_id
        eos=[eos] if isinstance(eos,int) else (eos or [])
        return {'text':self.tok.decode(generated,skip_special_tokens=True),'prefix_sha256':fingerprint(prefix),
                'input_tokens':len(prefix),'output_tokens':len(generated),'seconds':time.perf_counter()-start,
                'hit_limit':len(generated)==limit and generated[-1] not in eos,'seed':seed}

    def generate_memory(self,arm,record,round_index,sample_index,evaluation=False):
        from slm_baselines.common import extract_answer
        self.model.set_adapter(arm); self.model.eval(); attempts=[]
        for attempt in range(self.cfg.max_length_retries+1):
            s,u=writer_messages(record['source'],self.cfg.memory_budget)
            if attempt: s+=f' Be shorter: aim for at most {max(8,self.cfg.memory_budget//2)} tokens.'
            seed=int(fingerprint([self.cfg.seed,round_index,record['id'],arm,sample_index,attempt,evaluation])[:8],16)%2147483647
            g=self._generate(s,u,self.cfg.eval_max_new_tokens if evaluation else self.cfg.max_new_tokens,seed,not evaluation)
            text=extract_answer(g['text']); count=len(self.tok.encode(text,add_special_tokens=False))
            failure=memory_failure(text,count,g['hit_limit'],self.cfg.memory_budget)
            valid=failure is None
            attempts.append(dict(g,retained_tokens=count,valid=valid,failure=failure))
            if valid: break
        return {'id':fingerprint([round_index,record['id'],arm,sample_index,evaluation]),'source_id':record['id'],
            'round':round_index,'origin':arm,'sample':sample_index,'policy_sha256':self.adapter_digest(arm),
            'memory':text,'tokens':count,'source_tokens':record['source_tokens'],'valid':valid,'failure':failure,'hard_clipped':False,'attempts':attempts}

    def qa_nll(self,record,memory):
        """Equal-question mean of target-variant means of per-answer-token NLL."""
        per_question=[]
        for q in record['qas']:
            prefix=self.ids(READER,reader_message(memory,q)); values=[]
            for answer in q['answers']:
                target=self.tok.encode(answer,add_special_tokens=False)
                values.append(-self.reference_logp(prefix,target)/len(target))
            per_question.append(sum(values)/len(values))
        return sum(per_question)/len(per_question)

    def judge_pair(self,record,a,b):
        from .core import judge_message,stable_judge_preference
        outputs=[]
        for swapped in (False,True):
            attempts=[]
            for retry in range(2):
                system=JUDGE+(' Use a JSON object with a nonempty reason and preference equal to A, B, TIE, or UNCERTAIN.' if retry else '')
                seed=int(fingerprint([self.cfg.seed,a['id'],b['id'],swapped,retry])[:8],16)%2147483647
                with self.frozen(): g=self._generate(system,judge_message(record,a,b,swapped),self.cfg.judge_max_tokens,seed,False)
                try:
                    if g['hit_limit']: raise ValueError('Judge output capped')
                    parse_judge(g['text']); error=None
                except (ValueError,TypeError,KeyError) as ex: error=str(ex)
                attempts.append(dict(g,error=error))
                if error is None: break
            outputs.append(attempts)
        try:
            if any(o[-1]['error'] for o in outputs): raise ValueError('Malformed judge output')
            verdict=stable_judge_preference(outputs[0][-1]['text'],outputs[1][-1]['text'])
            return {'valid':True,'preference':verdict,'outputs':outputs,'error':None}
        except ValueError as ex: return {'valid':False,'preference':None,'outputs':outputs,'error':str(ex)}

    def train_pairs(self,arm,pairs,records,round_index):
        import torch
        self.model.set_adapter(arm); self.model.train()
        opt=self.optimizers[arm]; before=self.adapter_digest(arm)
        other=next(a for a in ARMS if a!=arm); other_before=self.adapter_digest(other)
        order=list(pairs); random.Random(self.cfg.seed+round_index).shuffle(order)
        stats=[]
        for epoch in range(self.cfg.epochs_per_round):
            for start in range(0,len(order),self.cfg.gradient_accumulation):
                batch=order[start:start+self.cfg.gradient_accumulation]; opt.zero_grad(set_to_none=True)
                for pair in batch:
                    rec=records[pair['source_id']]; s,u=writer_messages(rec['source'],self.cfg.memory_budget)
                    prefix=self.ids(s,u); winner=pair['labels'][arm]['winner']
                    chosen=pair['a'] if pair['a']['id']==winner else pair['b']
                    rejected=pair['b'] if chosen is pair['a'] else pair['a']
                    ct=self.memory_tokens(chosen['memory']); rt=self.memory_tokens(rejected['memory'])
                    refc=pair['references'][chosen['id']]; refr=pair['references'][rejected['id']]
                    length_delta=(chosen['tokens']-rejected['tokens'])/rec['source_tokens']
                    penalty=pair.get('lambdas',self.cfg.lambdas)[arm]
                    length_margin=ratio_margin(chosen['tokens'],rejected['tokens'],rec['source_tokens'],penalty)
                    with torch.no_grad():
                        current_c=self._logp(prefix,ct); current_r=self._logp(prefix,rt)
                        loss,coef=dpo_terms(current_c,current_r,refc,refr,self.cfg.beta,length_margin)
                    if not torch.isfinite(loss): raise RuntimeError('Nonfinite DPO loss')
                    # Exact DPO gradient, recomputed one branch at a time to avoid retaining two large graphs.
                    (-coef*self._logp(prefix,ct)/len(batch)).backward()
                    (coef*self._logp(prefix,rt)/len(batch)).backward()
                    stats.append({'epoch':epoch,'pair_id':pair['id'],'loss':float(loss),
                                  'chosen_id':chosen['id'],'rejected_id':rejected['id'],
                                  'length_delta':length_delta,'length_penalty':penalty,'length_margin':length_margin,
                                  'chosen_current_logp':float(current_c),'rejected_current_logp':float(current_r)})
                gradients=[p.grad for p in self.parameters[arm] if p.grad is not None]
                if not gradients or not all(torch.isfinite(g).all() for g in gradients): raise RuntimeError('Missing/nonfinite LoRA gradient')
                norm=torch.nn.utils.clip_grad_norm_(self.parameters[arm],self.cfg.max_grad_norm)
                if not torch.isfinite(norm) or norm<=0: raise RuntimeError('Zero/nonfinite gradient norm')
                opt.step(); opt.zero_grad(set_to_none=True)
        after=self.adapter_digest(arm)
        if before==after: raise RuntimeError(f'{arm} adapter did not change')
        if self.adapter_digest(other)!=other_before: raise RuntimeError('Inactive adapter was modified')
        return {'arm':arm,'pairs':len(pairs),'microsteps':len(stats),'updates':self.cfg.epochs_per_round*math.ceil(len(order)/self.cfg.gradient_accumulation),
                'before_sha256':before,'after_sha256':after,'inactive_adapter_unchanged':True,'losses':stats}

    def save(self,directory,next_lambdas):
        import torch
        d=Path(directory); d.mkdir(parents=True,exist_ok=True)
        state={'adapters':{a:self.adapter_state(a) for a in ARMS},'optimizers':{a:o.state_dict() for a,o in self.optimizers.items()},
               'lambdas':next_lambdas,'cpu_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all()}
        tmp=d/'training.pt.writing'; torch.save(state,tmp); tmp.replace(d/'training.pt')
        self.model.save_pretrained(d/'peft',selected_adapters=list(ARMS),safe_serialization=True)
        return {a:self.adapter_digest(a) for a in ARMS}

    def restore(self,path):
        import torch
        from peft import set_peft_model_state_dict
        state=torch.load(path,map_location='cpu',weights_only=False)
        for a in ARMS:
            set_peft_model_state_dict(self.model,state['adapters'][a],adapter_name=a)
            self.optimizers[a].load_state_dict(state['optimizers'][a])
        torch.set_rng_state(state['cpu_rng']); torch.cuda.set_rng_state_all(state['cuda_rng'])
        return state['lambdas']
