from pathlib import Path


def restore(runtime,path,restore_rng=True):
    import torch
    from peft import set_peft_model_state_dict
    state=torch.load(path,map_location='cpu',weights_only=False)
    set_peft_model_state_dict(runtime.model,state['adapters']['judge'],adapter_name='judge')
    runtime.optimizers['judge'].load_state_dict(state['optimizers']['judge'])
    if any(g['lr']!=runtime.cfg.learning_rate for g in runtime.optimizers['judge'].param_groups):raise ValueError('Changed learning rate')
    if restore_rng:
        torch.set_rng_state(state['cpu_rng']);torch.cuda.set_rng_state_all(state['cuda_rng'])
    return {'policy':runtime.adapter_digest('judge'),
        'optimizer_steps':sorted({int(s['step']) for s in runtime.optimizers['judge'].state.values()})}


def save(runtime,directory):
    import torch
    path=Path(directory);path.mkdir(parents=True,exist_ok=True)
    state={'adapters':{'judge':runtime.adapter_state('judge')},
        'optimizers':{'judge':runtime.optimizers['judge'].state_dict()},
        'cpu_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all()}
    tmp=path/'training.pt.writing';torch.save(state,tmp);tmp.replace(path/'training.pt')
    runtime.model.save_pretrained(path/'peft',selected_adapters=['judge'],safe_serialization=True)
    return runtime.adapter_digest('judge')
