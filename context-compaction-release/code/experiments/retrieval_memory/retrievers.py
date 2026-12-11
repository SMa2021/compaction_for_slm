"""Official Qwen last-token embedding and yes/no reranking recipes, pinned weights."""
import time

from .core import TASK


class Dense:
    def __init__(self, spec, cache):
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(spec['model'], revision=spec['revision'], cache_dir=cache, padding_side='left')
        self.model = AutoModel.from_pretrained(spec['model'], revision=spec['revision'], cache_dir=cache, dtype=torch.bfloat16,
                                               attn_implementation='sdpa').cuda().eval()

    def encode(self, texts, queries=False):
        torch = self.torch
        if queries:
            texts = [f'Instruct: {TASK}\nQuery:{q}' for q in texts]
        results, lengths = [], []
        started = time.perf_counter()
        for begin in range(0, len(texts), 4):
            batch = self.tokenizer(texts[begin:begin+4], padding=True, truncation=False, return_tensors='pt')
            lengths.extend(batch['attention_mask'].sum(-1).tolist())
            if batch['input_ids'].shape[1] > 32768:
                raise ValueError('Embedding input overflow; no silent truncation')
            with torch.inference_mode():
                outputs = self.model(**batch.to('cuda'))
                vectors = torch.nn.functional.normalize(outputs.last_hidden_state[:, -1].float(), p=2, dim=1)
                results.append(vectors.cpu())
        return torch.cat(results), {'seconds': time.perf_counter()-started, 'input_tokens': sum(lengths),
                                    'maximum_input_tokens': max(lengths), 'items': len(texts)}


class Reranker:
    def __init__(self, spec, cache):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(spec['model'], revision=spec['revision'], cache_dir=cache, padding_side='left')
        self.model = AutoModelForCausalLM.from_pretrained(spec['model'], revision=spec['revision'], cache_dir=cache, dtype=torch.bfloat16,
                                                        attn_implementation='sdpa').cuda().eval()
        self.prefix = self.tokenizer.encode(
            '<|im_start|>system\nJudge whether the Document meets the requirements based on the Query '
            'and the Instruct provided. Note that the answer can only be "yes" or "no".'
            '<|im_end|>\n<|im_start|>user\n', add_special_tokens=False)
        self.suffix = self.tokenizer.encode('<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n',
                                            add_special_tokens=False)
        self.yes = self.tokenizer.convert_tokens_to_ids('yes')
        self.no = self.tokenizer.convert_tokens_to_ids('no')

    def scores(self, query, documents):
        torch, scores, lengths = self.torch, [], []
        started = time.perf_counter()
        for begin in range(0, len(documents), 2):
            ids = [self.prefix + self.tokenizer.encode(
                f'<Instruct>: {TASK}\n<Query>: {query}\n<Document>: {doc}', add_special_tokens=False)
                   + self.suffix for doc in documents[begin:begin+2]]
            lengths.extend(map(len, ids))
            if max(map(len, ids)) > 32768:
                raise ValueError('Reranker input overflow; no silent truncation')
            batch = self.tokenizer.pad({'input_ids': ids}, padding=True, return_tensors='pt').to('cuda')
            with torch.inference_mode():
                logits = self.model(**batch, logits_to_keep=1).logits[:, -1, :].float()
                values = torch.stack((logits[:, self.no], logits[:, self.yes]), dim=1).softmax(1)[:, 1]
                scores.extend(values.tolist())
        return scores, {'seconds': time.perf_counter()-started, 'input_tokens': sum(lengths),
                        'maximum_input_tokens': max(lengths), 'pairs': len(documents)}
