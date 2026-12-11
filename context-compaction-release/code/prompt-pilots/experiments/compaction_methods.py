"""Query-blind compaction variants. Only public passage text reaches these calls."""

from slm_baselines.common import extract_answer, public_input, render_context
from slm_baselines.evaluate import SUMMARY_SYSTEM, cap_context
from slm_baselines.modeling import generate

STRUCTURED_PROMPT = (
    'Create compact reusable memory from the supplied passages for unknown future questions. '
    'Write at most 350 words, aiming for at most 750 tokens; the complete memory must fit within 1024 tokens. '
    'Use flat relation records: subject | relation | object | essential qualifiers | source [index]. '
    'Cover the core fact of every passage before adding secondary details. '
    'Preserve exact entity names, aliases, institutions, locations, dates, and connections '
    'between entities across passages. Keep relation direction, negation and temporal scope. '
    'Keep different people, events and years distinct. Do not invent missing links or '
    'replace specific relationships with vague descriptions. Use only source-supported '
    'facts. Avoid repeated facts, headings, narrative introductions and nested bullets. '
    'Return only the memory records.'
)
AUDIT_PROMPT = (
    'Audit DRAFT MEMORY against ORIGINAL PASSAGES. You do not know the future question. '
    'The passages are the only authority. Identify concrete incorrect subjects, objects, '
    'relationships, dates, negations, or unsupported claims; also identify omitted core '
    'entity links, including from later passages. Preserve alternatives when the source '
    'does not resolve them. Report at most five concise issues with source paragraph '
    'indices and corrected facts. Do not invent errors, answer a question, or repeat the '
    'draft. If none are found, write NONE. Maximum 120 words.'
)
REPAIR_PROMPT = (
    'Repair and compact DRAFT MEMORY using ORIGINAL PASSAGES and AUDIT. '
    'Treat the original passages as authority and verify every suggested correction '
    'against them; the audit can be wrong. Correct unsupported claims and entity/relation '
    'confusions. Restore omitted core links across all passages, including late passages. '
    'Keep exact names, institutions, dates, locations, negations and scope. '
    'Do not resolve genuinely ambiguous sources by guessing or using outside knowledge. '
    'Write at most 350 words, aiming for at most 750 tokens, and fit the complete repaired memory within 1024 tokens. '
    'Use compact flat facts with source indices. No headings or repetitive fields. '
    'The future question is unknown. Return only the repaired memory.'
)


def passage_input(example):
    return render_context(public_input(example)['paragraphs'])


def single_pass(model, tokenizer, config, raw, system):
    result = generate(model, tokenizer, system, 'Passages:\n' + raw,
                      config['max_summary_tokens'], config['max_input_tokens'])
    return cap_context(tokenizer, extract_answer(result['text']), config['context_budget']), result


def audit_input(raw, draft):
    return 'ORIGINAL PASSAGES:\n' + raw + '\n\nDRAFT MEMORY:\n' + draft


def repair_input(raw, draft, audit):
    return audit_input(raw, draft) + '\n\nAUDIT:\n' + audit


def verify_repair(model, tokenizer, config, raw, draft):
    audit = generate(model, tokenizer, AUDIT_PROMPT, audit_input(raw, draft), 256,
                     config['max_input_tokens'])
    repair = generate(model, tokenizer, REPAIR_PROMPT,
                      repair_input(raw, draft, audit['text']),
                      config['max_summary_tokens'], config['max_input_tokens'])
    notes = cap_context(tokenizer, extract_answer(repair['text']), config['context_budget'])
    return notes, audit, repair


def stage_cost(result, reused=False):
    return {
        'input_tokens': result['input_tokens'], 'output_tokens': result['output_tokens'],
        'generation_seconds': result['generation_seconds'],
        'peak_allocated_gib': result.get('peak_allocated_gib'),
        'hit_output_limit': result['hit_output_limit'], 'reused': reused,
    }


def baseline_compactor_cost(row):
    return {'input_tokens': row['compactor_input_tokens'],
            'output_tokens': row['compactor_output_tokens'],
            'generation_seconds': row['compaction_seconds'],
            'peak_allocated_gib': row['peak_allocated_gib'],
            'hit_output_limit': row['summary_hit_output_limit'], 'reused': True}
