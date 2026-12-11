"""Label-free retrieval inputs, bounded packing, and post-hoc source diagnostics."""
from slm_baselines.common import bm25_order
from mised_baselines.data import history, transcript

METHODS = ('bm25', 'dense', 'hybrid', 'reranked')
BUDGETS = (512, 1024, 1536, 2048)
MEMORY_BUDGETS = (1024, 1536, 2048)
HYBRID_MEMORY_BUDGETS = (1024, 1536)
TASK = ('Given a meeting question and its preceding discussion, retrieve meeting '
        'transcript passages that provide evidence to answer the current question.')


def query(record, turn):
    return ('Preceding discussion:\n' + history(record, turn) +
            '\n\nCurrent question: ' + record['dialog']['dialogTurns'][turn]['query'])


def chunk_source(record, tokenizer, size=350):
    source = transcript(record)
    encoded = tokenizer(source, add_special_tokens=False, return_offsets_mapping=True)
    offsets = encoded['offset_mapping']
    chunks = []
    start = 0
    while start < len(source):
        remaining = [(a, b) for a, b in offsets if b > start]
        end = remaining[min(size, len(remaining)) - 1][1]
        # Unicode boundaries and re-tokenization can alter the nominal slice size.
        while len(tokenizer.encode(source[start:end], add_special_tokens=False)) > size:
            end -= 1
        if end <= start:
            raise ValueError('Tokenizer cannot produce a nonempty bounded chunk')
        chunks.append({'idx': len(chunks), 'start': start, 'end': end,
                       'title': '', 'paragraph_text': source[start:end]})
        start = end
    assert ''.join(c['paragraph_text'] for c in chunks) == source
    return chunks


def lexical_order(q, chunks):
    return bm25_order(q, chunks)


def rrf(*orders, k=60):
    scores = {}
    for order in orders:
        for rank, index in enumerate(order, 1):
            scores[index] = scores.get(index, 0) + 1 / (k + rank)
    return sorted(scores, key=lambda i: (-scores[i], i))


def pack(chunks, ranking, tokenizer, budget):
    """Rank-priority packing; final chunk may be a prefix; display in source order."""
    chosen = []
    def render(xs):
        return '\n'.join(chunks[i]['paragraph_text'][:n] for i, n in sorted(xs))
    def fits(xs):
        return len(tokenizer.encode(render(xs), add_special_tokens=False)) <= budget
    for i in ranking:
        text = chunks[i]['paragraph_text']
        if fits(chosen + [(i, len(text))]):
            chosen.append((i, len(text)))
            continue
        # Largest prefix of this ranked chunk that fits with all selected chunks.
        lo, hi = 0, len(text)
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if fits(chosen + [(i, mid)]):
                lo = mid
            else:
                hi = mid - 1
        if lo:
            chosen.append((i, lo))
        break
    context = render(chosen)
    assert len(tokenizer.encode(context, add_special_tokens=False)) <= budget
    return {'context': context, 'tokens': len(tokenizer.encode(context, add_special_tokens=False)),
            'spans': [[chunks[i]['start'], chunks[i]['start'] + n] for i, n in sorted(chosen)],
            'chunk_ids': [i for i, _ in sorted(chosen)]}


def segment_offsets(record):
    offset, spans = 0, []
    for i, segment in enumerate(record['meeting']['transcriptSegments']):
        prefix = f'[{i}] {segment["speakerName"]}: '
        begin = offset + len(prefix)
        spans.append((begin, begin + len(segment['text'])))
        offset = begin + len(segment['text']) + 1
    return spans


def attribution_issue(record, turn):
    """Missing endpoint semantics are undocumented; mark unusable diagnostics explicitly."""
    attribution = record['dialog']['dialogTurns'][turn].get('responseAttribution')
    if attribution is None:
        return None
    if not isinstance(attribution, dict):
        return 'non_object_attribution'
    ranges = attribution.get('indexRanges', [])
    if not isinstance(ranges, list):
        return 'non_list_ranges'
    count = len(record['meeting']['transcriptSegments'])
    for span in ranges:
        if not isinstance(span, dict) or 'startIndex' not in span or 'endIndex' not in span:
            return 'missing_endpoint'
        if type(span['startIndex']) is not int or type(span['endIndex']) is not int:
            return 'non_integer_endpoint'
        if not 0 <= span['startIndex'] <= span['endIndex'] < count:
            return 'out_of_range_endpoint'
    return None


def support_recall(record, turn, retained):
    """Character-weighted coverage of attributed source text; no semantic claim."""
    if attribution_issue(record, turn):
        return None
    ranges = (record['dialog']['dialogTurns'][turn].get('responseAttribution') or {}).get('indexRanges', [])
    if not ranges:
        return None
    offsets = segment_offsets(record)
    indices = set()
    for r in ranges:
        indices.update(range(r['startIndex'], r['endIndex'] + 1))
    total = covered = complete = 0
    for i in indices:
        a, b = offsets[i]
        length = b - a
        hits = sum(max(0, min(b, y) - max(a, x)) for x, y in retained)
        if hits > length:
            raise ValueError('Overlapping retained intervals')
        total += length
        covered += hits
        complete += hits == length
    return {'character_recall': covered / total if total else None,
            'complete_segment_recall': complete / len(indices),
            'all_segments_complete': complete == len(indices),
            'attributed_segments': len(indices)}


def conditions():
    rows = [('full', None, 0, 0)]
    rows += [(f'rag_r{b}', None, 0, b) for b in BUDGETS]
    for kind in ('ordinary', 'aware'):
        rows += [(f'{kind}_m{b}', kind, b, 0) for b in MEMORY_BUDGETS]
        rows += [(f'{kind}_m{b}_r{2048-b}', kind, b, 2048-b) for b in HYBRID_MEMORY_BUDGETS]
    return rows
