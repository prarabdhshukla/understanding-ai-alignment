"""Shared QA scoring helpers; importing these does not load Torch or a model."""
import re
import string
from collections import Counter


def normalize(text):
    text = text.lower().translate(str.maketrans('', '', string.punctuation))
    return ' '.join(re.sub(r'\b(a|an|the)\b', ' ', text).split())


def answer_metrics(prediction, references):
    prediction = normalize(prediction)
    references = [normalize(reference) for reference in references]
    return {'correct': any(reference and reference in prediction for reference in references),
            'normalized_exact_match': any(reference and reference == prediction for reference in references)}


def token_f1(prediction, reference):
    """SQuAD-style bag-of-words F1; repeated tokens use multiset overlap."""
    predicted, expected = normalize(prediction).split(), normalize(reference).split()
    overlap = sum((Counter(predicted) & Counter(expected)).values())
    if not overlap:
        return 0.0
    precision, recall = overlap/len(predicted), overlap/len(expected)
    return 2*precision*recall/(precision+recall)


def answer_f1(prediction, references):
    return max((token_f1(prediction, reference) for reference in references), default=0.0)


def first_word(text):
    # Preserve articles and numeric values; unlike answer normalization, this
    # must not skip the first word just because it is "the".
    match = re.search(r"\w+(?:['’\-]\w+)*", text, flags=re.UNICODE)
    return match.group().casefold() if match else ''


def reference_first_token_ids(question, references, tokenizer, prompt_format='plain', system_prompt=''):
    ids = []
    if prompt_format == 'chat':
        messages = ([{'role': 'system', 'content': system_prompt}] if system_prompt else [])
        messages += [{'role': 'user', 'content': question}]
        prefix = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
    for reference in references:
        if prompt_format == 'chat':
            full = tokenizer.apply_chat_template(messages+[{'role': 'assistant', 'content': reference}],
                                                tokenize=True, add_generation_prompt=False)
            if full[:len(prefix)] != prefix or len(full) <= len(prefix):
                raise ValueError('Chat template has an unstable or empty assistant completion.')
            ids.append(full[len(prefix)])
        else:
            completion = tokenizer(' '+reference, add_special_tokens=False)['input_ids']
            ids.append(completion[0] if completion else tokenizer.eos_token_id)
    return ids
