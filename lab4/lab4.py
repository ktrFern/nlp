import re
import torch
import pymorphy3
from transformers import GPT2LMHeadModel, GPT2Tokenizer
from transformers.utils import logging as hf_logging

hf_logging.set_verbosity_error()
hf_logging.disable_progress_bar()

TARGET = ("столбов", "силой")
NAME = "sberbank-ai/rugpt3large_based_on_gpt2"
PROMPT = ("Волна ударила о скалу с яростью и грохотом. Ураган налетел на посёлок внезапно и валил десятки телеграфных")

SEED = 10
MAX_LENGTH = 120
TOP_K = 50
TOP_P = 0.95
TEMPERATURE = 0.9
REPETITION_PENALTY = 1.2
NO_REPEAT_NGRAM_SIZE = 3

morph = pymorphy3.MorphAnalyzer()
target_lemmas = [{p.normal_form for p in morph.parse(t)} for t in TARGET]

def prompt_ok(prompt):
    for w in re.findall(r"\w+", prompt.lower()):
        lemmas = {p.normal_form for p in morph.parse(w)}
        if any(lemmas & tl for tl in target_lemmas):
            return False
    return True

def has_pair(text):
    words = re.findall(r"\w+", text.lower())
    return any(w == TARGET[0] and TARGET[1] in words[i + 1:]
               for i, w in enumerate(words))

tok = GPT2Tokenizer.from_pretrained(NAME)
model = GPT2LMHeadModel.from_pretrained(NAME)
model.eval()
if torch.cuda.is_available():
    model.to("cuda")

def generate(text, seed=SEED):
    torch.manual_seed(seed)
    ids = tok.encode(text, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(
            ids, max_length=MAX_LENGTH, do_sample=True,
            top_k=TOP_K, top_p=TOP_P, temperature=TEMPERATURE,
            repetition_penalty=REPETITION_PENALTY,
            no_repeat_ngram_size=NO_REPEAT_NGRAM_SIZE,
            pad_token_id=tok.eos_token_id,
        )
    return tok.decode(out[0])

if not prompt_ok(PROMPT):
    raise ValueError("Промпт содержит искомое слово")

text = generate(PROMPT)
found = has_pair(text)

print("Промпт:", PROMPT)
print("\nСгенерированный текст:", text)
print("\nПара " + TARGET[0] + " и " + TARGET[1] + " найдены: " + str(found))