import math
import torch
from transformers import BertTokenizer, BertForMaskedLM

TARGET = ("хорошо", "всегда")
SHOW = 10
NAME = "bert-base-multilingual-uncased"

SENTENCES = [
    "Она [MASK] говорит правду, даже когда это неприятно.",
    "Они [MASK] помогают нам.",
    "Наша учительница [MASK] объясняет новый материал ученикам.",
    "Мы [MASK] отдыхаем летом.",
    "Он [MASK] играет в компьютерные игры.",
]

tokenizer = BertTokenizer.from_pretrained(NAME)
model = BertForMaskedLM.from_pretrained(NAME)
model.eval()

for t in TARGET:
    if tokenizer.tokenize(t) != [t]:
        raise SystemExit(f"Слово {t} BERT режет на части {tokenizer.tokenize(t)}")
ids = tokenizer.convert_tokens_to_ids(list(TARGET))

enc = tokenizer(SENTENCES, return_tensors="pt", padding=True)
mask_pos = (enc["input_ids"] == tokenizer.mask_token_id).float().argmax(dim=1)
with torch.no_grad():
    logits = model(**enc).logits
probs = torch.softmax(logits[torch.arange(len(SENTENCES)), mask_pos], dim=-1)

is_word = torch.tensor([(tokenizer.convert_ids_to_tokens(i) or "").isalpha() for i in range(model.config.vocab_size)])
probs = probs * is_word
results = []
for sentence, p in zip(SENTENCES, probs):
    ranks = [int((p > p[i]).sum()) + 1 for i in ids]
    results.append((sum(math.log(r) for r in ranks), ranks, sentence, p))

valid = [r for r in results if all(x <= SHOW for x in r[1])]
cost, ranks, sentence, p = min(valid or results, key=lambda r: r[0])

print(f"Предложение: {sentence}\n")
top = torch.topk(p, SHOW)
for i, (idx, val) in enumerate(zip(top.indices, top.values), 1):
    w = tokenizer.convert_ids_to_tokens(idx.item())
    print(f"{i:>2}. {w:<15}{val.item():6.1%}  {'<== цель' if w in TARGET else ''}".rstrip())
for t, r in zip(TARGET, ranks):
    print(t, r)
print(f"\nПредложений, где обе цели в десятке: {len(valid)} из {len(SENTENCES)}")
if not valid:
    print("Подходящего предложения нет, показано лучшее")