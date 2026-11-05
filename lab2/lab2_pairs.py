import os
import urllib.request
from itertools import product
from gensim.models import KeyedVectors

TARGET = ("шишка", "футболка")
N = 30
URL = "https://marigostra.ru/static/nlp/cbow.txt"

base_dir = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
path = os.path.join(base_dir, "cbow.txt")
if not os.path.exists(path):
    print("Скачивание cbow.txt")
    urllib.request.urlretrieve(URL, path)

model = KeyedVectors.load_word2vec_format(path, binary=False)
A, B = (t + "_NOUN" for t in TARGET)
missing = [w for w in (A, B) if w not in model.key_to_index]
if missing:
    raise SystemExit(f"Нет в словаре: {missing}")

def nouns(words, neg=(), n=10):
    return [w for w, _ in model.most_similar(words, list(neg), topn=1000) if w.endswith("_NOUN")][:n]

def show(words):
    for i, w in enumerate(words, 1):
        print(f"{i:>2}. {w[:-5]:<15}{'<== цель' if w in (A, B) else ''}".rstrip())

for x, y in product(nouns(A, n=N), nouns(B, n=N)):
    top = nouns([x, y])
    if A in top and B in top:
        print(f"\n{x[:-5]} + {y[:-5]}:")
        show(top)
        for w in (A, B):
            print(w[:-5], top.index(w) + 1)
        break
else:
    print("Ничего не найдено, увеличьте N")