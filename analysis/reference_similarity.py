"""The benchmark character F2 and word F1 formulas."""
import re
import unicodedata
from collections import Counter
from statistics import mean
MARKUP = re.compile(r"</?[a-zA-Z][^<>]*>|\[/?[a-z]+\]|\{\d+\}")
WORD = re.compile(r"[^\W_]+", re.UNICODE)

def normalized(text):
    return WORD.findall(MARKUP.sub(' ', unicodedata.normalize('NFKC', text)).casefold())

def profile(text):
    words = normalized(text)
    chars = ''.join(words)
    return Counter(words), [Counter(chars[i:i+n] for i in range(len(chars)-n+1)) for n in range(1, 7)]

def similarity(reference, translation):
    ref_words, ref_chars = reference
    words, chars = profile(translation)
    total_words = words.total() + ref_words.total()
    word_f1 = 200 * (words & ref_words).total() / total_words if total_words else 0
    precision, recall = [], []
    for expected, actual in zip(ref_chars, chars, strict=True):
        if not expected or not actual:
            continue
        shared = (expected & actual).total()
        precision.append(shared / actual.total())
        recall.append(shared / expected.total())
    p, r = (mean(precision), mean(recall)) if precision else (0, 0)
    char_f2 = 500 * p * r / (4 * p + r) if p and r else 0
    return round(char_f2, 3), round(word_f1, 3)
