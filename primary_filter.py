import re
from collections import Counter

def rank(sentences, prompt):
    kws = keywords(prompt)
    scored = []
    for i,s in enumerate(sentences):
        text = s.lower()
        score = sum(text.count(k) for k in kws)
        scored.append((score,i,s))
    scored.sort(key=lambda x:(-x[0],x[1]))
    return [s for _,_,s in scored]

_STOP = {"the","a","an","and","or","of","to","in","on","for","with","at","by","from","is","are","was","were","be","been","that","this","these","those","it","its","into","about","how","why","what","when","where","which","who","whom","do","does","did"}

def keywords(prompt, top_k=5):
    words = re.findall(r"\b\w+\b", prompt.lower())
    words = [w for w in words if w not in _STOP]
    freq = Counter(words)
    return [w for w,_ in freq.most_common(top_k)]