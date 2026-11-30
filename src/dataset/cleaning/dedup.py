import hashlib
from typing import Set


''' 
hash_exact(text: str) -> str | None:
    - точная дедупликация по хешу текста
    - на входе текст документа
    - на выходе его хеш
'''
def hash_exact(text: str) -> str | None:
    if not text or not text.strip():
        return None
    return hashlib.sha256(text.encode("utf-8")).hexdigest()

# Класс дедупликатора точного
class ExactDeduplicator:
    def __init__(self):
        self.seen_hashes: set[str] = set()
        self.seen_hashes = set()
        self.dropped = 0

    # Принимает хеш. Возвращает True, если дубликат.
    def is_duplicate(self, text_hash: str) -> bool:
        if text_hash in self.seen_hashes:
            self.dropped += 1 
            return True
        self.seen_hashes.add(text_hash)
        return False


''' 
hash_ngrams(text: str, n: int = 5) -> list[str] | None:
    - дедупликация по н граммам (n-gram), развивает текст на n-gram и хеширует каждую n-gram отдельно
    - на входе текст и количество н грамм
    - на выходе список хешей н грамм
'''
def hash_ngrams(text: str, n: int = 5) -> set[str] | None:
    if not text or not text.strip():
        return None
    words = text.split()
    if len(words) < n:
        return None
    ngrams = [" ".join(words[i:i+n]) for i in range(len(words)-n+1)]
    return {hashlib.sha256(ng.encode("utf-8")).hexdigest() for ng in ngrams}

# Класс дедупликатора по хешам
class FuzzyDeduplicator:
    def __init__(self, threshold: float = 0.8):
        self.seen_ngrams: Set[str] = set()
        self.threshold = threshold
        self.dropped = 0

    def is_duplicate(self, text: str) -> bool:
        ngrams = hash_ngrams(text)
        if not ngrams:
            return False  # слишком короткий текст, не дубликат
            
        # Считаем, сколько н-грамм уже встречались
        overlap = len(ngrams.intersection(self.seen_ngrams))
        ratio = overlap / len(ngrams)
        
        if ratio >= self.threshold:
            self.dropped += 1
            return True
            
        # Добавляем новые н-граммы в глобальный пул
        self.seen_ngrams.update(ngrams)
        return False