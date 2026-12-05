"""Simple tokenizer implementation for consistent text encoding across models."""

import html
from functools import lru_cache
from typing import Union, List
import torch

try:
    import ftfy
except ImportError:
    ftfy = None

try:
    import regex as re
except ImportError:
    import re

_tokenizer = None


def _get_default_tokenizer():
    global _tokenizer
    if _tokenizer is None:
        try:
            import open_clip
            _tokenizer = open_clip.get_tokenizer('ViT-B-16')
        except Exception:
            class MinimalTokenizer:
                def __init__(self):
                    self.encoder = {
                        "<start_of_text>": 49406,
                        "<end_of_text>": 49407,
                    }

                def encode(self, text: str) -> List[int]:
                    return [min(ord(char), 49000) for char in text]

            _tokenizer = MinimalTokenizer()

    return _tokenizer


def tokenize(texts: Union[str, List[str]], context_length: int = 77) -> torch.LongTensor:
    global _tokenizer
    if _tokenizer is None:
        _tokenizer = _get_default_tokenizer()

    if isinstance(texts, str):
        texts = [texts]

    sot_token = _tokenizer.encoder["<start_of_text>"]
    eot_token = _tokenizer.encoder["<end_of_text>"]
    all_tokens = [[sot_token] + _tokenizer.encode(text) + [eot_token] for text in texts]
    result = torch.zeros(len(all_tokens), context_length, dtype=torch.long)

    for i, tokens in enumerate(all_tokens):
        if len(tokens) > context_length:
            tokens = tokens[:context_length]
        result[i, :len(tokens)] = torch.tensor(tokens)

    return result


@lru_cache()
def bytes_to_unicode():
    bs = list(range(ord("!"), ord("~")+1)) + list(range(ord("¡"), ord("¬")+1)) + list(range(ord("®"), ord("ÿ")+1))
    cs = bs[:]
    n = 0
    for b in range(2**8):
        if b not in bs:
            bs.append(b)
            cs.append(2**8+n)
            n += 1
    cs = [chr(n) for n in cs]
    return dict(zip(bs, cs))


def basic_clean(text):
    if ftfy is not None:
        text = ftfy.fix_text(text)
    text = html.unescape(html.unescape(text))
    return text.strip()


def whitespace_clean(text):
    text = re.sub(r'\s+', ' ', text)
    text = text.strip()
    return text


class SimpleTokenizer:
    def __init__(self, context_length: int = 77):
        self.context_length = context_length

        global _tokenizer
        if _tokenizer is None:
            _tokenizer = _get_default_tokenizer()

        self.sot_token = _tokenizer.encoder.get("<start_of_text>", 49406)
        self.eot_token = _tokenizer.encoder.get("<end_of_text>", 49407)
        self.encoder = _tokenizer.encoder

    def tokenize(self, texts: Union[str, List[str]], context_length: int = None) -> torch.LongTensor:
        if context_length is None:
            context_length = self.context_length

        if isinstance(texts, str):
            texts = [texts]

        texts = [whitespace_clean(basic_clean(text)) for text in texts]

        return tokenize(texts, context_length)

    def encode(self, text: Union[str, List[str]]) -> torch.LongTensor:
        return self.tokenize(text)

    def __call__(self, texts: Union[str, List[str]], context_length: int = None) -> torch.LongTensor:
        return self.tokenize(texts, context_length)

    def decode(self, tokens: torch.LongTensor) -> List[str]:
        if tokens.dim() == 1:
            tokens = tokens.unsqueeze(0)

        texts = []
        for token_seq in tokens:
            chars = []
            for token in token_seq:
                if token == 0:
                    continue
                elif token == self.eot_token:
                    break
                elif token == self.sot_token:
                    continue
                else:
                    if token < 256:
                        chars.append(chr(int(token)))
            texts.append(''.join(chars))

        return texts


def get_simple_tokenizer(context_length: int = 77) -> SimpleTokenizer:
    return SimpleTokenizer(context_length=context_length)