"""Show how the OLMo-2 tokenizer splits example sentences: whole tokens vs. characters split into UTF-8 byte pieces.

Writes an HTML snippet for the slides (results/tables/tokenization_examples.html). Each box is one token,
except an orange box, which is one or more characters split across several byte-fragment tokens (the
subscript is the token count).
Also writes tokenization_shared_fragments.md with isolated Telugu characters, their UTF-8 bytes,
and token IDs, to show which byte fragment is shared across different characters.
"""
from transformers import AutoTokenizer

from lrm.config import TABLES
from lrm.model import MODELS

EXAMPLES = [  # (language, sentence, English gloss)
    ("en", "Tokyo is the capital of Japan.", "English baseline."),
    ("ja", "東京は日本の首都である。", "Tokyo is the capital of Japan."),
    ("ja", "私は猫が好きです。", "I like cats."),
    ("zh", "北京是中国的首都。", "Beijing is the capital of China."),
    ("zh", "我喜欢猫。", "I like cats."),
    ("ko", "서울은 대한민국의 수도다.", "Seoul is the capital of South Korea."),
    ("ko", "나는 고양이를 좋아한다.", "I like cats."),
    ("km", "ភ្នំពេញជារាជធានីនៃកម្ពុជា។", "Phnom Penh is the capital of Cambodia."),
    ("te", "హైదరాబాద్ తెలంగాణ రాజధాని.", "Hyderabad is the capital of Telangana."),
]

tok = AutoTokenizer.from_pretrained(MODELS["olmo2-1b"])


def groups(text):
    """Yield (text, n_tokens): a whole token, or the shortest run of fragment tokens that decodes cleanly."""
    pending = []
    for i in tok(text, add_special_tokens=False)["input_ids"]:
        pending.append(i)
        piece = tok.decode(pending)
        if "�" not in piece:
            yield piece, len(pending)
            pending = []


lines = []
for lang, text, gloss in EXAMPLES:
    boxes, n = [], 0
    for piece, k in groups(text):
        n += k
        piece = piece.replace(" ", "␣")
        boxes.append(f'<span class="tk">{piece}</span>' if k == 1 else f'<span class="tk fr">{piece}<sub>{k}</sub></span>')
    lines.append(f'<div class="ex"><b>{lang}</b> {"".join(boxes)} <span class="gl">{len(text)} chars → {n} tokens · {gloss}</span></div>')

(TABLES / "tokenization_examples.html").write_text("\n".join(lines) + "\n")
print("\n".join(lines))

fragments = ["| Character | UTF-8 bytes | Token IDs |",
             "| --- | --- | --- |"]
for char in ["క", "గ", "త", "న"]:
    ids = tok(char, add_special_tokens=False)["input_ids"]
    fragments.append(f"| {char} | `{char.encode('utf-8').hex(' ')}` | `{ids}` |")
(TABLES / "tokenization_shared_fragments.md").write_text("\n".join(fragments) + "\n")
