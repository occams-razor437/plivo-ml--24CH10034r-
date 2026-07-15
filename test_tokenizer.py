import tokenizer as tokenizer_mod
import time

print("Loading tokenizer...")
tok = tokenizer_mod.load()
print(f"Vocab size: {tok.vocab_size}")

print("\nTesting round-trip on some sample texts...")
samples = [
    "Hello world!",
    "This is a test of the BPE tokenizer.",
    "उन्होंने आगे कहा, 'यह सम्मेलन क्षेत्र का निर्माण करने के लिए किया गया एक प्रयास है।'",
    "English and हिन्दी mixed text to test.",
]

for s in samples:
    encoded = tok.encode(s)
    decoded = tok.decode(encoded)
    assert decoded == s, f"Mismatch: {repr(s)} vs {repr(decoded)}"
    print(f"Original: {s}")
    print(f"Tokens: {encoded}")
    print(f"Decoded: {decoded}")
    print("-" * 40)

print("\nTesting round-trip on train_corpus.txt (full)...")
text = open("../data/train_corpus.txt", encoding="utf-8").read()

t0 = time.time()
encoded = tok.encode(text)
t1 = time.time()
print(f"Encoded {len(text):,} characters in {t1 - t0:.2f} seconds.")
print(f"Original length: {len(text.encode('utf-8')):,} bytes")
print(f"Tokenized length: {len(encoded):,} tokens")
print(f"Compression ratio: {len(text.encode('utf-8')) / len(encoded):.2f}x")

t0 = time.time()
decoded = tok.decode(encoded)
t1 = time.time()
print(f"Decoded in {t1 - t0:.2f} seconds.")

assert decoded == text, "Corpus round-trip mismatch!"
print("\nAll tokenizer tests passed successfully!")
