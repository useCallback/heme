"""`make`: write inputs for `heme data`. `verify`: compare Heme's results with
Hugging Face tokenizers/transformers, pandas and NumPy."""

import io
import json
import pathlib
import sys

import numpy as np
import pandas as pd
from safetensors.numpy import load_file, save_file
from tokenizers import Tokenizer, models, pre_tokenizers, trainers, decoders
from transformers import PreTrainedTokenizerFast

root = pathlib.Path(__file__).resolve().parent.parent / "build" / "data"
root.mkdir(parents=True, exist_ok=True)

CORPUS = ("The quick brown fox jumps over the lazy dog. We're training tokenizers, aren't we?\n"
          "They'll see 12345 numbers, costs of $99.50, and   irregular    spacing.\t\tTabs too. "
          "Unicode: café naïve façade, Ελληνικά, 中文分词, русский язык, emoji 🚀🔥 and مرحبا.\n\n"
          "I'd've thought you've known it's fine; isn't it?  Trailing spaces   ") * 3
SAMPLES = ["Hello world", " leading space", "trailing   ", "it's we'll they've I'd I'm you're can't",
           "a  b   c\n\nd\t e", "price: $1,234.56!!!", "naïve café 中文 🚀", "", "   ", "x", CORPUS]

left = pd.DataFrame({
    "city": ["Oslo", "Lima", "Oslo", "Pune", "Lima", "Oslo", "Cairo"],
    "units": [3, 10, 4, 7, 1, 9, 5],
    "price": [2.5, 1.25, np.nan, 4.0, 3.5, 2.0, 6.0],
    "note": ["a", 'has "quotes"', "has, comma", "", "e", "f", "g"],
})
right = pd.DataFrame({"city": ["Oslo", "Lima", "Pune", "Kyiv"], "country": ["NO", "PE", "IN", "UA"],
                      "units": [100, 200, 300, 400]})

rng = np.random.default_rng(5)
a = rng.standard_normal((6, 6)).astype(np.float32)
b = rng.standard_normal((6, 3)).astype(np.float32)
spd = (a @ a.T + 6 * np.eye(6)).astype(np.float32)
signal = rng.standard_normal(64).astype(np.float32)
odd = rng.standard_normal(12).astype(np.float32)

if sys.argv[1] == "make":
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=600, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
                                  show_progress=False)
    tokenizer.train_from_iterator([CORPUS], trainer)
    tokenizer.save(str(root / "tokenizer.json"))
    (root / "samples.json").write_text(json.dumps(SAMPLES), encoding="utf-8")
    (root / "corpus.txt").write_text(CORPUS, encoding="utf-8", newline="")
    left.to_csv(root / "left.csv", index=False)
    right.to_csv(root / "right.csv", index=False)
    save_file({"a": a, "b": b, "spd": spd, "signal": signal, "odd": odd}, root / "math.safetensors")
    print("wrote", root)
    sys.exit()

# Tokenizer: same ids from the same file, and Heme's trained one loads in transformers.
result = json.loads((root / "tokens.json").read_text(encoding="utf-8"))
reference = Tokenizer.from_file(str(root / "tokenizer.json"))
for text, ids, back in zip(SAMPLES, result["ids"], result["decoded"]):
    want = reference.encode(text).ids
    assert ids == want, f"encode {text[:40]!r}: {ids[:20]} != {want[:20]}"
    assert back == text, f"decode {text[:40]!r}: {back[:40]!r}"
print(f"ok tokenizer: {len(SAMPLES)} texts encode identically and round-trip")
trained = PreTrainedTokenizerFast(tokenizer_file=str(root / "trained.json"))
for text, ids in zip(SAMPLES, result["trained_ids"]):
    want = trained(text)["input_ids"]
    assert ids == want, f"trained {text[:40]!r}: {ids[:20]} != {want[:20]}"
    assert trained.decode(ids, clean_up_tokenization_spaces=False) == text
print(f"ok tokenizer trained by Heme ({len(trained)} tokens) loads in transformers and agrees")


def same(name, got, want):
    pd.testing.assert_frame_equal(got.reset_index(drop=True), want.reset_index(drop=True),
                                  check_dtype=True)
    print("ok pandas", name)


read = lambda name: pd.read_csv(root / name)
base = pd.read_csv(root / "left.csv")
other = pd.read_csv(root / "right.csv")
same("read_csv/to_csv", read("out_copy.csv"), base)
same("filter", read("out_filter.csv"), base[base.units > 4])
same("sort_values descending", read("out_sort.csv"), base.sort_values("price", ascending=False, kind="stable"))
grouped = base.groupby("city", as_index=False).agg(
    units=("units", "sum"), price=("price", "mean"), note=("note", "count"))
same("groupby", read("out_group.csv"), grouped)
same("inner merge", read("out_inner.csv"), base.merge(other, on="city", how="inner"))
same("left merge", read("out_left.csv"), base.merge(other, on="city", how="left"))

got = load_file(root / "results.safetensors")
close = lambda name, want, tol=1e-4: (
    np.testing.assert_allclose(got[name], np.asarray(want, np.float32), rtol=tol, atol=tol),
    print("ok numpy", name))
w, v = np.linalg.eigh(spd.astype(np.float64))
close("solve", np.linalg.solve(a.astype(np.float64), b))
close("inv", np.linalg.inv(a.astype(np.float64)))
close("det", [np.linalg.det(a.astype(np.float64))])
close("cholesky", np.linalg.cholesky(spd.astype(np.float64)))
close("eigenvalues", w)
np.testing.assert_allclose(np.abs(got["eigenvectors"]), np.abs(v).astype(np.float32), atol=1e-4)
print("ok numpy eigenvectors")
for name, x in [("fft", signal), ("fft_odd", odd)]:
    f = np.fft.fft(x.astype(np.float64))
    close(name, np.stack([f.real, f.imag]))
close("quantile", [np.quantile(signal, 0.3)])
close("variance", [np.var(signal, ddof=1)])
