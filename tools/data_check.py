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

# Irregular timestamps over 14 months, with gaps in two columns.
steps = np.random.default_rng(8).integers(1, 400, 200).cumsum()
stamps = pd.Timestamp("2023-11-27 05:00") + pd.to_timedelta(steps * 37, unit="min")
series = pd.DataFrame({
    "when": stamps.strftime("%Y-%m-%d %H:%M:%S"),
    "city": np.random.default_rng(9).choice(["Oslo", "Lima", "Pune"], 200),
    "kind": np.random.default_rng(10).choice(["x", "y"], 200),
    "units": np.random.default_rng(11).integers(1, 50, 200),
    "price": np.random.default_rng(12).normal(10, 3, 200).round(3),
})
series.loc[[0, 3, 4, 50, 199], "price"] = np.nan
series.loc[[2, 60, 199], "city"] = np.nan
# A shuffled order, so that resampling has to sort.
series = series.sample(frac=1, random_state=3).reset_index(drop=True)

more = np.random.default_rng(6)
normal = lambda *shape: more.standard_normal(shape).astype(np.float32)
matrices = {"a": a, "tall": normal(9, 4), "wide": normal(4, 7),
            "low": (normal(7, 3) @ normal(3, 5)).astype(np.float32),
            "general": normal(9, 9), "large": normal(40, 40)}
extra = dict(matrices)
extra.update({f"rhs_{name}": normal(m.shape[0], 2) for name, m in matrices.items()})
# A permutation (all eigenvalues on the unit circle) and a Jordan block.
extra["cycle"] = np.roll(np.eye(7, dtype=np.float32), 1, axis=0)
extra["defective"] = (2 * np.eye(4) + np.eye(4, k=1)).astype(np.float32)
extra["cube"] = normal(4, 5, 6)
extra["digits"] = more.integers(0, 8, 50).astype(np.float32)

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
    series.to_csv(root / "series.csv", index=False)
    save_file({"b": b, "spd": spd, "signal": signal, "odd": odd, **extra}, root / "math.safetensors")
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

# Time series, reshaping and missing values.
sales = pd.read_csv(root / "series.csv", parse_dates=["when"])


def matches(name, file, want, **options):
    got = pd.read_csv(root / file, **options)
    pd.testing.assert_frame_equal(got, want.reset_index(drop=True), check_dtype=False,
                                  check_column_type=False, rtol=1e-9, atol=1e-9)
    print("ok pandas", name)


matches("to_datetime", "out_times.csv", sales, parse_dates=["when"])
functions = ["sum", "mean", "count", "min", "max", "first", "last", "std", "median"]
ordered = sales.sort_values("when").set_index("when")
for i, rule in enumerate(["90min", "7h", "D", "3D", "W", "MS", "QS", "YS"]):
    want = ordered["units"].resample(rule).agg(functions).reset_index()
    matches(f"resample {rule}", f"out_resample{i}.csv", want, parse_dates=["when"])

rolled = pd.DataFrame({f: getattr(sales.price.rolling(5, min_periods=2), f)() for f in functions
                       if f not in ("first", "last")})
window = sales.price.rolling(5, min_periods=2)
rolled.insert(5, "first", window.apply(lambda w: w[~np.isnan(w)][0], raw=True))
rolled.insert(6, "last", window.apply(lambda w: w[~np.isnan(w)][-1], raw=True))
rolled["shift_up"] = sales.units.shift(-3)
rolled["shift_down"] = sales.price.shift(2)
rolled["diff"] = sales.price.diff()
rolled["pct"] = sales.units.pct_change(2)
rolled["weekday"] = sales.when.dt.weekday
rolled["month"] = sales.when.dt.month
rolled["hour"] = sales.when.dt.hour
matches("rolling, shift, diff, pct_change, dt", "out_rolling.csv", rolled)

pivot = lambda **k: sales.pivot_table(**k).reset_index().rename_axis(columns=None)
matches("pivot_table sum", "out_pivot.csv", pivot(index="city", columns="kind", values="units", aggfunc="sum"))
matches("pivot_table mean", "out_pivot_mean.csv",
        pivot(index="kind", columns="city", values="price", aggfunc="mean"))
matches("concat", "out_concat.csv",
        pd.concat([sales.head(5), sales[["price", "city"]].head(4)], ignore_index=True), parse_dates=["when"])
matches("dropna", "out_dropna.csv", sales.dropna(), parse_dates=["when"])
matches("dropna subset", "out_dropna_price.csv", sales.dropna(subset=["price"]), parse_dates=["when"])
matches("fillna", "out_fillna.csv", sales[["price", "city", "units"]].fillna({"price": -1.5, "city": "?"}))
matches("ffill/bfill", "out_fill.csv",
        pd.DataFrame({"price": sales.price.ffill(), "city": sales.city.bfill()}))
matches("describe", "out_describe.csv",
        sales[["units", "price"]].describe().reset_index(names="statistic"))

# Decompositions.
got = load_file(root / "decompositions.safetensors")
double = {name: m.astype(np.float64) for name, m in extra.items()}


def near(label, have, want, tol=1e-4):
    want = np.asarray(want, np.float32)
    assert have.shape == want.shape, f"{label}: {have.shape} != {want.shape}"
    np.testing.assert_allclose(have, want, rtol=tol, atol=tol, err_msg=label)


for name in matrices:
    m = double[name]
    u, s, vt = (got[f"{name}.{k}"].astype(np.float64) for k in ["u", "s", "vt"])
    k = min(m.shape)
    assert u.shape == (m.shape[0], k) and vt.shape == (k, m.shape[1])
    near(f"{name} singular values", got[f"{name}.s"], np.linalg.svd(m, compute_uv=False))
    near(f"{name} u s vt", ((u * s) @ vt).astype(np.float32), m)
    near(f"{name} u'u", (u.T @ u).astype(np.float32), np.eye(k))
    near(f"{name} vv'", (vt @ vt.T).astype(np.float32), np.eye(k))
    q, r = np.linalg.qr(m)
    if name != "low":  # not unique when rank deficient
        near(f"{name} q", got[f"{name}.q"], q)
        near(f"{name} r", got[f"{name}.r"], r)
    near(f"{name} qr", (got[f"{name}.q"].astype(np.float64) @ got[f"{name}.r"]).astype(np.float32), m)
    # NumPy's cut-off for float32 input is the one Heme uses.
    eps = np.finfo(np.float32).eps * max(m.shape)
    near(f"{name} pinv", got[f"{name}.pinv"], np.linalg.pinv(m, rcond=eps), 1e-3)
    x, residuals, rank, _ = np.linalg.lstsq(m, double[f"rhs_{name}"], rcond=eps)
    near(f"{name} lstsq", got[f"{name}.x"], x, 1e-3)
    near(f"{name} residuals", got[f"{name}.residuals"], residuals, 1e-3)
    assert got[f"{name}.rank"] == rank, name
    near(f"{name} norms", got[f"{name}.norms"], [np.linalg.norm(m, o) for o in ["fro", 1, 2, np.inf, "nuc"]])
    print(f"ok numpy svd, qr, pinv, lstsq, norm: {name} {m.shape} rank {rank}")

for name in ["general", "large", "a", "cycle", "defective"]:
    want = list(np.linalg.eigvals(double[name]))
    have = got[f"{name}.re"] + 1j * got[f"{name}.im"]
    assert len(have) == len(want)
    for value in have:  # match as multisets: the order of near-equal parts is arbitrary
        nearest = min(range(len(want)), key=lambda i: abs(want[i] - value))
        assert abs(want.pop(nearest) - value) < 1e-3, f"{name}: eigenvalue {value}"
    print("ok numpy eigvals", name)

got = load_file(root / "statistics.safetensors")
cube = extra["cube"]
near("whole", got["whole"], [cube.min(), cube.max(), cube.astype(np.float64).prod(), cube.var(),
                             cube.std(ddof=1), np.median(cube)])
reductions = [np.min, np.max, np.prod, np.median, np.var, lambda x, axis: np.std(x, axis=axis, ddof=1)]
for axis in range(3):
    for i, f in enumerate(reductions):
        near(f"reduce {axis} {i}", got[f"reduce{axis}.{i}"], f(cube.astype(np.float64), axis=axis))
    near("cumsum", got[f"cumsum{axis}"], cube.astype(np.float64).cumsum(axis))
    near("cumprod", got[f"cumprod{axis}"], cube.astype(np.float64).cumprod(axis))
    near("diff", got[f"diff{axis}"], np.diff(cube, axis=axis))
near("clip", got["clip"], np.clip(cube, -0.5, 0.75))
near("argmin", got["argmin"], cube.argmin(-1).ravel())
near("argsort", got["argsort"], np.argsort(extra["digits"], kind="stable"))
values, counts = np.unique(extra["digits"], return_counts=True)
near("unique", got["unique"], values)
near("counts", got["counts"], counts)
counts, edges = np.histogram(cube.astype(np.float64), 9)
near("histogram", got["histogram"], counts)
near("edges", got["edges"], edges)
near("cov", got["cov"], np.cov(double["tall"].T))
near("corrcoef", got["corrcoef"], np.corrcoef(double["tall"].T))
print("ok numpy reductions and statistics")
