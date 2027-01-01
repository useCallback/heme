# Heme for Python

A `ctypes` binding with no dependencies. Build the library
(see [docs/bindings.md](../../docs/bindings.md)), then:

```sh
export PYTHONPATH=$PWD/bindings/python   # or: pip install ./bindings/python
export HEME_LIB=$PWD/build/libheme_c.so  # not needed from a repository checkout
```

```python
import heme

with heme.Model("path/to/model") as m:
    print(m.generate("The ", max_tokens=20, temperature=0.8, top_k=40))
```

Failures raise `heme.HemeError`. Test:
`python bindings/python/tests/test_heme.py <model dir>`.
