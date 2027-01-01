# Heme for Python

A `ctypes` binding to [Heme](https://github.com/useCallback/heme) with no
dependencies. Release wheels contain the native library; see
[installing](https://github.com/useCallback/heme/blob/main/docs/bindings.md#install-a-released-package) for the wheel URLs and CPU and
system requirements.

From a checkout instead, build the library, then
`export PYTHONPATH=$PWD/bindings/python`.

```python
import heme

with heme.Model("path/to/model") as m:
    print(m.generate("The ", max_tokens=20, temperature=0.8, top_k=40))
```

Failures raise `heme.HemeError`. Test:
`python bindings/python/tests/test_heme.py <model dir>`.
