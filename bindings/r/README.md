# Heme for R

Tested in the `bindings` CI workflow on Linux. The release tarball is also
installed and smoke-tested on Windows and macOS.

The release tarball `heme_X.Y.Z.tar.gz` carries the libraries: see
[installing](../../docs/bindings.md#install-a-released-package). From a
checkout, build the library first, then:

```sh
R CMD INSTALL bindings/r/heme    # needs a C compiler (Rtools on Windows)
export HEME_LIB=$PWD/build/libheme_c.so
```

```r
library(heme)
m <- heme_model("path/to/model")
heme_generate(m, "The ", max_tokens = 20, temperature = 0.8, top_k = 40)
heme_close(m)
```
