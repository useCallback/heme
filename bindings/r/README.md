# Heme for R

**Untested.** R was not available when this was written: the package has never
been installed or run. The C glue was only syntax-checked against stand-in R
headers. The `bindings` CI workflow would test it, but has not run yet.

Build the library first (see [docs/bindings.md](../../docs/bindings.md)), then:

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
