# Needs HEME_LIB and HEME_MODEL (a directory made by `heme train`).
library(heme)
model_dir <- Sys.getenv("HEME_MODEL")
if (!nzchar(model_dir)) {
  message("HEME_MODEL is not set; skipping")
} else {
  m <- heme_model(model_dir)
  ids <- heme_encode(m, "the model")
  stopifnot(heme_decode(m, ids) == "the model")
  stopifnot(length(heme_logits(m, ids)) == heme_model_info(m)[["vocab"]])
  greedy <- heme_generate(m, "The ", 8)
  s <- heme_session(m, heme_encode(m, "The "))
  stopifnot(heme_decode(m, heme_session_generate(s, 8)) == greedy)
  stopifnot(inherits(try(heme_model("no/such/dir"), silent = TRUE), "try-error"))

  file <- tempfile(fileext = ".safetensors")
  value <- matrix(c(1, 2, 3, 4, 5, 6), 2)
  heme_write_tensors(list(a = value), file)
  stopifnot(identical(heme_read_tensors(file)$a, value))
  heme_close(m)
  stopifnot(inherits(try(heme_encode(m, "x"), silent = TRUE), "try-error"))
  cat("ok\n")
}
