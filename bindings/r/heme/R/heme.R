# R binding over the C ABI in capi/. src/heme_r.c loads the shared library at
# run time, so installing the package needs no Heme build.

.library_name <- function() {
  if (.Platform$OS.type == "windows") "heme_c.dll"
  else if (Sys.info()[["sysname"]] == "Darwin") "libheme_c.dylib"
  else "libheme_c.so"
}

# The library shipped in a release tarball, or "" in a source checkout.
.bundled_library <- function() {
  os <- if (.Platform$OS.type == "windows") "windows" else tolower(Sys.info()[["sysname"]])
  cpu <- R.version$arch
  if (cpu == "aarch64" && os == "darwin") cpu <- "arm64"
  system.file("lib", paste0(os, "-", cpu), .library_name(), package = "heme")
}

.default_library <- function() {
  path <- Sys.getenv("HEME_LIB")
  if (nzchar(path)) return(path)
  path <- .bundled_library()
  if (nzchar(path)) path else .library_name()
}

heme_load_library <- function(path = .default_library()) {
  invisible(.Call(C_load, path.expand(path)))
}

.ready <- function() if (!.Call(C_loaded)) heme_load_library()

.utf8 <- function(x) {
  stopifnot(is.character(x), length(x) == 1, !is.na(x))
  charToRaw(enc2utf8(x))
}

.path <- function(x) .utf8(path.expand(x))

.string <- function(bytes) {
  out <- rawToChar(bytes)
  Encoding(out) <- "UTF-8"
  out
}

.sampling <- function(temperature, top_k, top_p, min_p, repetition_penalty) {
  as.double(c(temperature, top_p, min_p, repetition_penalty, top_k))
}

heme_model <- function(path, int8 = FALSE) {
  .ready()
  .Call(C_model_load, .path(path), isTRUE(int8))
}

heme_model_info <- function(model) {
  stats::setNames(.Call(C_model_info, model), c("vocab", "context", "width", "layers"))
}

heme_tokenizer <- function(path) {
  .ready()
  .Call(C_tokenizer_load, .path(path))
}

# `x` is a model or a tokenizer. Token ids count from 0, as in the model files.
heme_encode <- function(x, text, add_special = TRUE) {
  .Call(C_encode, x, .utf8(text), isTRUE(add_special))
}

heme_decode <- function(x, ids, skip_special = TRUE) {
  .string(.Call(C_decode, x, as.double(ids), isTRUE(skip_special)))
}

# messages: a list of list(role = , content = ).
heme_chat_prompt <- function(model, messages, add_generation_prompt = TRUE) {
  json <- as.character(jsonlite::toJSON(messages, auto_unbox = TRUE))
  .string(.Call(C_chat_render, model, .utf8(json), isTRUE(add_generation_prompt)))
}

# A vector of vocabulary size, or a (vocab x tokens) matrix with all_positions.
heme_logits <- function(model, ids, all_positions = FALSE) {
  out <- .Call(C_logits, model, as.double(ids), isTRUE(all_positions))
  if (all_positions) matrix(out, ncol = length(ids)) else out
}

heme_generate <- function(model, prompt, max_tokens = 100, temperature = 0, top_k = 0, top_p = 1,
                          min_p = 0, repetition_penalty = 1, seed = 0) {
  options <- .sampling(temperature, top_k, top_p, min_p, repetition_penalty)
  .string(.Call(C_generate_text, model, .utf8(prompt), as.double(max_tokens), options, as.double(seed)))
}

heme_session <- function(model, ids, seed = 0) .Call(C_session_new, model, as.double(ids), as.double(seed))

# Returns the new ids; attribute "stopped" says whether a stop token ended them.
heme_session_generate <- function(session, max_tokens, temperature = 0, top_k = 0, top_p = 1, min_p = 0,
                                  repetition_penalty = 1, speculate = FALSE) {
  options <- .sampling(temperature, top_k, top_p, min_p, repetition_penalty)
  .Call(C_session_generate, session, as.double(max_tokens), options, isTRUE(speculate))
}

heme_embedder <- function(path) {
  .ready()
  .Call(C_embedder_load, .path(path))
}

heme_embed <- function(embedder, text, pooling = c("mean", "first", "pooler")) {
  pooling <- match.arg(pooling)
  .Call(C_embed, embedder, .utf8(text), match(pooling, c("mean", "first", "pooler")) - 1L)
}

# A named list of vectors or arrays. Heme stores row-major, R column-major.
heme_read_tensors <- function(path) {
  .ready()
  handle <- .Call(C_tensors_load, .path(path))
  on.exit(heme_close(handle))
  out <- list()
  for (i in seq_len(.Call(C_tensors_count, handle)) - 1) {
    name <- .string(.Call(C_tensors_name, handle, i))
    shape <- .Call(C_tensors_shape, handle, i)
    data <- .Call(C_tensors_data, handle, i)
    if (length(shape) > 1) data <- aperm(array(data, rev(shape)), rev(seq_along(shape)))
    out[[name]] <- data
  }
  out
}

# Writes a named list of numeric vectors or arrays as F32 safetensors.
heme_write_tensors <- function(tensors, path) {
  .ready()
  stopifnot(is.list(tensors), length(names(tensors)) == length(tensors))
  handle <- .Call(C_tensors_new)
  on.exit(heme_close(handle))
  for (name in names(tensors)) {
    value <- tensors[[name]]
    shape <- if (is.null(dim(value))) length(value) else dim(value)
    if (length(shape) > 1) value <- aperm(value, rev(seq_along(shape)))
    .Call(C_tensors_add, handle, .utf8(name), as.double(shape), as.double(value))
  }
  invisible(.Call(C_tensors_save, handle, .path(path)))
}

heme_finetune <- function(model_dir, data_path, out_dir, steps = 100, batch_size = 4, learning_rate = 5e-5,
                          lora_rank = 0, seed = 0) {
  .ready()
  .Call(C_finetune, .path(model_dir), .path(data_path), .path(out_dir),
        as.double(c(steps, batch_size, lora_rank, seed, learning_rate)))
}

# Handles are also freed by the garbage collector.
heme_close <- function(x) invisible(.Call(C_close, x))
