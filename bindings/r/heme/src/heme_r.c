/* .Call glue. The Heme library is loaded at run time, so this file links
 * against nothing of Heme's. Declarations mirror capi/heme.h. */
#include <stdint.h>
#include <string.h>

#ifdef _WIN32
#include <windows.h>
static void *open_library(const char *path) { return (void *)LoadLibraryA(path); }
static void *find_symbol(void *lib, const char *name) { return (void *)GetProcAddress((HMODULE)lib, name); }
#else
#include <dlfcn.h>
static void *open_library(const char *path) { return dlopen(path, RTLD_NOW | RTLD_LOCAL); }
static void *find_symbol(void *lib, const char *name) { return dlsym(lib, name); }
#endif

/* After windows.h, whose CHAR typedef R's CHAR macro would otherwise meet. */
#define R_NO_REMAP
#include <R.h>
#include <Rinternals.h>
#include <R_ext/Rdynload.h>

typedef struct { float temperature, top_p, min_p, repetition_penalty; uint64_t top_k; } sampling_t;
typedef struct { uint64_t steps, batch_size, lora_rank, seed; float learning_rate; } finetune_t;

#define STR const uint8_t *, size_t
#define ERR uint8_t *, size_t
#define H uint64_t

#define FUNCTIONS(X) \
  X(uint32_t, abi_version, (void)) \
  X(int32_t, buffer_info, (H, uint32_t *, uint64_t *)) \
  X(int32_t, buffer_read_bytes, (H, uint8_t *, size_t)) \
  X(int32_t, buffer_read_ids, (H, uint64_t *, size_t)) \
  X(int32_t, buffer_read_floats, (H, float *, size_t)) \
  X(int32_t, buffer_free, (H)) \
  X(H, tokenizer_load, (STR, ERR)) \
  X(H, tokenizer_encode, (H, STR, uint32_t, ERR)) \
  X(H, tokenizer_decode, (H, const uint64_t *, size_t, uint32_t, ERR)) \
  X(int32_t, tokenizer_free, (H)) \
  X(H, model_load, (STR, uint32_t, ERR)) \
  X(int32_t, model_free, (H)) \
  X(int32_t, model_info, (H, uint64_t *, uint64_t *, uint64_t *, uint64_t *)) \
  X(H, model_encode, (H, STR, uint32_t, ERR)) \
  X(H, model_decode, (H, const uint64_t *, size_t, uint32_t, ERR)) \
  X(H, chat_render, (H, STR, uint32_t, ERR)) \
  X(H, logits, (H, const uint64_t *, size_t, uint32_t, ERR)) \
  X(H, session_new, (H, const uint64_t *, size_t, uint64_t, ERR)) \
  X(H, session_generate, (H, uint64_t, const sampling_t *, uint32_t, uint32_t *, ERR)) \
  X(int32_t, session_free, (H)) \
  X(H, generate_text, (H, STR, uint64_t, const sampling_t *, uint64_t, ERR)) \
  X(H, embedder_load, (STR, ERR)) \
  X(H, embed, (H, STR, uint32_t, ERR)) \
  X(int32_t, embedder_free, (H)) \
  X(H, tensors_load, (STR, ERR)) \
  X(H, tensors_new, (void)) \
  X(int32_t, tensors_count, (H, uint64_t *)) \
  X(H, tensors_name, (H, uint64_t, ERR)) \
  X(H, tensors_shape, (H, uint64_t, ERR)) \
  X(H, tensors_data, (H, uint64_t, ERR)) \
  X(int32_t, tensors_add, (H, STR, const uint64_t *, size_t, const float *, size_t, ERR)) \
  X(int32_t, tensors_save, (H, STR, ERR)) \
  X(int32_t, tensors_free, (H)) \
  X(int32_t, finetune, (STR, STR, STR, const finetune_t *, float *, ERR))

#define DECLARE(result, name, args) static result (*heme_##name) args;
FUNCTIONS(DECLARE)
static int32_t (*trap_code)(void);
static const char *(*trap_message)(void);
static int loaded = 0;

static SEXP r_loaded(void) { return Rf_ScalarLogical(loaded); }

static SEXP r_load(SEXP path) {
  void *lib = open_library(CHAR(STRING_ELT(path, 0)));
  if (!lib) Rf_error("cannot load the Heme library %s; set HEME_LIB", CHAR(STRING_ELT(path, 0)));
#define RESOLVE(result, name, args) \
  *(void **)(&heme_##name) = find_symbol(lib, "heme_" #name); \
  if (!heme_##name) Rf_error("the library lacks heme_" #name);
  FUNCTIONS(RESOLVE)
  *(void **)(&trap_code) = find_symbol(lib, "blood_last_trap_code");
  *(void **)(&trap_message) = find_symbol(lib, "blood_last_trap_msg");
  if (!trap_code || !trap_message) Rf_error("this is not a Heme library");
  if (heme_abi_version() != 1) Rf_error("the library has a different ABI version than this package");
  loaded = 1;
  return R_NilValue;
}

/* Handles: external pointers to a uint64_t, tagged with their kind. */
enum kind { MODEL, TOKENIZER, SESSION, EMBEDDER, TENSORS };
static const char *kind_names[] = {"heme_model", "heme_tokenizer", "heme_session", "heme_embedder", "heme_tensors"};

static int kind_of(SEXP x) {
  if (TYPEOF(x) == EXTPTRSXP) {
    SEXP tag = R_ExternalPtrTag(x);
    for (int k = 0; k <= TENSORS; k++)
      if (tag == Rf_install(kind_names[k])) return k;
  }
  Rf_error("not a Heme handle");
  return -1;
}

static void release(SEXP x) {
  uint64_t *h = (uint64_t *)R_ExternalPtrAddr(x);
  if (!h) return;
  switch (kind_of(x)) {
    case MODEL: heme_model_free(*h); break;
    case TOKENIZER: heme_tokenizer_free(*h); break;
    case SESSION: heme_session_free(*h); break;
    case EMBEDDER: heme_embedder_free(*h); break;
    default: heme_tensors_free(*h); break;
  }
  R_Free(h);
  R_ClearExternalPtr(x);
}

/* `keep` stays alive as long as the handle (a session's model). */
static SEXP wrap(uint64_t handle, int kind, SEXP keep) {
  uint64_t *h = R_Calloc(1, uint64_t);
  *h = handle;
  SEXP out = PROTECT(R_MakeExternalPtr(h, Rf_install(kind_names[kind]), keep));
  R_RegisterCFinalizerEx(out, release, TRUE);
  Rf_setAttrib(out, R_ClassSymbol, Rf_mkString(kind_names[kind]));
  UNPROTECT(1);
  return out;
}

static uint64_t unwrap(SEXP x, int kind) {
  if (kind_of(x) != kind) Rf_error("expected a %s", kind_names[kind]);
  uint64_t *h = (uint64_t *)R_ExternalPtrAddr(x);
  if (!h) Rf_error("this %s is closed", kind_names[kind]);
  return *h;
}

static SEXP r_close(SEXP x) { release(x); return R_NilValue; }

static char error_text[1024];
#define CLEAR (memset(error_text, 0, sizeof error_text))
#define ERRBUF (uint8_t *)error_text, sizeof error_text

static void fail(void) {
  if (error_text[0]) Rf_error("%s", error_text);
  if (trap_code() != 0) Rf_error("internal trap: %s", trap_message());
  Rf_error("the call failed");
}

static uint64_t got(uint64_t result) {
  if (!result) fail();
  return result;
}

#define BYTES(x) (const uint8_t *)RAW(x), (size_t)XLENGTH(x)

static uint64_t whole(double v) {
  if (!(v >= 0 && v <= 9007199254740992.0)) Rf_error("expected a non-negative whole number");
  return (uint64_t)v;
}

/* Memory from R_alloc is released by R when .Call returns, also on error. */
static uint64_t *ids_of(SEXP x, size_t *n) {
  *n = (size_t)XLENGTH(x);
  uint64_t *out = (uint64_t *)R_alloc(*n ? *n : 1, sizeof *out);
  for (size_t i = 0; i < *n; i++) out[i] = whole(REAL(x)[i]);
  return out;
}

/* Reads a result buffer into a raw or numeric vector, and frees it. */
static SEXP take(uint64_t buffer) {
  uint32_t kind = 0;
  uint64_t n = 0;
  if (!heme_buffer_info(buffer, &kind, &n)) fail();
  SEXP out = PROTECT(Rf_allocVector(kind == 1 ? RAWSXP : REALSXP, (R_xlen_t)n));
  int ok = 1;
  if (n > 0 && kind == 1) {
    ok = heme_buffer_read_bytes(buffer, RAW(out), n);
  } else if (n > 0 && kind == 2) {
    uint64_t *ids = (uint64_t *)R_alloc(n, sizeof *ids);
    ok = heme_buffer_read_ids(buffer, ids, n);
    for (uint64_t i = 0; ok && i < n; i++) REAL(out)[i] = (double)ids[i];
  } else if (n > 0) {
    float *values = (float *)R_alloc(n, sizeof *values);
    ok = heme_buffer_read_floats(buffer, values, n);
    for (uint64_t i = 0; ok && i < n; i++) REAL(out)[i] = values[i];
  }
  heme_buffer_free(buffer);
  if (!ok) fail();
  UNPROTECT(1);
  return out;
}

static SEXP r_model_load(SEXP path, SEXP int8) {
  CLEAR;
  return wrap(got(heme_model_load(BYTES(path), Rf_asLogical(int8), ERRBUF)), MODEL, R_NilValue);
}

static SEXP r_model_info(SEXP model) {
  uint64_t v[4];
  if (!heme_model_info(unwrap(model, MODEL), &v[0], &v[1], &v[2], &v[3])) Rf_error("the model is in use");
  SEXP out = PROTECT(Rf_allocVector(REALSXP, 4));
  for (int i = 0; i < 4; i++) REAL(out)[i] = (double)v[i];
  UNPROTECT(1);
  return out;
}

static SEXP r_tokenizer_load(SEXP path) {
  CLEAR;
  return wrap(got(heme_tokenizer_load(BYTES(path), ERRBUF)), TOKENIZER, R_NilValue);
}

static SEXP r_encode(SEXP x, SEXP text, SEXP add_special) {
  int model = kind_of(x) == MODEL;
  uint64_t h = unwrap(x, model ? MODEL : TOKENIZER);
  uint32_t add = Rf_asLogical(add_special);
  CLEAR;
  return take(got(model ? heme_model_encode(h, BYTES(text), add, ERRBUF)
                        : heme_tokenizer_encode(h, BYTES(text), add, ERRBUF)));
}

static SEXP r_decode(SEXP x, SEXP ids, SEXP skip_special) {
  int model = kind_of(x) == MODEL;
  uint64_t h = unwrap(x, model ? MODEL : TOKENIZER);
  uint32_t skip = Rf_asLogical(skip_special);
  size_t n;
  uint64_t *v = ids_of(ids, &n);
  CLEAR;
  return take(got(model ? heme_model_decode(h, v, n, skip, ERRBUF) : heme_tokenizer_decode(h, v, n, skip, ERRBUF)));
}

static SEXP r_chat_render(SEXP model, SEXP json, SEXP prompt) {
  CLEAR;
  return take(got(heme_chat_render(unwrap(model, MODEL), BYTES(json), Rf_asLogical(prompt), ERRBUF)));
}

static SEXP r_logits(SEXP model, SEXP ids, SEXP all) {
  size_t n;
  uint64_t *v = ids_of(ids, &n);
  CLEAR;
  return take(got(heme_logits(unwrap(model, MODEL), v, n, Rf_asLogical(all), ERRBUF)));
}

static sampling_t sampling_of(SEXP x) {
  const double *v = REAL(x);
  sampling_t s = {(float)v[0], (float)v[1], (float)v[2], (float)v[3], whole(v[4])};
  return s;
}

static SEXP r_generate_text(SEXP model, SEXP prompt, SEXP count, SEXP options, SEXP seed) {
  sampling_t s = sampling_of(options);
  CLEAR;
  return take(got(heme_generate_text(unwrap(model, MODEL), BYTES(prompt), whole(Rf_asReal(count)), &s,
                                     whole(Rf_asReal(seed)), ERRBUF)));
}

static SEXP r_session_new(SEXP model, SEXP ids, SEXP seed) {
  size_t n;
  uint64_t *v = ids_of(ids, &n);
  CLEAR;
  return wrap(got(heme_session_new(unwrap(model, MODEL), v, n, whole(Rf_asReal(seed)), ERRBUF)), SESSION, model);
}

static SEXP r_session_generate(SEXP session, SEXP count, SEXP options, SEXP speculate) {
  sampling_t s = sampling_of(options);
  uint32_t stopped = 0;
  CLEAR;
  SEXP out = PROTECT(take(got(heme_session_generate(unwrap(session, SESSION), whole(Rf_asReal(count)), &s,
                                                    Rf_asLogical(speculate), &stopped, ERRBUF))));
  Rf_setAttrib(out, Rf_install("stopped"), Rf_ScalarLogical(stopped != 0));
  UNPROTECT(1);
  return out;
}

static SEXP r_embedder_load(SEXP path) {
  CLEAR;
  return wrap(got(heme_embedder_load(BYTES(path), ERRBUF)), EMBEDDER, R_NilValue);
}

static SEXP r_embed(SEXP embedder, SEXP text, SEXP pooling) {
  CLEAR;
  return take(got(heme_embed(unwrap(embedder, EMBEDDER), BYTES(text), Rf_asInteger(pooling), ERRBUF)));
}

static SEXP r_tensors_load(SEXP path) {
  CLEAR;
  return wrap(got(heme_tensors_load(BYTES(path), ERRBUF)), TENSORS, R_NilValue);
}

static SEXP r_tensors_new(void) {
  CLEAR;
  return wrap(got(heme_tensors_new()), TENSORS, R_NilValue);
}

static SEXP r_tensors_count(SEXP tensors) {
  uint64_t n = 0;
  if (!heme_tensors_count(unwrap(tensors, TENSORS), &n)) Rf_error("the tensors are in use");
  return Rf_ScalarReal((double)n);
}

#define PART(name) \
  static SEXP r_tensors_##name(SEXP tensors, SEXP index) { \
    CLEAR; \
    return take(got(heme_tensors_##name(unwrap(tensors, TENSORS), whole(Rf_asReal(index)), ERRBUF))); \
  }
PART(name)
PART(shape)
PART(data)

static SEXP r_tensors_add(SEXP tensors, SEXP name, SEXP shape, SEXP data) {
  size_t rank;
  uint64_t *dims = ids_of(shape, &rank);
  size_t n = (size_t)XLENGTH(data);
  float *values = (float *)R_alloc(n ? n : 1, sizeof *values);
  for (size_t i = 0; i < n; i++) values[i] = (float)REAL(data)[i];
  CLEAR;
  if (!heme_tensors_add(unwrap(tensors, TENSORS), BYTES(name), dims, rank, values, n, ERRBUF)) fail();
  return R_NilValue;
}

static SEXP r_tensors_save(SEXP tensors, SEXP path) {
  CLEAR;
  if (!heme_tensors_save(unwrap(tensors, TENSORS), BYTES(path), ERRBUF)) fail();
  return R_NilValue;
}

static SEXP r_finetune(SEXP model, SEXP data, SEXP out, SEXP options) {
  const double *v = REAL(options);
  finetune_t o = {whole(v[0]), whole(v[1]), whole(v[2]), whole(v[3]), (float)v[4]};
  float loss = 0;
  CLEAR;
  if (!heme_finetune(BYTES(model), BYTES(data), BYTES(out), &o, &loss, ERRBUF)) fail();
  return Rf_ScalarReal(loss);
}

#define ENTRY(name, n) {"C_" #name, (DL_FUNC)&r_##name, n}
static const R_CallMethodDef entries[] = {
  ENTRY(load, 1), ENTRY(loaded, 0), ENTRY(close, 1), ENTRY(model_load, 2), ENTRY(model_info, 1),
  ENTRY(tokenizer_load, 1), ENTRY(encode, 3), ENTRY(decode, 3), ENTRY(chat_render, 3), ENTRY(logits, 3),
  ENTRY(generate_text, 5), ENTRY(session_new, 3), ENTRY(session_generate, 4), ENTRY(embedder_load, 1),
  ENTRY(embed, 3), ENTRY(tensors_load, 1), ENTRY(tensors_new, 0), ENTRY(tensors_count, 1),
  ENTRY(tensors_name, 2), ENTRY(tensors_shape, 2), ENTRY(tensors_data, 2), ENTRY(tensors_add, 4),
  ENTRY(tensors_save, 2), ENTRY(finetune, 4), {NULL, NULL, 0}
};

void R_init_heme(DllInfo *dll) {
  R_registerRoutines(dll, NULL, entries, NULL, NULL);
  R_useDynamicSymbols(dll, FALSE);
}
