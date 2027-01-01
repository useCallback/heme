'use strict'
// Heme for Node.js: a koffi binding over the C ABI in capi/.
// The npm tarball from a release carries the library in prebuilds/. In a
// checkout, build it into the repository's build/ or set HEME_LIB.

const fs = require('node:fs')
const path = require('node:path')
const koffi = require('koffi')

const ABI_VERSION = 1
const NAME = { win32: 'heme_c.dll', darwin: 'libheme_c.dylib' }[process.platform] || 'libheme_c.so'

class HemeError extends Error {
  constructor(message) {
    super(message)
    this.name = 'HemeError'
  }
}

koffi.struct('heme_sampling', {
  temperature: 'float', top_p: 'float', min_p: 'float', repetition_penalty: 'float', top_k: 'uint64_t',
})
koffi.struct('heme_finetune_options', {
  steps: 'uint64_t', batch_size: 'uint64_t', lora_rank: 'uint64_t', seed: 'uint64_t', learning_rate: 'float',
})

const STR = 'const uint8_t *, size_t'
const IDS = 'const uint64_t *, size_t'
const ERR = '_Inout_ uint8_t *, size_t'
const H = 'uint64_t'

const SIGNATURES = {
  abi_version: `uint32_t heme_abi_version()`,
  buffer_info: `int32_t heme_buffer_info(${H}, _Out_ uint32_t *, _Out_ uint64_t *)`,
  buffer_read_bytes: `int32_t heme_buffer_read_bytes(${H}, _Inout_ uint8_t *, size_t)`,
  buffer_read_ids: `int32_t heme_buffer_read_ids(${H}, _Inout_ uint64_t *, size_t)`,
  buffer_read_floats: `int32_t heme_buffer_read_floats(${H}, _Inout_ float *, size_t)`,
  buffer_free: `int32_t heme_buffer_free(${H})`,
  tokenizer_load: `${H} heme_tokenizer_load(${STR}, ${ERR})`,
  tokenizer_encode: `${H} heme_tokenizer_encode(${H}, ${STR}, uint32_t, ${ERR})`,
  tokenizer_decode: `${H} heme_tokenizer_decode(${H}, ${IDS}, uint32_t, ${ERR})`,
  tokenizer_free: `int32_t heme_tokenizer_free(${H})`,
  model_load: `${H} heme_model_load(${STR}, uint32_t, ${ERR})`,
  model_free: `int32_t heme_model_free(${H})`,
  model_info: `int32_t heme_model_info(${H}, _Out_ uint64_t *, _Out_ uint64_t *, _Out_ uint64_t *, _Out_ uint64_t *)`,
  model_encode: `${H} heme_model_encode(${H}, ${STR}, uint32_t, ${ERR})`,
  model_decode: `${H} heme_model_decode(${H}, ${IDS}, uint32_t, ${ERR})`,
  chat_render: `${H} heme_chat_render(${H}, ${STR}, uint32_t, ${ERR})`,
  logits: `${H} heme_logits(${H}, ${IDS}, uint32_t, ${ERR})`,
  session_new: `${H} heme_session_new(${H}, ${IDS}, uint64_t, ${ERR})`,
  session_generate: `${H} heme_session_generate(${H}, uint64_t, const heme_sampling *, uint32_t, _Out_ uint32_t *, ${ERR})`,
  session_free: `int32_t heme_session_free(${H})`,
  generate_text: `${H} heme_generate_text(${H}, ${STR}, uint64_t, const heme_sampling *, uint64_t, ${ERR})`,
  embedder_load: `${H} heme_embedder_load(${STR}, ${ERR})`,
  embed: `${H} heme_embed(${H}, ${STR}, uint32_t, ${ERR})`,
  embedder_free: `int32_t heme_embedder_free(${H})`,
  tensors_load: `${H} heme_tensors_load(${STR}, ${ERR})`,
  tensors_new: `${H} heme_tensors_new()`,
  tensors_count: `int32_t heme_tensors_count(${H}, _Out_ uint64_t *)`,
  tensors_name: `${H} heme_tensors_name(${H}, uint64_t, ${ERR})`,
  tensors_shape: `${H} heme_tensors_shape(${H}, uint64_t, ${ERR})`,
  tensors_data: `${H} heme_tensors_data(${H}, uint64_t, ${ERR})`,
  tensors_add: `int32_t heme_tensors_add(${H}, ${STR}, ${IDS}, const float *, size_t, ${ERR})`,
  tensors_save: `int32_t heme_tensors_save(${H}, ${STR}, ${ERR})`,
  tensors_free: `int32_t heme_tensors_free(${H})`,
  finetune: `int32_t heme_finetune(${STR}, ${STR}, ${STR}, const heme_finetune_options *, _Out_ float *, ${ERR})`,
}

let loaded = null

function library() {
  if (loaded) return loaded
  const prebuilt = path.join(__dirname, 'prebuilds', `${process.platform}-${process.arch}`, NAME)
  const candidates = [path.join(__dirname, NAME), prebuilt, path.join(__dirname, '..', '..', 'build', NAME)]
  const file = process.env.HEME_LIB || candidates.find((f) => fs.existsSync(f))
  if (!file) throw new HemeError(`no ${NAME} for ${process.platform}-${process.arch}; build it (docs/bindings.md) and set HEME_LIB`)
  const lib = koffi.load(file)
  const api = {
    trapCode: lib.func('int32_t blood_last_trap_code()'),
    trapMessage: lib.func('const char *blood_last_trap_msg()'),
  }
  for (const [name, signature] of Object.entries(SIGNATURES)) api[name] = lib.func(signature)
  if (api.abi_version() !== ABI_VERSION) throw new HemeError('the library has a different ABI version than this binding')
  loaded = api
  return api
}

const trap = (api) => (api.trapCode() === 0 ? 'the call failed' : `internal trap: ${api.trapMessage()}`)

function failure(api, error) {
  const end = error.indexOf(0)
  return new HemeError(error.toString('utf8', 0, end < 0 ? error.length : end) || trap(api))
}

/** Calls a function that takes an error buffer; throws on 0. */
function call(name, ...args) {
  const api = library()
  const error = Buffer.alloc(1024)
  const result = api[name](...args, error, error.length)
  if (!result) throw failure(api, error)
  return result
}

/** [[call]] on a libuv worker thread. */
function callAsync(name, ...args) {
  const api = library()
  const error = Buffer.alloc(1024)
  return new Promise((resolve, reject) => {
    api[name].async(...args, error, error.length, (thrown, result) => {
      if (thrown) reject(thrown)
      else if (!result) reject(failure(api, error))
      else resolve(result)
    })
  })
}

/** Calls a status function without an error buffer. */
function check(name, ...args) {
  const api = library()
  if (!api[name](...args)) throw new HemeError(`heme_${name}: ${trap(api)}`)
}

function str(text) {
  if (typeof text !== 'string') throw new TypeError('expected a string')
  const data = Buffer.from(text, 'utf8')
  return [data, data.length]
}

function uint(value) {
  const n = BigInt(value)
  if (n < 0n || n >= 1n << 64n) throw new HemeError('ids and sizes must be non-negative 64-bit integers')
  return n
}

function u64s(values) {
  const data = BigUint64Array.from(values, uint)
  return [data, data.length]
}

/** Reads a result buffer and frees it: Buffer, number[] or Float32Array. */
function take(buffer) {
  const api = library()
  try {
    const kind = [0]
    const length = [0]
    check('buffer_info', buffer, kind, length)
    const n = Number(length[0])
    const out = kind[0] === 1 ? Buffer.alloc(n) : kind[0] === 2 ? new BigUint64Array(n) : new Float32Array(n)
    const read = ['', 'buffer_read_bytes', 'buffer_read_ids', 'buffer_read_floats'][kind[0]]
    // There is nothing to copy into an empty array.
    if (n > 0) check(read, buffer, out, n)
    return kind[0] === 2 ? Array.from(out, Number) : out
  } finally {
    api.buffer_free(buffer)
  }
}

const text = (buffer) => take(buffer).toString('utf8')

function sampling({ temperature = 0, topK = 0, topP = 1, minP = 0, repetitionPenalty = 1 } = {}) {
  return { temperature, top_k: uint(topK), top_p: topP, min_p: minP, repetition_penalty: repetitionPenalty }
}

// Frees handles whose objects were collected without close().
const registry = new FinalizationRegistry(([free, handle]) => library()[free](handle))

class Handle {
  #handle

  constructor(handle, free) {
    this.#handle = handle
    this.free = free
    registry.register(this, [free, handle], this)
  }

  get handle() {
    if (!this.#handle) throw new HemeError(`this ${this.constructor.name} is closed`)
    return this.#handle
  }

  close() {
    if (!this.#handle) return
    // A busy handle (an async call is running) cannot be freed yet.
    if (!library()[this.free](this.#handle)) throw new HemeError(`this ${this.constructor.name} is in use`)
    registry.unregister(this)
    this.#handle = 0
  }
}

class Tokenizer extends Handle {
  constructor(file) {
    super(call('tokenizer_load', ...str(file)), 'tokenizer_free')
  }

  encode(source, { addSpecial = true } = {}) {
    return take(call('tokenizer_encode', this.handle, ...str(source), addSpecial ? 1 : 0))
  }

  decode(ids, { skipSpecial = true } = {}) {
    return text(call('tokenizer_decode', this.handle, ...u64s(ids), skipSpecial ? 1 : 0))
  }
}

/** A causal language model: a model directory or a .gguf file. */
class Model extends Handle {
  constructor(file, { int8 = false } = {}) {
    super(call('model_load', ...str(file), int8 ? 1 : 0), 'model_free')
  }

  get info() {
    const values = [[0], [0], [0], [0]]
    check('model_info', this.handle, ...values)
    const [vocab, context, width, layers] = values.map((v) => Number(v[0]))
    return { vocab, context, width, layers }
  }

  encode(source, { addSpecial = true } = {}) {
    return take(call('model_encode', this.handle, ...str(source), addSpecial ? 1 : 0))
  }

  decode(ids, { skipSpecial = true } = {}) {
    return text(call('model_decode', this.handle, ...u64s(ids), skipSpecial ? 1 : 0))
  }

  /** The model's chat template applied to [{role, content}, ...]. */
  chatPrompt(messages, { addGenerationPrompt = true } = {}) {
    return text(call('chat_render', this.handle, ...str(JSON.stringify(messages)), addGenerationPrompt ? 1 : 0))
  }

  /** vocab values, or ids.length * vocab with allPositions. */
  logits(ids, { allPositions = false } = {}) {
    return take(call('logits', this.handle, ...u64s(ids), allPositions ? 1 : 0))
  }

  session(ids, { seed = 0 } = {}) {
    return new Session(this, ids, seed)
  }

  /** The continuation of a text prompt. Blocks the event loop. */
  generate(prompt, { maxTokens = 100, seed = 0, ...options } = {}) {
    return text(call('generate_text', this.handle, ...str(prompt), uint(maxTokens), sampling(options), uint(seed)))
  }

  /** [[generate]] off the main thread. The model serves one call at a time. */
  async generateAsync(prompt, { maxTokens = 100, seed = 0, ...options } = {}) {
    return text(await callAsync('generate_text', this.handle, ...str(prompt), uint(maxTokens), sampling(options),
      uint(seed)))
  }
}

/** A sequence with its KV cache, for streaming and multi-turn use. */
class Session extends Handle {
  constructor(model, ids, seed = 0) {
    super(call('session_new', model.handle, ...u64s(ids), uint(seed)), 'session_free')
    this.model = model // keeps the model alive
    this.stopped = false
  }

  /** The new token ids; sets `stopped` after a stop token. */
  generate(maxTokens, { speculate = false, ...options } = {}) {
    const stopped = [0]
    const buffer = call('session_generate', this.handle, uint(maxTokens), sampling(options), speculate ? 1 : 0, stopped)
    this.stopped = stopped[0] !== 0
    return take(buffer)
  }
}

const POOLING = { mean: 0, first: 1, pooler: 2 }

/** A BERT encoder directory. */
class Embedder extends Handle {
  constructor(directory) {
    super(call('embedder_load', ...str(directory)), 'embedder_free')
  }

  embed(source, { pooling = 'mean' } = {}) {
    if (!(pooling in POOLING)) throw new HemeError('pooling is mean, first or pooler')
    return take(call('embed', this.handle, ...str(source), POOLING[pooling]))
  }
}

/** Named f32 tensors. new Tensors() is empty; new Tensors(path) reads weights. */
class Tensors extends Handle {
  constructor(file) {
    let handle
    if (file === undefined) {
      handle = library().tensors_new()
      if (!handle) throw new HemeError(trap(library()))
    } else {
      handle = call('tensors_load', ...str(file))
    }
    super(handle, 'tensors_free')
  }

  get length() {
    const count = [0]
    check('tensors_count', this.handle, count)
    return Number(count[0])
  }

  names() {
    return Array.from({ length: this.length }, (_, i) => text(call('tensors_name', this.handle, i)))
  }

  /** {shape, data}: a row-major copy. */
  get(name) {
    const i = this.names().indexOf(name)
    if (i < 0) throw new HemeError(`there is no tensor ${name}`)
    return { shape: take(call('tensors_shape', this.handle, i)), data: take(call('tensors_data', this.handle, i)) }
  }

  add(name, shape, data) {
    const values = Float32Array.from(data)
    call('tensors_add', this.handle, ...str(name), ...u64s(shape), values, values.length)
  }

  save(file) {
    call('tensors_save', this.handle, ...str(file))
  }
}

/** Trains a copy of a model on a text or .jsonl file; returns the last loss. */
function finetune(modelDir, dataPath, outDir,
  { steps = 100, batchSize = 4, learningRate = 5e-5, loraRank = 0, seed = 0 } = {}) {
  const options = {
    steps: uint(steps), batch_size: uint(batchSize), lora_rank: uint(loraRank), seed: uint(seed),
    learning_rate: learningRate,
  }
  const loss = [0]
  call('finetune', ...str(modelDir), ...str(dataPath), ...str(outDir), options, loss)
  return loss[0]
}

module.exports = { HemeError, Model, Session, Tokenizer, Embedder, Tensors, finetune }
