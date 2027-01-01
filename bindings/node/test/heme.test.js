'use strict'
// HEME_MODEL=build/tiny node --test bindings/node/test/
// where the model comes from `heme train README.md build/tiny 20`.

const test = require('node:test')
const assert = require('node:assert/strict')
const fs = require('node:fs')
const os = require('node:os')
const path = require('node:path')
const heme = require('..')

const MODEL = process.env.HEME_MODEL
assert.ok(MODEL, 'set HEME_MODEL to a model directory')
const temporary = fs.mkdtempSync(path.join(os.tmpdir(), 'heme-'))
test.after(() => fs.rmSync(temporary, { recursive: true, force: true }))

test('tokenizer and info', () => {
  const model = new heme.Model(MODEL)
  const source = 'naïve café, 日本語'
  assert.equal(model.decode(model.encode(source)), source)
  assert.deepEqual(model.encode(''), [])
  assert.equal(model.decode([]), '')
  const tokenizer = new heme.Tokenizer(path.join(MODEL, 'tokenizer.json'))
  assert.deepEqual(tokenizer.encode(source), model.encode(source))
  assert.equal(model.info.context, 64)
  const ids = model.encode('the model')
  assert.equal(model.logits(ids).length, model.info.vocab)
  assert.equal(model.logits(ids, { allPositions: true }).length, model.info.vocab * ids.length)
  tokenizer.close()
  model.close()
})

test('generation, sessions, int8, async', async () => {
  const model = new heme.Model(MODEL)
  const greedy = model.generate('The ', { maxTokens: 8 })
  const session = model.session(model.encode('The '))
  const streamed = [...session.generate(4), ...session.generate(4, { speculate: true })]
  assert.equal(model.decode(streamed), greedy)
  assert.equal(await model.generateAsync('The ', { maxTokens: 8 }), greedy)
  const sampled = { maxTokens: 8, temperature: 0.9, topK: 20, seed: 5 }
  assert.equal(model.generate('The ', sampled), model.generate('The ', sampled))
  session.close()
  const small = new heme.Model(MODEL, { int8: true })
  assert.ok(small.generate('The ', { maxTokens: 4 }))
  small.close()
  model.close()
})

test('errors do not crash', async () => {
  assert.throws(() => new heme.Model('no/such/dir'), heme.HemeError)
  assert.throws(() => new heme.Embedder(MODEL), heme.HemeError)
  const model = new heme.Model(MODEL)
  assert.throws(() => model.logits([]), /no tokens/)
  assert.throws(() => model.logits([1e9]), /vocabulary/)
  assert.throws(() => model.logits([-1]), heme.HemeError)
  assert.throws(() => model.generate('a', { temperature: -1 }), /temperature/)
  assert.throws(() => model.chatPrompt([{ role: 'user', content: 'hi' }]), /chat template/)
  await assert.rejects(model.generateAsync(''), /no tokens/)
  assert.ok(model.generate('The ', { maxTokens: 2 }))
  model.close()
  model.close()
  assert.throws(() => model.encode('x'), /closed/)
})

test('tensors', () => {
  const file = path.join(temporary, 't.safetensors')
  const tensors = new heme.Tensors()
  tensors.add('a', [2, 3], [0, 1, 2, 3, 4, 5])
  tensors.add('empty', [0], [])
  assert.throws(() => tensors.add('b', [2], [1]), /elements/)
  tensors.save(file)
  const back = new heme.Tensors(file)
  assert.deepEqual(back.names(), ['a', 'empty'])
  assert.deepEqual(back.get('a'), { shape: [2, 3], data: Float32Array.of(0, 1, 2, 3, 4, 5) })
  assert.equal(back.get('empty').data.length, 0)
  tensors.close()
  back.close()
})

test('finetune', () => {
  const data = path.join(temporary, 'data.txt')
  fs.writeFileSync(data, 'the quick brown fox jumps over the lazy dog. '.repeat(40))
  const out = path.join(temporary, 'out')
  assert.ok(heme.finetune(MODEL, data, out, { steps: 2, batchSize: 2, learningRate: 1e-3 }) > 0)
  new heme.Model(out).close()
  assert.throws(() => heme.finetune(MODEL, data, out, { steps: 1 }), /already hold/)
})
