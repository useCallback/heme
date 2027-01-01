// Smoke test of an installed package: node smoke.js <model dir>, run from the
// project that installed it.
'use strict'
const assert = require('node:assert/strict')
const { createRequire } = require('node:module')
const path = require('node:path')

assert.equal(process.env.HEME_LIB, undefined)
const heme = createRequire(path.join(process.cwd(), 'package.json'))('heme')
const model = new heme.Model(process.argv[2])
const ids = model.encode('the model')
assert.equal(model.decode(ids), 'the model')
assert.equal(model.logits(ids).length, model.info.vocab)
assert.ok(model.generate('The ', { maxTokens: 8 }))
model.close()
console.log('ok')
