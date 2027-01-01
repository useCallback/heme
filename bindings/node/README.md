# Heme for Node.js

A binding through [koffi](https://koffi.dev), a maintained FFI package with
prebuilt binaries, so no compiler is needed. Build the library
(see [docs/bindings.md](../../docs/bindings.md)), then `npm install` here.

```js
const heme = require('./bindings/node')

const model = new heme.Model('path/to/model')
console.log(model.generate('The ', { maxTokens: 20, temperature: 0.8, topK: 40 }))
model.close()
```

Set `HEME_LIB` if the library is not in the repository's `build/`.
Failures throw `heme.HemeError`. Calls are synchronous apart from
`generateAsync`. Test: `HEME_MODEL=<model dir> npm test`.

Browsers are not supported: see the WebAssembly section of the docs.
