# Heme for Node.js

A binding to [Heme](https://github.com/useCallback/heme) through
[koffi](https://koffi.dev). The release tarball contains the native library; see
[installing](https://github.com/useCallback/heme/blob/main/docs/bindings.md#install-a-released-package) for the URL and CPU and system
requirements. Browsers are not supported.

```js
const heme = require('heme')

const model = new heme.Model('path/to/model')
console.log(model.generate('The ', { maxTokens: 20, temperature: 0.8, topK: 40 }))
model.close()
```

In a checkout, build the library into `build/` (or set `HEME_LIB`), run
`npm install` here and `require('./bindings/node')`.
Failures throw `heme.HemeError`. Calls are synchronous apart from
`generateAsync`. Test: `HEME_MODEL=<model dir> npm test`.
