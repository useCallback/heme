# Heme for C# / .NET

A binding to [Heme](https://github.com/useCallback/heme). The release
`.nupkg` contains the native libraries; see
[installing](https://github.com/useCallback/heme/blob/main/docs/bindings.md#install-a-released-package)
for how to add it and for CPU and system requirements.

`Heme/Heme.cs` is a P/Invoke binding (`netstandard2.0`, no dependencies).
`Heme.Tests` is a console smoke test.

Tested with .NET 8 on Linux in the `bindings` CI workflow, and with .NET
Framework 4 on Windows. The release package is also smoke-tested on macOS.

Without the package, build the library (see
[docs/bindings.md](https://github.com/useCallback/heme/blob/main/docs/bindings.md)) and put it beside your program, or on `PATH` /
`LD_LIBRARY_PATH`:

```csharp
using (var model = new Heme.Model("path/to/model"))
    Console.WriteLine(model.Generate("The ", 20));
```

```sh
LD_LIBRARY_PATH=$PWD/build dotnet run --project bindings/csharp/Heme.Tests -- <model dir>
```
