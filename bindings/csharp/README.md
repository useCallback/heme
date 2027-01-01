# Heme for C# / .NET

`Heme/Heme.cs` is a P/Invoke binding (`netstandard2.0`, no dependencies).
`Heme.Tests` is a console smoke test.

Tested with .NET 8 on Linux in the `bindings` CI workflow, and with .NET
Framework 4 on Windows. macOS is untested.

Build the library (see [docs/bindings.md](../../docs/bindings.md)) and put it
beside your program, or on `PATH` / `LD_LIBRARY_PATH`:

```csharp
using (var model = new Heme.Model("path/to/model"))
    Console.WriteLine(model.Generate("The ", 20));
```

```sh
LD_LIBRARY_PATH=$PWD/build dotnet run --project bindings/csharp/Heme.Tests -- <model dir>
```
