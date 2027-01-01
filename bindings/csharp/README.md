# Heme for C# / .NET

`Heme/Heme.cs` is a P/Invoke binding (`netstandard2.0`, no dependencies).
`Heme.Tests` is a console smoke test.

**Partly tested.** The source and the smoke test were compiled with the .NET
Framework 4 compiler (`csc`) and run on Windows x64. No .NET SDK was available,
so the `.csproj` files have never been built, and modern .NET, Linux and macOS
are untested. The `bindings` CI workflow would cover .NET 8 on Linux, but has
not run yet.

Build the library (see [docs/bindings.md](../../docs/bindings.md)) and put it
beside your program, or on `PATH` / `LD_LIBRARY_PATH`:

```csharp
using (var model = new Heme.Model("path/to/model"))
    Console.WriteLine(model.Generate("The ", 20));
```

```sh
LD_LIBRARY_PATH=$PWD/build dotnet run --project bindings/csharp/Heme.Tests -- <model dir>
```
