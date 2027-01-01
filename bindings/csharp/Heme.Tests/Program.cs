// A smoke test without a test framework: Heme.Tests <model directory>.
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;

class Program
{
    static void Expect(bool ok, string what)
    {
        if (!ok) throw new Exception("failed: " + what);
    }

    static void Refused(Action action, string what)
    {
        try { action(); }
        catch (Heme.HemeException) { return; }
        throw new Exception("was not refused: " + what);
    }

    static int Main(string[] args)
    {
        string dir = args[0];
        using (var model = new Heme.Model(dir))
        {
            ulong[] ids = model.Encode("the model");
            Expect(model.Decode(ids) == "the model", "round trip");
            Expect(model.Logits(ids).Length == (int)model.Info.Vocab, "logits");
            string greedy = model.Generate("The ", 8);
            using (var session = model.NewSession(model.Encode("The ")))
                Expect(model.Decode(session.Generate(4).Concat(session.Generate(4)).ToArray()) == greedy, "session");
            Refused(() => model.Logits(new ulong[0]), "no tokens");
            Refused(() => model.ChatPrompt(new[] { new KeyValuePair<string, string>("user", "a \"b\"\n") }), "no template");
            using (var tokenizer = new Heme.Tokenizer(Path.Combine(dir, "tokenizer.json")))
                Expect(tokenizer.Encode("the model").SequenceEqual(ids), "tokenizer");
        }
        Refused(() => new Heme.Model("no/such/dir"), "missing model");

        string file = Path.Combine(Path.GetTempPath(), "heme-csharp-test.safetensors");
        using (var t = new Heme.Tensors())
        {
            t.Add("a", new ulong[] { 2, 2 }, new float[] { 1, 2, 3, 4 });
            t.Save(file);
        }
        using (var t = new Heme.Tensors(file))
            Expect(t.Count == 1 && t.Name(0) == "a" && t.Data(0)[3] == 4 && t.Shape(0)[1] == 2, "tensors");
        File.Delete(file);
        Console.WriteLine("ok");
        return 0;
    }
}
