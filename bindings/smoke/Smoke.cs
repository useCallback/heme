// Smoke test of the NuGet package: Smoke <model directory>.
using System;

class Smoke
{
    static int Main(string[] args)
    {
        using (var model = new Heme.Model(args[0]))
        {
            ulong[] ids = model.Encode("the model");
            if (model.Decode(ids) != "the model") return 1;
            if (model.Logits(ids).Length != (int)model.Info.Vocab) return 1;
            if (model.Generate("The ", 8).Length == 0) return 1;
        }
        Console.WriteLine("ok");
        return 0;
    }
}
