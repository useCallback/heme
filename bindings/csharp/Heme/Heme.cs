// .NET binding over the C ABI in capi/. The runtime must be able to find the
// native library heme_c (heme_c.dll, libheme_c.so, libheme_c.dylib): put it
// beside the program, or on PATH / LD_LIBRARY_PATH.
//
// Kept to C# 5 so that it also builds with the .NET Framework compiler.
using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using System.Text;

namespace Heme
{
    public class HemeException : Exception
    {
        public HemeException(string message) : base(message) { }
    }

    /// <summary>How tokens are chosen. Temperature 0 is greedy.</summary>
    [StructLayout(LayoutKind.Sequential)]
    public struct Sampling
    {
        public float Temperature;
        public float TopP;
        public float MinP;
        public float RepetitionPenalty;
        public ulong TopK;

        public static Sampling Greedy
        {
            get { return new Sampling { TopP = 1f, RepetitionPenalty = 1f }; }
        }
    }

    [StructLayout(LayoutKind.Sequential)]
    public struct FinetuneOptions
    {
        public ulong Steps;
        public ulong BatchSize;
        public ulong LoraRank;
        public ulong Seed;
        public float LearningRate;

        public static FinetuneOptions Default
        {
            get { return new FinetuneOptions { Steps = 100, BatchSize = 4, LearningRate = 5e-5f }; }
        }
    }

    internal static class Native
    {
        const string Lib = "heme_c";
        const CallingConvention Cc = CallingConvention.Cdecl;

        [DllImport(Lib, CallingConvention = Cc)] public static extern uint heme_abi_version();
        [DllImport(Lib, CallingConvention = Cc)] public static extern int blood_last_trap_code();
        [DllImport(Lib, CallingConvention = Cc)] public static extern IntPtr blood_last_trap_msg();

        [DllImport(Lib, CallingConvention = Cc)] public static extern int heme_buffer_info(ulong buffer, out uint kind, out ulong length);
        [DllImport(Lib, CallingConvention = Cc)] public static extern int heme_buffer_read_bytes(ulong buffer, byte[] o, UIntPtr n);
        [DllImport(Lib, CallingConvention = Cc)] public static extern int heme_buffer_read_ids(ulong buffer, ulong[] o, UIntPtr n);
        [DllImport(Lib, CallingConvention = Cc)] public static extern int heme_buffer_read_floats(ulong buffer, float[] o, UIntPtr n);
        [DllImport(Lib, CallingConvention = Cc)] public static extern int heme_buffer_free(ulong buffer);

        [DllImport(Lib, CallingConvention = Cc)] public static extern ulong heme_tokenizer_load(byte[] path, UIntPtr pathLen, byte[] err, UIntPtr errLen);
        [DllImport(Lib, CallingConvention = Cc)] public static extern ulong heme_tokenizer_encode(ulong t, byte[] s, UIntPtr n, uint addSpecial, byte[] err, UIntPtr errLen);
        [DllImport(Lib, CallingConvention = Cc)] public static extern ulong heme_tokenizer_decode(ulong t, ulong[] ids, UIntPtr n, uint skip, byte[] err, UIntPtr errLen);
        [DllImport(Lib, CallingConvention = Cc)] public static extern int heme_tokenizer_free(ulong t);

        [DllImport(Lib, CallingConvention = Cc)] public static extern ulong heme_model_load(byte[] path, UIntPtr pathLen, uint int8, byte[] err, UIntPtr errLen);
        [DllImport(Lib, CallingConvention = Cc)] public static extern int heme_model_free(ulong m);
        [DllImport(Lib, CallingConvention = Cc)] public static extern int heme_model_info(ulong m, out ulong vocab, out ulong context, out ulong width, out ulong layers);
        [DllImport(Lib, CallingConvention = Cc)] public static extern ulong heme_model_encode(ulong m, byte[] s, UIntPtr n, uint addSpecial, byte[] err, UIntPtr errLen);
        [DllImport(Lib, CallingConvention = Cc)] public static extern ulong heme_model_decode(ulong m, ulong[] ids, UIntPtr n, uint skip, byte[] err, UIntPtr errLen);
        [DllImport(Lib, CallingConvention = Cc)] public static extern ulong heme_chat_render(ulong m, byte[] json, UIntPtr n, uint prompt, byte[] err, UIntPtr errLen);
        [DllImport(Lib, CallingConvention = Cc)] public static extern ulong heme_logits(ulong m, ulong[] ids, UIntPtr n, uint all, byte[] err, UIntPtr errLen);
        [DllImport(Lib, CallingConvention = Cc)] public static extern ulong heme_session_new(ulong m, ulong[] ids, UIntPtr n, ulong seed, byte[] err, UIntPtr errLen);
        [DllImport(Lib, CallingConvention = Cc)] public static extern ulong heme_session_generate(ulong s, ulong count, ref Sampling options, uint speculate, out uint stopped, byte[] err, UIntPtr errLen);
        [DllImport(Lib, CallingConvention = Cc)] public static extern int heme_session_free(ulong s);
        [DllImport(Lib, CallingConvention = Cc)] public static extern ulong heme_generate_text(ulong m, byte[] prompt, UIntPtr n, ulong count, ref Sampling options, ulong seed, byte[] err, UIntPtr errLen);

        [DllImport(Lib, CallingConvention = Cc)] public static extern ulong heme_embedder_load(byte[] path, UIntPtr pathLen, byte[] err, UIntPtr errLen);
        [DllImport(Lib, CallingConvention = Cc)] public static extern ulong heme_embed(ulong e, byte[] s, UIntPtr n, uint pooling, byte[] err, UIntPtr errLen);
        [DllImport(Lib, CallingConvention = Cc)] public static extern int heme_embedder_free(ulong e);

        [DllImport(Lib, CallingConvention = Cc)] public static extern ulong heme_tensors_load(byte[] path, UIntPtr pathLen, byte[] err, UIntPtr errLen);
        [DllImport(Lib, CallingConvention = Cc)] public static extern ulong heme_tensors_new();
        [DllImport(Lib, CallingConvention = Cc)] public static extern int heme_tensors_count(ulong t, out ulong count);
        [DllImport(Lib, CallingConvention = Cc)] public static extern ulong heme_tensors_name(ulong t, ulong i, byte[] err, UIntPtr errLen);
        [DllImport(Lib, CallingConvention = Cc)] public static extern ulong heme_tensors_shape(ulong t, ulong i, byte[] err, UIntPtr errLen);
        [DllImport(Lib, CallingConvention = Cc)] public static extern ulong heme_tensors_data(ulong t, ulong i, byte[] err, UIntPtr errLen);
        [DllImport(Lib, CallingConvention = Cc)] public static extern int heme_tensors_add(ulong t, byte[] name, UIntPtr nameLen, ulong[] shape, UIntPtr rank, float[] data, UIntPtr n, byte[] err, UIntPtr errLen);
        [DllImport(Lib, CallingConvention = Cc)] public static extern int heme_tensors_save(ulong t, byte[] path, UIntPtr pathLen, byte[] err, UIntPtr errLen);
        [DllImport(Lib, CallingConvention = Cc)] public static extern int heme_tensors_free(ulong t);

        [DllImport(Lib, CallingConvention = Cc)] public static extern int heme_finetune(byte[] model, UIntPtr modelLen, byte[] data, UIntPtr dataLen, byte[] o, UIntPtr oLen, ref FinetuneOptions options, out float loss, byte[] err, UIntPtr errLen);
    }

    internal static class Call
    {
        public static byte[] Utf8(string s)
        {
            if (s == null) throw new ArgumentNullException("s");
            return Encoding.UTF8.GetBytes(s);
        }

        public static UIntPtr Len(Array a) { return (UIntPtr)(ulong)a.Length; }

        public static byte[] Error() { return new byte[1024]; }

        public static HemeException Failure(byte[] error)
        {
            int end = error == null ? 0 : Array.IndexOf(error, (byte)0);
            if (end > 0) return new HemeException(Encoding.UTF8.GetString(error, 0, end));
            if (Native.blood_last_trap_code() != 0)
                return new HemeException("internal trap: " + Marshal.PtrToStringAnsi(Native.blood_last_trap_msg()));
            return new HemeException("the call failed (is the handle in use?)");
        }

        /// <summary>Throws if a handle or status is 0.</summary>
        public static ulong Got(ulong result, byte[] error)
        {
            if (result == 0) throw Failure(error);
            return result;
        }

        static void Check(int status)
        {
            if (status == 0) throw Failure(null);
        }

        static ulong Length(ulong buffer, uint expected)
        {
            uint kind;
            ulong n;
            Check(Native.heme_buffer_info(buffer, out kind, out n));
            if (kind != expected) throw new HemeException("unexpected result type");
            return n;
        }

        public static string Text(ulong buffer)
        {
            try
            {
                byte[] o = new byte[Length(buffer, 1)];
                if (o.Length > 0) Check(Native.heme_buffer_read_bytes(buffer, o, Len(o)));
                return Encoding.UTF8.GetString(o);
            }
            finally { Native.heme_buffer_free(buffer); }
        }

        public static ulong[] Ids(ulong buffer)
        {
            try
            {
                ulong[] o = new ulong[Length(buffer, 2)];
                if (o.Length > 0) Check(Native.heme_buffer_read_ids(buffer, o, Len(o)));
                return o;
            }
            finally { Native.heme_buffer_free(buffer); }
        }

        public static float[] Floats(ulong buffer)
        {
            try
            {
                float[] o = new float[Length(buffer, 3)];
                if (o.Length > 0) Check(Native.heme_buffer_read_floats(buffer, o, Len(o)));
                return o;
            }
            finally { Native.heme_buffer_free(buffer); }
        }
    }

    public abstract class Handle : IDisposable
    {
        ulong handle;

        internal Handle(ulong handle) { this.handle = handle; }

        internal ulong Value
        {
            get
            {
                if (handle == 0) throw new ObjectDisposedException(GetType().Name);
                return handle;
            }
        }

        internal abstract int Free(ulong h);

        public void Dispose()
        {
            if (handle != 0) Free(handle);
            handle = 0;
            GC.SuppressFinalize(this);
        }

        ~Handle()
        {
            if (handle != 0) Free(handle);
        }
    }

    /// <summary>A Hugging Face tokenizer.json.</summary>
    public sealed class Tokenizer : Handle
    {
        public Tokenizer(string path) : base(Load(path)) { }

        static ulong Load(string path)
        {
            byte[] p = Call.Utf8(path), e = Call.Error();
            return Call.Got(Native.heme_tokenizer_load(p, Call.Len(p), e, Call.Len(e)), e);
        }

        internal override int Free(ulong h) { return Native.heme_tokenizer_free(h); }

        public ulong[] Encode(string text, bool addSpecial = true)
        {
            byte[] s = Call.Utf8(text), e = Call.Error();
            ulong r = Native.heme_tokenizer_encode(Value, s, Call.Len(s), addSpecial ? 1u : 0u, e, Call.Len(e));
            GC.KeepAlive(this);
            return Call.Ids(Call.Got(r, e));
        }

        public string Decode(ulong[] ids, bool skipSpecial = true)
        {
            byte[] e = Call.Error();
            ulong r = Native.heme_tokenizer_decode(Value, ids, Call.Len(ids), skipSpecial ? 1u : 0u, e, Call.Len(e));
            GC.KeepAlive(this);
            return Call.Text(Call.Got(r, e));
        }
    }

    public struct ModelInfo
    {
        public ulong Vocab, Context, Width, Layers;
    }

    /// <summary>A causal language model: a model directory or a .gguf file.</summary>
    public sealed class Model : Handle
    {
        public Model(string path, bool int8 = false) : base(Load(path, int8)) { }

        static ulong Load(string path, bool int8)
        {
            byte[] p = Call.Utf8(path), e = Call.Error();
            return Call.Got(Native.heme_model_load(p, Call.Len(p), int8 ? 1u : 0u, e, Call.Len(e)), e);
        }

        internal override int Free(ulong h) { return Native.heme_model_free(h); }

        public ModelInfo Info
        {
            get
            {
                ModelInfo i = new ModelInfo();
                if (Native.heme_model_info(Value, out i.Vocab, out i.Context, out i.Width, out i.Layers) == 0)
                    throw Call.Failure(null);
                GC.KeepAlive(this);
                return i;
            }
        }

        public ulong[] Encode(string text, bool addSpecial = true)
        {
            byte[] s = Call.Utf8(text), e = Call.Error();
            ulong r = Native.heme_model_encode(Value, s, Call.Len(s), addSpecial ? 1u : 0u, e, Call.Len(e));
            GC.KeepAlive(this);
            return Call.Ids(Call.Got(r, e));
        }

        public string Decode(ulong[] ids, bool skipSpecial = true)
        {
            byte[] e = Call.Error();
            ulong r = Native.heme_model_decode(Value, ids, Call.Len(ids), skipSpecial ? 1u : 0u, e, Call.Len(e));
            GC.KeepAlive(this);
            return Call.Text(Call.Got(r, e));
        }

        static void Quote(StringBuilder o, string s)
        {
            o.Append('"');
            foreach (char c in s)
            {
                if (c == '"' || c == '\\') o.Append('\\').Append(c);
                else if (c < ' ') o.AppendFormat("\\u{0:x4}", (int)c);
                else o.Append(c);
            }
            o.Append('"');
        }

        /// <summary>The model's chat template applied to (role, content) pairs.</summary>
        public string ChatPrompt(IEnumerable<KeyValuePair<string, string>> messages, bool addGenerationPrompt = true)
        {
            StringBuilder json = new StringBuilder("[");
            foreach (KeyValuePair<string, string> m in messages)
            {
                if (json.Length > 1) json.Append(',');
                json.Append("{\"role\":");
                Quote(json, m.Key);
                json.Append(",\"content\":");
                Quote(json, m.Value);
                json.Append('}');
            }
            byte[] s = Call.Utf8(json.Append(']').ToString()), e = Call.Error();
            ulong r = Native.heme_chat_render(Value, s, Call.Len(s), addGenerationPrompt ? 1u : 0u, e, Call.Len(e));
            GC.KeepAlive(this);
            return Call.Text(Call.Got(r, e));
        }

        /// <summary>Vocab values, or ids.Length * vocab with allPositions.</summary>
        public float[] Logits(ulong[] ids, bool allPositions = false)
        {
            byte[] e = Call.Error();
            ulong r = Native.heme_logits(Value, ids, Call.Len(ids), allPositions ? 1u : 0u, e, Call.Len(e));
            GC.KeepAlive(this);
            return Call.Floats(Call.Got(r, e));
        }

        /// <summary>The continuation of a text prompt.</summary>
        public string Generate(string prompt, ulong maxTokens = 100, Sampling? sampling = null, ulong seed = 0)
        {
            Sampling options = sampling ?? Sampling.Greedy;
            byte[] s = Call.Utf8(prompt), e = Call.Error();
            ulong r = Native.heme_generate_text(Value, s, Call.Len(s), maxTokens, ref options, seed, e, Call.Len(e));
            GC.KeepAlive(this);
            return Call.Text(Call.Got(r, e));
        }

        public Session NewSession(ulong[] ids, ulong seed = 0) { return new Session(this, ids, seed); }
    }

    /// <summary>A sequence with its KV cache, for streaming and multi-turn use.</summary>
    public sealed class Session : Handle
    {
        readonly Model model;

        /// <summary>Whether a stop token ended the last Generate.</summary>
        public bool Stopped { get; private set; }

        internal Session(Model model, ulong[] ids, ulong seed) : base(Start(model, ids, seed)) { this.model = model; }

        static ulong Start(Model model, ulong[] ids, ulong seed)
        {
            byte[] e = Call.Error();
            ulong r = Native.heme_session_new(model.Value, ids, Call.Len(ids), seed, e, Call.Len(e));
            GC.KeepAlive(model);
            return Call.Got(r, e);
        }

        internal override int Free(ulong h) { return Native.heme_session_free(h); }

        public ulong[] Generate(ulong maxTokens, Sampling? sampling = null, bool speculate = false)
        {
            Sampling options = sampling ?? Sampling.Greedy;
            byte[] e = Call.Error();
            uint stopped;
            ulong r = Native.heme_session_generate(Value, maxTokens, ref options, speculate ? 1u : 0u, out stopped, e, Call.Len(e));
            GC.KeepAlive(this);
            GC.KeepAlive(model);
            Call.Got(r, e);
            Stopped = stopped != 0;
            return Call.Ids(r);
        }
    }

    public enum Pooling { Mean = 0, First = 1, Pooler = 2 }

    /// <summary>A BERT encoder directory.</summary>
    public sealed class Embedder : Handle
    {
        public Embedder(string path) : base(Load(path)) { }

        static ulong Load(string path)
        {
            byte[] p = Call.Utf8(path), e = Call.Error();
            return Call.Got(Native.heme_embedder_load(p, Call.Len(p), e, Call.Len(e)), e);
        }

        internal override int Free(ulong h) { return Native.heme_embedder_free(h); }

        public float[] Embed(string text, Pooling pooling = Pooling.Mean)
        {
            byte[] s = Call.Utf8(text), e = Call.Error();
            ulong r = Native.heme_embed(Value, s, Call.Len(s), (uint)pooling, e, Call.Len(e));
            GC.KeepAlive(this);
            return Call.Floats(Call.Got(r, e));
        }
    }

    /// <summary>Named f32 tensors, row-major.</summary>
    public sealed class Tensors : Handle
    {
        /// <summary>An empty set.</summary>
        public Tensors() : base(Call.Got(Native.heme_tensors_new(), null)) { }

        /// <summary>Reads a weight file or a model directory.</summary>
        public Tensors(string path) : base(Load(path)) { }

        static ulong Load(string path)
        {
            byte[] p = Call.Utf8(path), e = Call.Error();
            return Call.Got(Native.heme_tensors_load(p, Call.Len(p), e, Call.Len(e)), e);
        }

        internal override int Free(ulong h) { return Native.heme_tensors_free(h); }

        public int Count
        {
            get
            {
                ulong n;
                if (Native.heme_tensors_count(Value, out n) == 0) throw Call.Failure(null);
                GC.KeepAlive(this);
                return checked((int)n);
            }
        }

        public string Name(int i)
        {
            byte[] e = Call.Error();
            ulong r = Native.heme_tensors_name(Value, (ulong)i, e, Call.Len(e));
            GC.KeepAlive(this);
            return Call.Text(Call.Got(r, e));
        }

        public ulong[] Shape(int i)
        {
            byte[] e = Call.Error();
            ulong r = Native.heme_tensors_shape(Value, (ulong)i, e, Call.Len(e));
            GC.KeepAlive(this);
            return Call.Ids(Call.Got(r, e));
        }

        public float[] Data(int i)
        {
            byte[] e = Call.Error();
            ulong r = Native.heme_tensors_data(Value, (ulong)i, e, Call.Len(e));
            GC.KeepAlive(this);
            return Call.Floats(Call.Got(r, e));
        }

        public void Add(string name, ulong[] shape, float[] data)
        {
            byte[] s = Call.Utf8(name), e = Call.Error();
            int ok = Native.heme_tensors_add(Value, s, Call.Len(s), shape, Call.Len(shape), data, Call.Len(data), e, Call.Len(e));
            GC.KeepAlive(this);
            if (ok == 0) throw Call.Failure(e);
        }

        public void Save(string path)
        {
            byte[] p = Call.Utf8(path), e = Call.Error();
            int ok = Native.heme_tensors_save(Value, p, Call.Len(p), e, Call.Len(e));
            GC.KeepAlive(this);
            if (ok == 0) throw Call.Failure(e);
        }
    }

    public static class Training
    {
        /// <summary>Trains a copy of a model on a text or .jsonl file; returns the last loss.</summary>
        public static float Finetune(string modelDir, string dataPath, string outDir, FinetuneOptions options)
        {
            byte[] m = Call.Utf8(modelDir), d = Call.Utf8(dataPath), o = Call.Utf8(outDir), e = Call.Error();
            float loss;
            if (Native.heme_finetune(m, Call.Len(m), d, Call.Len(d), o, Call.Len(o), ref options, out loss, e, Call.Len(e)) == 0)
                throw Call.Failure(e);
            return loss;
        }
    }
}
