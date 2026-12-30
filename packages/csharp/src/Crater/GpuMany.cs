using System;
using System.Collections.Generic;
using System.Threading;
using System.Threading.Tasks;

namespace Crater
{
    /// <summary>The result of one call in a <see cref="GpuMany"/>.</summary>
    public sealed class Pending<T>
    {
        private T result = default!;
        private bool isThere;

        internal Pending() { }

        internal void Set(T value) => (result, isThere) = (value, true);

        /// <summary>What the operation returned. It is there after <c>Run</c>.</summary>
        public T Result => isThere ? result : throw new InvalidOperationException("Call Run first.");
    }

    /// <summary>
    /// Calls that the GPU works on at the same time, so the program waits only
    /// once. Add calls with the methods, and start them with <see cref="Run"/>.
    /// Inside of <see cref="Details.Collect"/> they run one after the other.
    /// One thread at a time can use it.
    /// </summary>
    public sealed unsafe partial class GpuMany : IDisposable
    {
        /// <summary>Calls of one operation.</summary>
        private sealed class Group
        {
            public Group(BatchHandle batch) => Batch = batch;
            public readonly BatchHandle Batch;
            public readonly List<Action<IntPtr>> Results = new List<Action<IntPtr>>();
            public int Kind;
        }

        private readonly Gpu gpu;
        private readonly Dictionary<string, Group> groups = new Dictionary<string, Group>();
        private readonly Call call = new Call(true, false);

        internal GpuMany(Gpu gpu)
        {
            this.gpu = gpu;
            Kept = new GpuManyKept(this);
        }

        /// <summary>The same calls with results that stay on the GPU.</summary>
        public GpuManyKept Kept { get; }

        /// <summary>For one more call: where the arguments go, and the batch.</summary>
        internal CraterGpuBatch* Batch(string operation, int kind, out Call arguments)
        {
            string key = kind + operation;
            if (!groups.TryGetValue(key, out Group? group))
            {
                CraterGpuBatch* made;
                Call.Check(Native.crater_gpu_batch_new(call.Use(gpu), &made));
                group = new Group(new BatchHandle(made)) { Kind = kind };
                groups[key] = group;
            }
            arguments = call;
            return (CraterGpuBatch*)group.Batch.DangerousGetHandle();
        }

        internal Pending<T> Added<T>(string operation, int kind, Func<IntPtr, T> make)
        {
            var pending = new Pending<T>();
            groups[kind + operation].Results.Add(own => pending.Set(make(own)));
            return pending;
        }

        /// <summary>
        /// Runs all calls that were added. After that you can add new ones. The
        /// first error ends everything.
        /// </summary>
        public void Run()
        {
            try
            {
                foreach (Group group in groups.Values) Finish(group);
            }
            finally
            {
                Clear();
            }
        }

        private static void Finish(Group group)
        {
            var batch = (CraterGpuBatch*)group.Batch.DangerousGetHandle();
            var found = new IntPtr[group.Results.Count];
            fixed (IntPtr* own = found)
            {
                var count = (nuint)found.Length;
                Call.Check(group.Kind switch
                {
                    0 => Native.crater_gpu_batch_run(batch, (CraterResult**)own, count),
                    1 => Native.crater_gpu_batch_keep(batch, (CraterGpuMesh**)own, null, count),
                    _ => Native.crater_gpu_batch_keep(batch, null, (CraterGpuResult**)own, count),
                });
            }
            for (int i = 0; i < found.Length; i++) group.Results[i](found[i]);
        }

        /// <summary>The same in the background. Add nothing before it is over.</summary>
        public Task RunAsync(CancellationToken cancel = default)
        {
            Details.ForbidLater();
            return cancel.IsCancellationRequested ? Task.FromCanceled(cancel) : Task.Run(Run);
        }

        private void Clear()
        {
            foreach (Group group in groups.Values) group.Batch.Dispose();
            groups.Clear();
            call.Dispose();
        }

        /// <summary>Forgets all calls that did not run. The results stay.</summary>
        public void Dispose() => Clear();
    }

    /// <summary>Calls of a <see cref="GpuMany"/> with results that stay on the GPU.</summary>
    public sealed unsafe partial class GpuManyKept
    {
        private readonly GpuMany many;

        internal GpuManyKept(GpuMany many) => this.many = many;
    }
}
