using System;
using System.Collections.Generic;
using System.Linq;
using Crater.Reports;

namespace Crater
{
    /// <summary>
    /// What the engine tells about one operation: where each triangle and
    /// vertex of the result comes from, and its reports.
    /// </summary>
    public sealed unsafe class Details
    {
        [ThreadStatic] private static bool isCollecting;

        private Details(Reader from)
        {
            Operation = from.Field("operation").Text();
            Sources = from.Field("sources").List(r => r.Maybe(own => new Source(own)));
            Reports = from.Field("reports").List(r => new Told(r));
        }

        /// <summary>
        /// Runs your work, and returns the details of every operation in it.
        /// </summary>
        /// <remarks>
        /// The operations take longer meanwhile. On the GPU a report can differ
        /// from the one on the CPU, and a few operations have none there. A
        /// <see cref="GpuMesh"/> cannot go into an operation here: copy it with
        /// <see cref="GpuMesh.ToMesh"/> first. A <see cref="GpuPreview"/> tells
        /// nothing. Only this thread counts, so the Async methods throw in here.
        /// </remarks>
        public static IReadOnlyList<Details> Collect(Action work)
        {
            if (work is null) throw new ArgumentNullException(nameof(work));
            if (isCollecting) throw new InvalidOperationException("Details.Collect runs already on this thread");
            Call.Check(Native.crater_details_start());
            isCollecting = true;
            CraterResult* found = null;
            bool isDone = false;
            try
            {
                work();
                isDone = true;
            }
            finally
            {
                isCollecting = false;
                CraterStatus status = Native.crater_details_finish(&found);
                if (isDone) Call.Check(status);
                else Native.crater_result_free(found);
            }
            return Reader.Read(found, r => r.List(own => new Details(own)));
        }

        internal static void ForbidLater()
        {
            if (isCollecting) throw new InvalidOperationException("Details.Collect only sees the operations of its own thread. Call the normal method in there, without Async");
        }

        /// <summary>
        /// The name of the operation. <c>SliceLayers</c> is a <c>slice</c> here,
        /// and both Minkowski methods are <c>minkowski</c>.
        /// </summary>
        public string Operation { get; }

        /// <summary>
        /// One for each mesh in the result, in its order, and null for an empty
        /// part. The list is empty where nothing in the result comes from a
        /// triangle of yours.
        /// </summary>
        public IReadOnlyList<Source?> Sources { get; }

        /// <summary>In the order of the work.</summary>
        public IReadOnlyList<Told> Reports { get; }

        /// <summary>The only one of <see cref="Sources"/>.</summary>
        public Source Source => Sources.Count == 1 && Sources[0] is Source own
            ? own
            : throw new InvalidOperationException($"{Operation} has {Sources.Count} sources, so look into the list");

        /// <summary>The first report of this class.</summary>
        public T Report<T>() where T : Report
        {
            foreach (Told one in Reports)
            {
                if (one.Report is T found) return found;
            }
            string known = Reports.Count == 0 ? "none" : string.Join(", ", Reports.Select(one => one.Report.Type));
            throw new InvalidOperationException($"{Operation} has no {typeof(T).Name}. Its reports: {known}");
        }
    }

    /// <summary>A report, and what the numbers in it mean.</summary>
    public sealed class Told
    {
        internal Told(Reader from)
        {
            Report = Reports.Report.Read(from.Field("report"));
            Inputs = from.Field("inputs").List(r => new Numbering(r));
            Vertices = from.Field("vertices").Maybe(r => r.Values<uint>());
        }

        /// <summary>The report.</summary>
        public Report Report { get; }
        /// <summary>For each mesh that the report is about.</summary>
        public IReadOnlyList<Numbering> Inputs { get; }
        /// <summary>For each vertex of the result the one in the report. Null when they are the same.</summary>
        public Values<uint>? Vertices { get; }
    }

    /// <summary>
    /// What the numbers in a report mean for one of your meshes. The engine
    /// often works on a copy without doubled vertices and without triangles
    /// that have no area, and its reports count in that copy.
    /// </summary>
    public sealed class Numbering
    {
        internal Numbering(Reader from)
        {
            Triangles = from.Field("triangles").Maybe(r => r.Values<uint>());
            Vertices = from.Field("vertices").Maybe(r => r.Values<uint>());
            TriangleMeshes = from.Field("triangle_meshes").Maybe(r => r.Values<uint>());
            VertexMeshes = from.Field("vertex_meshes").Maybe(r => r.Values<uint>());
        }

        /// <summary>Your triangle for each one in the report. Null when they are the same.</summary>
        public Values<uint>? Triangles { get; }
        /// <summary>The same for vertices. <see cref="uint.MaxValue"/> stands for one that you do not have.</summary>
        public Values<uint>? Vertices { get; }
        /// <summary>The number of your mesh for each triangle, after an earlier step with several.</summary>
        public Values<uint>? TriangleMeshes { get; }
        /// <summary>The same for vertices.</summary>
        public Values<uint>? VertexMeshes { get; }
    }

    /// <summary>Where the parts of one mesh in a result come from.</summary>
    public sealed class Source
    {
        internal Source(Reader from)
        {
            Triangles = from.Field("triangles").Values<int>();
            Meshes = from.Field("meshes").Maybe(r => r.Values<uint>());
            Vertices = from.Field("vertices").Maybe(r => new VertexSources(r));
        }

        /// <summary>Your triangle for each one of the result, or -1 for a new one.</summary>
        public Values<int> Triangles { get; }
        /// <summary>The number of the mesh that it belongs to, where several went in.</summary>
        public Values<uint>? Meshes { get; }
        /// <summary>Null where the operation gives the vertices new places.</summary>
        public VertexSources? Vertices { get; }
    }

    /// <summary>Where each vertex of a result was on the surface of what you passed.</summary>
    public sealed class VertexSources
    {
        internal VertexSources(Reader from)
        {
            Vertices = from.Field("vertices").Values<int>();
            Triangles = from.Field("triangles").Values<int>();
            Weights = from.Field("weights").Values<System.Numerics.Vector3>();
            Meshes = from.Field("meshes").Maybe(r => r.Values<uint>());
        }

        /// <summary>Your vertex, or -1 for a new one.</summary>
        public Values<int> Vertices { get; }
        /// <summary>Your triangle that it lies on, or -1.</summary>
        public Values<int> Triangles { get; }
        /// <summary>How much each corner of that triangle counts.</summary>
        public Values<System.Numerics.Vector3> Weights { get; }
        /// <summary>The number of the mesh that these belong to, where several went in.</summary>
        public Values<uint>? Meshes { get; }
    }
}
