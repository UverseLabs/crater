param(
    [Parameter(Mandatory=$true)][string]$Probe,
    [Parameter(Mandatory=$true)][string]$OutputDirectory
)
# Reproducible diagnostic witnesses, not benchmark inputs or certification.
# Bits below come from the four recorded Trueform Giant refit probes; source
# IDs and input digests remain in provenance after compact local remapping.
$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
$Probe = (Resolve-Path -LiteralPath $Probe).Path
if (Test-Path -LiteralPath $OutputDirectory) { throw 'Use a new output directory; existing results are never overwritten.' }
$destination = (New-Item -ItemType Directory -Path $OutputDirectory).FullName
$revision = '2c2c6b09b4f1ccf6c39d8ae70e454540db6ee143'
$cases = @(
    [pscustomobject]@{
        Name='giant-1pct-1000-f74-r3441'; SourceInput='giant-1pct-1000.bcr'; SourceFrame=74; SourceRay=3441
        SourceSha256='604d482b71c34c13a2dddc61028b92532e8b4fc2f19c918b3058b38d98407770'
        OriginalTriangleIds=@(1451096,1451097); OriginalVertexIds=@(724973,724974,726126,726125)
        VertexBits=[uint32[]]@(3200894168,3189022872,1063601918,3200958302,3189115003,1063604988,3201053292,3189202566,1063560500,3200878806,3189194437,1063584463)
        TriangleIndices=[uint32[]]@(0,1,2,0,2,3)
        RayBits=[uint32[]]@(3218483799,3185238176,1075511741,1059326790,3165007029,3208935195,1089216668)
        ExpectedF64Triangle=1; ExpectedF64Distance=1.9912281118379789; OutsideTriangle=0
    },
    [pscustomobject]@{
        Name='giant-1pct-1000-f152-r3946'; SourceInput='giant-1pct-1000.bcr'; SourceFrame=152; SourceRay=3946
        SourceSha256='604d482b71c34c13a2dddc61028b92532e8b4fc2f19c918b3058b38d98407770'
        OriginalTriangleIds=@(1670090,1670091); OriginalVertexIds=@(834470,834471,835623,835622)
        VertexBits=[uint32[]]@(3205931179,3200475653,1059709240,3205983054,3200587212,1059706312,3206010396,3200596155,1059676024,3205916231,3200552410,1059692382)
        TriangleIndices=[uint32[]]@(0,1,2,0,2,3)
        RayBits=[uint32[]]@(3216083362,3217000570,1074272935,1053489682,1057884222,3208331333,1089216668)
        ExpectedF64Triangle=1; ExpectedF64Distance=2.002848314904348; OutsideTriangle=0
    },
    [pscustomobject]@{
        Name='giant-bp1000-30-f1-r3525'; SourceInput='giant-bp1000-30.bcr'; SourceFrame=1; SourceRay=3525
        SourceSha256='20199d0692a1f789787219580e222f53927a68b506811dc0aff25467e9bb5a62'
        OriginalTriangleIds=@(1578380); OriginalVertexIds=@(788615,788616,789768)
        VertexBits=[uint32[]]@(3212084202,3198250267,3200538455,3212003136,3198307745,3200676440,3212057870,3198359383,3200720408)
        TriangleIndices=[uint32[]]@(0,1,2)
        RayBits=[uint32[]]@(3224310326,3209829027,3206612755,1064585860,1049230374,1040484897,1089216668)
        ExpectedF64Triangle=0; ExpectedF64Distance=1.8690992307909164; OutsideTriangle=$null
    },
    [pscustomobject]@{
        Name='giant-bp1000-30-f16-r1878'; SourceInput='giant-bp1000-30.bcr'; SourceFrame=16; SourceRay=1878
        SourceSha256='20199d0692a1f789787219580e222f53927a68b506811dc0aff25467e9bb5a62'
        OriginalTriangleIds=@(1771337); OriginalVertexIds=@(885093,886246,886245)
        VertexBits=[uint32[]]@(3198068409,3204338138,1061944397,3198177924,3204385421,1061870094,3198142954,3204415962,1061981466)
        TriangleIndices=[uint32[]]@(0,1,2)
        RayBits=[uint32[]]@(3214555364,3217450294,1074583204,1055427905,1057544814,3208016530,1089216668)
        ExpectedF64Triangle=0; ExpectedF64Distance=1.9697738828193836; OutsideTriangle=$null
    }
)
function Assert-Grazing([bool]$Condition, [string]$Message) { if (-not $Condition) { throw $Message } }
function Float-Bits($Value) { return [BitConverter]::ToUInt32([BitConverter]::GetBytes([single]$Value), 0) }
function Float-Value([uint32]$Bits) { return [BitConverter]::ToSingle([BitConverter]::GetBytes($Bits), 0) }
function Assert-F64($Actual, [double]$Expected, [string]$Label) {
    Assert-Grazing ($null -ne $Actual) "$Label is null"
    $value = [double]$Actual
    Assert-Grazing (-not [double]::IsNaN($value) -and -not [double]::IsInfinity($value) -and [Math]::Abs($value - $Expected) -le 1e-12) "$Label differs: $value versus $Expected"
}
function Write-Witness($Case, [string]$Path) {
    $vertexCount = [int]($Case.VertexBits.Count / 3)
    $triangleCount = [int]($Case.TriangleIndices.Count / 3)
    Assert-Grazing ($vertexCount -eq $Case.OriginalVertexIds.Count -and $triangleCount -eq $Case.OriginalTriangleIds.Count) 'Bad witness counts'
    $stream = [IO.File]::Open($Path, [IO.FileMode]::CreateNew, [IO.FileAccess]::Write)
    $writer = [IO.BinaryWriter]::new($stream)
    try {
        $writer.Write([Text.Encoding]::ASCII.GetBytes('BCREFIT1'))
        $writer.Write([uint32]($vertexCount + 1))
        $writer.Write([uint32]$triangleCount)
        $writer.Write([uint32]1) # One original normalized ray; no renormalization.
        $writer.Write([uint32]3)
        foreach ($bits in $Case.VertexBits) { $writer.Write([uint32]$bits) }
        foreach ($axis in 0..2) { $writer.Write([single]32.0) } # Isolated vertex only.
        foreach ($vertex in $Case.TriangleIndices) { $writer.Write([uint32]$vertex) }
        foreach ($bits in $Case.RayBits) { $writer.Write([uint32]$bits) }
        for ($frame = 0; $frame -lt 3; ++$frame) {
            $writer.Write([uint32]1)
            $writer.Write([uint32]$vertexCount)
            $writer.Write([single]32.0); $writer.Write([single]32.0)
            $writer.Write([single](33 + $frame))
        }
    } finally { $writer.Dispose(); $stream.Dispose() }
}
$manifest = [Collections.Generic.List[object]]::new()
foreach ($case in $cases) {
    $inputPath = Join-Path $destination ($case.Name + '.bcr')
    Write-Witness $case $inputPath
    $inputHash = (Get-FileHash -LiteralPath $inputPath -Algorithm SHA256).Hash.ToLowerInvariant()
    $manifest.Add([pscustomobject]@{
        witness=$case.Name; witness_input_sha256=$inputHash; source_input=$case.SourceInput
        source_input_sha256=$case.SourceSha256; source_frame=$case.SourceFrame; source_ray=$case.SourceRay
        source_probe=('trueform-probe-' + $case.Name + '.json'); source_revision=$revision
        original_triangle_ids=$case.OriginalTriangleIds; original_vertex_ids=$case.OriginalVertexIds
        vertex_bits=$case.VertexBits; triangle_indices=$case.TriangleIndices; ray_bits=$case.RayBits
        expected_f64_triangle=$case.ExpectedF64Triangle; expected_f64_distance=$case.ExpectedF64Distance
        outside_triangle=$case.OutsideTriangle; purpose='diagnostic-only; static facets with isolated-vertex updates; no performance claims'
    })
    $previousF32Bits = $null
    for ($frame = 0; $frame -lt 3; ++$frame) {
        $arguments = @($inputPath, [string]$frame, '0', '4') + @(0..($case.OriginalTriangleIds.Count - 1) | ForEach-Object { [string]$_ })
        $oldPreference = $ErrorActionPreference
        $ErrorActionPreference = 'Continue'
        try { $lines = @(& $Probe @arguments 2>&1); $exitCode = $LASTEXITCODE }
        finally { $ErrorActionPreference = $oldPreference }
        $text = ($lines | ForEach-Object { $_.ToString() }) -join "`n"
        Assert-Grazing ($exitCode -eq 0) "Probe failed for $($case.Name): $text"
        [IO.File]::WriteAllText((Join-Path $destination ($case.Name + '-f' + $frame + '.probe.json')), $text, [Text.UTF8Encoding]::new($false))
        $record = $text | ConvertFrom-Json
        $label = "$($case.Name), frame $frame"
        Assert-Grazing ($record.schema -eq 'trueform-refit-probe-v1' -and $record.library_revision -eq $revision) "$label schema/pin mismatch"
        Assert-Grazing ($record.input_sha256 -eq $inputHash -and $record.frame -eq $frame -and $record.ray -eq 0) "$label input/frame/ray mismatch"
        for ($axis = 0; $axis -lt 3; ++$axis) {
            Assert-Grazing ((Float-Bits $record.ray_origin[$axis]) -eq $case.RayBits[$axis]) "$label origin bits changed"
            Assert-Grazing ((Float-Bits $record.ray_direction[$axis]) -eq $case.RayBits[$axis + 3]) "$label direction bits changed"
        }
        Assert-Grazing ((Float-Bits $record.ray_maximum) -eq $case.RayBits[6]) "$label maximum bits changed"
        $incremental = $record.incremental_f32; $fresh = $record.fresh_f32; $double = $record.fresh_f64
        Assert-Grazing ($incremental.present -and $fresh.present -and $double.present) "$label missing known hit"
        Assert-Grazing ($incremental.triangle -eq $fresh.triangle -and (Float-Bits $incremental.distance) -eq (Float-Bits $fresh.distance)) "$label stale/incremental f32 disagreement"
        for ($axis = 0; $axis -lt 3; ++$axis) {
            Assert-Grazing ((Float-Bits $incremental.point[$axis]) -eq (Float-Bits $fresh.point[$axis])) "$label f32 hit-point disagreement"
        }
        $f32Bits = Float-Bits $fresh.distance
        if ($null -ne $previousF32Bits) { Assert-Grazing ($f32Bits -eq $previousF32Bits) "$label isolated edit changed static-facet result" }
        $previousF32Bits = $f32Bits
        Assert-Grazing ($double.triangle -eq $case.ExpectedF64Triangle) "$label wrong f64 facet"
        Assert-F64 $double.distance $case.ExpectedF64Distance "$label f64 distance"
        for ($axis = 0; $axis -lt 3; ++$axis) {
            $expectedPoint = [double](Float-Value $case.RayBits[$axis]) + $case.ExpectedF64Distance * [double](Float-Value $case.RayBits[$axis + 3])
            Assert-F64 $double.point[$axis] $expectedPoint "$label f64 point"
        }
        $facets = @{}
        foreach ($facet in $record.facets) {
            $id = [int]$facet.triangle
            Assert-Grazing ($id -ge 0 -and $id -lt $case.OriginalTriangleIds.Count -and -not $facets.ContainsKey($id)) "$label unexpected/duplicate facet"
            $facets[$id] = $facet
            for ($corner = 0; $corner -lt 3; ++$corner) {
                $vertex = [int]$case.TriangleIndices[3 * $id + $corner]
                Assert-Grazing ($facet.vertex_ids[$corner] -eq $vertex) "$label changed facet connectivity"
                for ($axis = 0; $axis -lt 3; ++$axis) {
                    Assert-Grazing ([uint64]$facet.vertex_bits[$corner][$axis] -eq [uint64]$case.VertexBits[3 * $vertex + $axis]) "$label changed facet coordinates"
                }
            }
        }
        Assert-Grazing ($facets.Count -eq $case.OriginalTriangleIds.Count) "$label missing requested facets"
        $valid = $facets[[int]$case.ExpectedF64Triangle]
        Assert-Grazing ($valid.native_f64.present -and $valid.independent_f64.inside) "$label f64 hit is not inside its facet"
        Assert-F64 $valid.native_f64.distance $case.ExpectedF64Distance "$label direct f64 distance"
        Assert-F64 $valid.independent_f64.t $case.ExpectedF64Distance "$label independent f64 distance"
        if ($null -ne $case.OutsideTriangle) {
            $outside = $facets[[int]$case.OutsideTriangle]
            Assert-Grazing ($outside.native_f32.present -and -not $outside.native_f64.present) "$label expected f32 acceptance/f64 rejection witness absent"
            Assert-Grazing ($null -ne $outside.independent_f64 -and -not $outside.independent_f64.inside -and $outside.independent_f64.w -lt 0) "$label outside-facet barycentric witness absent"
            Assert-Grazing ($fresh.triangle -eq $case.OutsideTriangle) "$label expected early outside-facet f32 hit absent"
        }
    }
}
[IO.File]::WriteAllText((Join-Path $destination 'provenance.json'), ($manifest.ToArray() | ConvertTo-Json -Depth 8), [Text.UTF8Encoding]::new($false))
Write-Output "Four grazing witnesses passed across 12 frozen-frame probes. Fixtures, raw diagnostics and provenance retained in $destination. No performance or general exactness certification."
