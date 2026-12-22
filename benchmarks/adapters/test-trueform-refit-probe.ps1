param(
    [Parameter(Mandatory=$true)][string]$Probe,
    [Parameter(Mandatory=$true)][string]$InputDirectory
)
# Diagnostic smoke checks only. Uses the four existing generate-case inputs;
# does not create performance rows, regenerate fixtures, or certify a library.
$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
$Probe = (Resolve-Path -LiteralPath $Probe).Path
$InputDirectory = (Resolve-Path -LiteralPath $InputDirectory).Path
function Assert-Probe([bool]$Condition, [string]$Message) {
    if (-not $Condition) { throw $Message }
}
function Assert-Near($Actual, [double]$Expected, [string]$Label) {
    Assert-Probe ($null -ne $Actual) "$Label is missing/null"
    $value = [double]$Actual
    Assert-Probe (-not [double]::IsNaN($value) -and -not [double]::IsInfinity($value) -and [Math]::Abs($value - $Expected) -le 1e-6) "$Label differs: $value versus $Expected"
}
function Invoke-Probe([string[]]$Arguments, [bool]$ExpectSuccess = $true) {
    # Windows PowerShell turns native stderr into ErrorRecord objects. Capture
    # those for intentional CLI rejections without aborting before exit checks.
    $previousPreference = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        $lines = @(& $Probe @Arguments 2>&1)
        $exitCode = $LASTEXITCODE
    } finally { $ErrorActionPreference = $previousPreference }
    $text = ($lines | ForEach-Object { $_.ToString() }) -join "`n"
    if (-not $ExpectSuccess) {
        Assert-Probe ($exitCode -ne 0) "Invalid CLI unexpectedly succeeded: $Arguments"
        Assert-Probe (-not [string]::IsNullOrWhiteSpace($text)) 'CLI rejection omitted diagnostics'
        return
    }
    Assert-Probe ($exitCode -eq 0) "Probe failed ($exitCode): $text"
    return ($text | ConvertFrom-Json)
}
function Read-AnalyticalInput([string]$Path) {
    $stream = [IO.File]::OpenRead($Path)
    $reader = [IO.BinaryReader]::new($stream)
    try {
        Assert-Probe ([Text.Encoding]::ASCII.GetString($reader.ReadBytes(8)) -eq 'BCREFIT1') 'Bad analytical input magic'
        $vertexCount = $reader.ReadUInt32()
        $triangleCount = $reader.ReadUInt32()
        $rayCount = $reader.ReadUInt32()
        $frameCount = $reader.ReadUInt32()
        Assert-Probe ($vertexCount -le 100 -and $triangleCount -le 100 -and $rayCount -le 10 -and $frameCount -le 6) 'Expected small existing analytical fixtures'
        $points = [object[]]::new($vertexCount)
        for ($vertex = 0; $vertex -lt $vertexCount; ++$vertex) {
            $points[$vertex] = @($reader.ReadUInt32(), $reader.ReadUInt32(), $reader.ReadUInt32())
        }
        $triangles = [object[]]::new($triangleCount)
        for ($triangle = 0; $triangle -lt $triangleCount; ++$triangle) {
            $triangles[$triangle] = @($reader.ReadUInt32(), $reader.ReadUInt32(), $reader.ReadUInt32())
        }
        $rays = [object[]]::new($rayCount)
        for ($ray = 0; $ray -lt $rayCount; ++$ray) {
            $rays[$ray] = [pscustomobject]@{
                Origin = @($reader.ReadSingle(), $reader.ReadSingle(), $reader.ReadSingle())
                Direction = @($reader.ReadSingle(), $reader.ReadSingle(), $reader.ReadSingle())
                Maximum = $reader.ReadSingle()
            }
        }
        $frames = [object[]]::new($frameCount)
        for ($frame = 0; $frame -lt $frameCount; ++$frame) {
            $count = $reader.ReadUInt32()
            for ($edit = 0; $edit -lt $count; ++$edit) {
                $vertex = $reader.ReadUInt32()
                $points[$vertex] = @($reader.ReadUInt32(), $reader.ReadUInt32(), $reader.ReadUInt32())
            }
            # Point arrays are replaced, never mutated; outer cloning freezes
            # each requested frame independently of subsequent input edits.
            $frames[$frame] = $points.Clone()
        }
        Assert-Probe ($stream.Position -eq $stream.Length) 'Unexpected trailing analytical input bytes'
        return [pscustomobject]@{ Triangles = $triangles; Rays = $rays; Frames = $frames }
    } finally { $reader.Dispose(); $stream.Dispose() }
}
$boxRows = @('2 3 2 - - 7.5', '3 3 2 - - -', '3 2 2 2 - -', '4 2 - 2 - -', '4 3 - - - -')
$soupRows = @('4 4 5 - 7.5 - - - -', '5 5 5 - - - - - -', '5 5 3 - - 7.5 - - -', '6 6 3 - - 7.5 7.5 - -', '6 6 5 - - - 7.5 - -', '6 6 5 - - - 7.5 - -')
$checked = 0
foreach ($fixture in @('box', 'box-padded', 'soup', 'soup-padded')) {
    $inputPath = (Resolve-Path -LiteralPath (Join-Path $InputDirectory "$fixture.bcr")).Path
    $inputHash = (Get-FileHash -LiteralPath $inputPath -Algorithm SHA256).Hash.ToLowerInvariant()
    $data = Read-AnalyticalInput $inputPath
    $rows = if ($fixture.StartsWith('box')) { $boxRows } else { $soupRows }
    Assert-Probe ($data.Frames.Count -eq $rows.Count) "Unexpected $fixture frame count"
    $extras = @('0', '2', '3', '4', [string]($data.Triangles.Count - 1))
    for ($frame = 0; $frame -lt $rows.Count; ++$frame) {
        $distances = $rows[$frame].Split(' ')
        if ($fixture -eq 'soup-padded') { $distances[8] = '6' }
        Assert-Probe ($data.Rays.Count -eq $distances.Count) "Unexpected $fixture ray count"
        for ($ray = 0; $ray -lt $distances.Count; ++$ray) {
            $label = "$fixture frame=$frame ray=$ray"
            $record = Invoke-Probe (@($inputPath, [string]$frame, [string]$ray, '4') + $extras)
            Assert-Probe ($record.schema -eq 'trueform-refit-probe-v1') "$label schema mismatch"
            Assert-Probe ($record.frame -eq $frame -and $record.ray -eq $ray) "$label index mismatch"
            Assert-Probe ($record.input_sha256 -eq $inputHash) "$label incomplete/wrong input hash"
            Assert-Probe ($record.library_revision -eq '2c2c6b09b4f1ccf6c39d8ae70e454540db6ee143') "$label unexpected source pin"
            Assert-Probe ($record.purpose -match 'diagnostic-only') "$label missing diagnostic scope"
            $expectedHit = $distances[$ray] -ne '-'
            $expectedDistance = if ($expectedHit) { [double]::Parse($distances[$ray], [Globalization.CultureInfo]::InvariantCulture) } else { 0.0 }
            $query = $data.Rays[$ray]
            Assert-Near $record.ray_maximum $query.Maximum "$label ray maximum"
            for ($axis = 0; $axis -lt 3; ++$axis) {
                Assert-Near $record.ray_origin[$axis] $query.Origin[$axis] "$label ray origin"
                Assert-Near $record.ray_direction[$axis] $query.Direction[$axis] "$label ray direction"
            }
            $facetsById = @{}
            foreach ($facet in $record.facets) {
                $id = [int]$facet.triangle
                Assert-Probe ($id -ge 0 -and $id -lt $data.Triangles.Count -and -not $facetsById.ContainsKey($id)) "$label invalid/duplicate facet"
                $facetsById[$id] = $facet
                Assert-Probe ($facet.vertex_ids.Count -eq 3 -and $facet.vertex_bits.Count -eq 3) "$label facet shape"
                for ($corner = 0; $corner -lt 3; ++$corner) {
                    $vertex = [int]$data.Triangles[$id][$corner]
                    Assert-Probe ($facet.vertex_ids[$corner] -eq $vertex) "$label facet $id wrong vertex ID"
                    Assert-Probe ($facet.vertex_bits[$corner].Count -eq 3) "$label facet bit shape"
                    for ($axis = 0; $axis -lt 3; ++$axis) {
                        Assert-Probe ([uint64]$facet.vertex_bits[$corner][$axis] -eq [uint64]$data.Frames[$frame][$vertex][$axis]) "$label facet $id stale/changed vertex bits"
                    }
                }
                $independent = $facet.independent_f64
                $inside = $null -ne $independent -and $independent.inside
                foreach ($native in @($facet.native_f32, $facet.native_f64)) {
                    Assert-Probe ($native.present -is [bool] -and $native.present -eq $inside) "$label facet $id analytical primitive disagreement"
                    Assert-Probe (($native.status -eq 1) -eq $native.present) "$label facet $id status/presence mismatch"
                    if ($native.present) { Assert-Near $native.distance $independent.t "$label facet $id primitive t" }
                }
                if ($null -ne $independent) {
                    Assert-Near ([double]$independent.u + [double]$independent.v + [double]$independent.w) 1.0 "$label barycentric sum"
                }
            }
            foreach ($extra in $extras) { Assert-Probe ($facetsById.ContainsKey([int]$extra)) "$label omitted requested facet" }
            foreach ($lane in @('incremental_f32', 'fresh_f32', 'fresh_f64')) {
                $hit = $record.$lane
                Assert-Probe ($hit.present -is [bool] -and $hit.present -eq $expectedHit) "$label $lane analytical hit/miss mismatch"
                if ($expectedHit) {
                    Assert-Near $hit.distance $expectedDistance "$label $lane distance"
                    Assert-Probe ($hit.point.Count -eq 3 -and $facetsById.ContainsKey([int]$hit.triangle)) "$label $lane missing hit facet/point"
                    $facet = $facetsById[[int]$hit.triangle]
                    $primitive = if ($lane -eq 'fresh_f64') { $facet.native_f64 } else { $facet.native_f32 }
                    Assert-Probe $primitive.present "$label $lane tree hit fails direct primitive test"
                    Assert-Near $primitive.distance $expectedDistance "$label $lane direct distance"
                    for ($axis = 0; $axis -lt 3; ++$axis) {
                        Assert-Near $hit.point[$axis] ([double]$query.Origin[$axis] + $expectedDistance * [double]$query.Direction[$axis]) "$label $lane point"
                    }
                }
            }
            ++$checked
        }
    }
}
$boxPath = (Resolve-Path -LiteralPath (Join-Path $InputDirectory 'box.bcr')).Path
foreach ($invalid in @(
    @($boxPath, '5', '0', '4'), @($boxPath, '0', '6', '4'),
    @($boxPath, '-1', '0', '4'), @($boxPath, '4294967296', '0', '4'),
    @($boxPath, '0', '-1', '4'), @($boxPath, '0', 'x', '4'),
    @($boxPath, '0', '0', '0'), @($boxPath, '0', '0', '1025'),
    @($boxPath, '0', '0', '4', '12'), @($boxPath, '0', '0', '4', '-1')
)) { Invoke-Probe $invalid $false }
Write-Output "Trueform probe smoke checks passed: $checked analytical frame/ray cases plus invalid CLI indices. Diagnostic evidence only; not benchmark certification."
