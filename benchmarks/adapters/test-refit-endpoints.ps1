param(
    [Parameter(Mandatory=$true)][string]$BoolCompute,
    [Parameter(Mandatory=$true)][string]$Trueform,
    [Parameter(Mandatory=$true)][string]$MeshLib,
    [Parameter(Mandatory=$true)][string]$OutputDirectory,
    [string]$TrueformF64,
    [string]$MeshLibF64
)
# Separate native-contract diagnostic: do not count a documented MeshLib
# endpoint mismatch as a pass of the inclusive BoolCompute replay contract.
# No input snapping, interval expansion, or numerical tolerance is used.
$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
$lanes = @(
    [pscustomobject]@{ Name='boolcompute'; Path=(Resolve-Path -LiteralPath $BoolCompute).Path; Strict=$false },
    [pscustomobject]@{ Name='trueform-f32'; Path=(Resolve-Path -LiteralPath $Trueform).Path; Strict=$false },
    [pscustomobject]@{ Name='meshlib-f32'; Path=(Resolve-Path -LiteralPath $MeshLib).Path; Strict=$true }
)
if ($TrueformF64) { $lanes += [pscustomobject]@{ Name='trueform-f64'; Path=(Resolve-Path -LiteralPath $TrueformF64).Path; Strict=$false } }
if ($MeshLibF64) { $lanes += [pscustomobject]@{ Name='meshlib-f64'; Path=(Resolve-Path -LiteralPath $MeshLibF64).Path; Strict=$true } }
if (Test-Path -LiteralPath $OutputDirectory) { throw 'Use a new output directory; existing results are never overwritten.' }
$destination = (New-Item -ItemType Directory -Path $OutputDirectory).FullName
$previousThreads = $env:RAYON_NUM_THREADS
$env:RAYON_NUM_THREADS = '4'
function Invoke-Checked([string]$Executable, [string[]]$Arguments) {
    & $Executable @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Executable failed with exit code $LASTEXITCODE" }
}
function Float-Bits([single]$Value) {
    return [BitConverter]::ToUInt32([BitConverter]::GetBytes($Value), 0)
}
function Assert-ExactHitValue([single]$Actual, [single]$Expected, [string]$Context) {
    # A hit at zero may legitimately return either signed zero. Nonzero
    # distances/coordinates must match bits, not an expanded tolerance.
    if ($Expected -eq 0 -and $Actual -eq 0) { return }
    if ((Float-Bits $Actual) -ne (Float-Bits $Expected)) { throw "$Context : $Actual != $Expected" }
}
try {
    $inputPath = Join-Path $destination 'endpoints.bcr'
    Invoke-Checked $lanes[0].Path @('generate-case', 'endpoints', $inputPath)
    $inputHash = (Get-FileHash -LiteralPath $inputPath -Algorithm SHA256).Hash.ToLowerInvariant()
    $delta = [BitConverter]::ToSingle([BitConverter]::GetBytes([uint32]0x35800000), 0)
    $beyond = [BitConverter]::ToSingle([BitConverter]::GetBytes([uint32]0x41000001), 0)
    $origins = [single[]]@(0, -8, -4, $delta, -$beyond, (1 + $delta), -7, 1)
    $planeHeights = [single[]]@(0, 1, 0)
    # Independently check serialized fixture bits before testing any output.
    $reader = [IO.BinaryReader]::new([IO.File]::OpenRead($inputPath))
    try {
        if ([Text.Encoding]::ASCII.GetString($reader.ReadBytes(8)) -ne 'BCREFIT1') { throw 'Bad input magic.' }
        foreach ($count in @(3, 1, 8, 3)) { if ($reader.ReadUInt32() -ne $count) { throw 'Wrong input dimensions.' } }
        foreach ($value in [single[]]@(-2,-2,-1, 2,-2,-1, 0,2,-1)) {
            if ($reader.ReadUInt32() -ne (Float-Bits $value)) { throw 'Changed source vertex bits.' }
        }
        foreach ($id in @(0,1,2)) { if ($reader.ReadUInt32() -ne $id) { throw 'Changed source connectivity.' } }
        foreach ($origin in $origins) {
            foreach ($value in [single[]]@(0,0,$origin, 0,0,1, 8)) {
                if ($reader.ReadUInt32() -ne (Float-Bits $value)) { throw 'Changed ray bits or maximum.' }
            }
        }
        foreach ($height in $planeHeights) {
            if ($reader.ReadUInt32() -ne 3) { throw 'Wrong edit count.' }
            for ($vertex=0; $vertex -lt 3; ++$vertex) {
                if ($reader.ReadUInt32() -ne $vertex) { throw 'Wrong updated vertex.' }
                $xy = switch ($vertex) { 0 { @(-2,-2) }; 1 { @(2,-2) }; 2 { @(0,2) } }
                foreach ($value in [single[]]@($xy[0],$xy[1],$height)) {
                    if ($reader.ReadUInt32() -ne (Float-Bits $value)) { throw 'Changed edit bits.' }
                }
            }
        }
        if ($reader.BaseStream.Position -ne $reader.BaseStream.Length) { throw 'Trailing input bytes.' }
    } finally { $reader.Dispose() }
    $inclusiveOutputs = @()
    $summary = @()
    foreach ($lane in $lanes) {
        $output = Join-Path $destination "$($lane.Name).bch"
        $report = Join-Path $destination "$($lane.Name).json"
        $arguments = if ($lane.Name -eq 'boolcompute') { @('run',$inputPath,$output,$report) } else { @($inputPath,$output,$report,'4') }
        Invoke-Checked $lane.Path $arguments
        $record = Get-Content -LiteralPath $report -Raw | ConvertFrom-Json
        $outputHash = (Get-FileHash -LiteralPath $output -Algorithm SHA256).Hash.ToLowerInvariant()
        if ($record.input_sha256 -ne $inputHash -or $record.output_sha256 -ne $outputHash) { throw 'Reported digest mismatch.' }
        if ($record.result_cache_hits -ne 0) { throw 'Unexpected exact-result cache hit.' }
        $library = ($lane.Name -split '-')[0]
        if ($record.schema -ne 'boolcompute-refit-development-v1' -or $record.library -ne $library -or $record.thread_budget -ne 4 -or $record.frames.Count -ne 3 -or $record.ray_count -ne 8) { throw 'Wrong lane identity or diagnostic scope.' }
        if ($library -ne 'boolcompute') {
            $scalar = switch ($lane.Name) {
                'trueform-f64' { 'f64' }
                'meshlib-f64' { 'f64-query/f32-mesh' }
                default { 'f32' }
            }
            if ($record.native_scalar -ne $scalar) { throw 'Wrong native precision variant.' }
        }
        $reader = [IO.BinaryReader]::new([IO.File]::OpenRead($output))
        $mismatches = 0
        try {
            if ([Text.Encoding]::ASCII.GetString($reader.ReadBytes(8)) -ne 'BCRHIT01') { throw 'Bad output magic.' }
            if ($reader.ReadUInt32() -ne 3 -or $reader.ReadUInt32() -ne 8) { throw 'Wrong output dimensions.' }
            for ($frame=0; $frame -lt 3; ++$frame) {
                if ($reader.ReadUInt32() -ne $frame) { throw 'Wrong output frame order.' }
                for ($ray=0; $ray -lt 8; ++$ray) {
                    $t = [double]$planeHeights[$frame] - [double]$origins[$ray]
                    $inclusiveHit = $t -ge 0 -and $t -le 8
                    $expectedHit = if ($lane.Strict) { $t -gt 0 -and $t -lt 8 } else { $inclusiveHit }
                    $flag = $reader.ReadUInt32()
                    if ($flag -gt 1 -or ([bool]$flag) -ne $expectedHit) { throw "$($lane.Name): wrong hit/miss at frame $frame ray $ray t=$t" }
                    if (([bool]$flag) -ne $inclusiveHit) { ++$mismatches }
                    $payload = [uint32[]]@($reader.ReadUInt32(),$reader.ReadUInt32(),$reader.ReadUInt32(),$reader.ReadUInt32())
                    if (-not $expectedHit) {
                        foreach ($bits in $payload) { if ($bits -ne 0) { throw 'Miss payload is not canonical zero.' } }
                    } else {
                        $expected = [single[]]@($t, 0, 0, $planeHeights[$frame])
                        for ($axis=0; $axis -lt 4; ++$axis) {
                            $actual = [BitConverter]::ToSingle([BitConverter]::GetBytes($payload[$axis]), 0)
                            Assert-ExactHitValue $actual $expected[$axis] "$($lane.Name), frame $frame, ray $ray, field $axis"
                        }
                    }
                }
            }
            if ($reader.BaseStream.Position -ne $reader.BaseStream.Length) { throw 'Trailing output bytes.' }
        } finally { $reader.Dispose() }
        $expectedMismatches = if ($lane.Strict) { 6 } else { 0 }
        if ($mismatches -ne $expectedMismatches) { throw 'Unexpected inclusive-contract mismatch count.' }
        if (-not $lane.Strict) { $inclusiveOutputs += $output }
        $summary += [pscustomobject]@{
            library=$lane.Name; input_sha256=$inputHash; output_sha256=$outputHash
            native_interval=$(if ($lane.Strict) { '(0,8)' } else { '[0,8]' })
            native_behavior_verified=$true; inclusive_contract_equivalent=(-not $lane.Strict)
            inclusive_hit_miss_mismatches=$mismatches
        }
    }
    # Keep the actual common replay oracle and its tolerances unchanged.
    # MeshLib is intentionally NOT certified by substituting its own contract.
    Invoke-Checked $lanes[0].Path (@('validate',$inputPath) + $inclusiveOutputs)
    $summary | ConvertTo-Json -Depth 4
    Write-Output 'Endpoint diagnostic completed. MeshLib strict-endpoint behavior is NOT equivalent to the inclusive contract. No performance certification.'
} finally {
    $env:RAYON_NUM_THREADS = $previousThreads
}
