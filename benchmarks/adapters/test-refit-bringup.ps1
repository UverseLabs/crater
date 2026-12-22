param(
    [Parameter(Mandatory=$true)][string]$BoolCompute,
    [Parameter(Mandatory=$true)][string]$Trueform,
    [Parameter(Mandatory=$true)][string]$MeshLib,
    [Parameter(Mandatory=$true)][string]$OutputDirectory
)
$ErrorActionPreference = 'Stop'
$BoolCompute = (Resolve-Path -LiteralPath $BoolCompute).Path
$Trueform = (Resolve-Path -LiteralPath $Trueform).Path
$MeshLib = (Resolve-Path -LiteralPath $MeshLib).Path
if (Test-Path -LiteralPath $OutputDirectory) { throw 'Use a new output directory; existing results are never overwritten.' }
$destination = (New-Item -ItemType Directory -Path $OutputDirectory).FullName
$previousThreads = $env:RAYON_NUM_THREADS
$env:RAYON_NUM_THREADS = '16'
function Invoke-Checked([string]$Executable, [string[]]$Arguments) {
    & $Executable @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Executable failed with exit code $LASTEXITCODE" }
}
try {
    foreach ($fixture in @('box', 'box-padded', 'soup', 'soup-padded')) {
        $inputPath = Join-Path $destination "$fixture.bcr"
        Invoke-Checked $BoolCompute @('generate-case', $fixture, $inputPath)
        $inputHash = (Get-FileHash -LiteralPath $inputPath -Algorithm SHA256).Hash.ToLowerInvariant()
        $outputs = @()
        foreach ($library in @('boolcompute', 'trueform', 'meshlib')) {
            $executable = switch ($library) { 'boolcompute' { $BoolCompute }; 'trueform' { $Trueform }; 'meshlib' { $MeshLib } }
            $previousOutputHash = $null
            foreach ($replay in @(1, 2)) {
                $output = Join-Path $destination "$library-$fixture-$replay.bch"
                $report = Join-Path $destination "$library-$fixture-$replay.json"
                if ($library -eq 'meshlib' -and $fixture.StartsWith('soup')) {
                    $failure = & $executable $inputPath $output $report 16 2>&1
                    if ($LASTEXITCODE -eq 0 -or "$failure" -notmatch 'not-equivalent: MeshLib source import lost faces/vertices') {
                        throw "Expected explicit MeshLib source-topology rejection: $failure"
                    }
                    if ((Test-Path -LiteralPath $output) -or (Test-Path -LiteralPath $report)) { throw 'Rejected import wrote results.' }
                    continue
                }
                $arguments = if ($library -eq 'boolcompute') { @('run', $inputPath, $output, $report) } else { @($inputPath, $output, $report, '16') }
                Invoke-Checked $executable $arguments
                $record = Get-Content -LiteralPath $report -Raw | ConvertFrom-Json
                $outputHash = (Get-FileHash -LiteralPath $output -Algorithm SHA256).Hash.ToLowerInvariant()
                if ($record.input_sha256 -ne $inputHash -or $record.output_sha256 -ne $outputHash) { throw 'Reported file digest mismatch.' }
                if ($replay -eq 2 -and $outputHash -ne $previousOutputHash) { throw 'Fresh-process ordered replay changed.' }
                if ($record.result_cache_hits -ne 0) { throw 'Unexpected result-cache hit.' }
                if ($library -eq 'trueform' -and $fixture.EndsWith('padded')) {
                    if ($record.frames[0].kind -ne 'MainDeltaUpdate' -or $record.frames[-1].cumulative_rebuilds -ne 0) { throw 'Missing native incremental-path coverage.' }
                    if ($fixture -eq 'soup-padded' -and $record.frames[-1].kind -ne 'PositionsOnly') { throw 'Missing isolated-vertex coverage.' }
                }
                $previousOutputHash = $outputHash
                $outputs += $output
            }
        }
        Invoke-Checked $BoolCompute (@('validate', $inputPath) + $outputs)
    }
    Write-Output 'Analytical-fixture native bring-up passed. Development evidence only; not a performance-matrix certification.'
} finally {
    $env:RAYON_NUM_THREADS = $previousThreads
}
