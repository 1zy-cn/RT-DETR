param([switch]$Check, [string]$Resume)
$ErrorActionPreference = 'Stop'
$baselinePython = 'D:\Users\86186\Miniconda3\envs\rtdetr\python.exe'
$baselineArguments = @('-u', (Join-Path $PSScriptRoot 'baseline_launch.py'))
if ($Check) { $baselineArguments += '--check' }
if ($Resume) { $baselineArguments += @('--resume', $Resume) }
Push-Location -LiteralPath $PSScriptRoot
try {
    & $baselinePython @baselineArguments
    $baselineExitCode = $LASTEXITCODE
} finally { Pop-Location }
exit $baselineExitCode
