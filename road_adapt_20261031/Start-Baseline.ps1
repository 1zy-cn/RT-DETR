param([switch]$Check, [string]$Resume,
      [string]$Config = (Join-Path $PSScriptRoot 'configs\chapter4\baseline_formal.local.yaml'),
      [string]$Python = 'D:\Users\86186\Miniconda3\envs\rtdetr\python.exe')
$ErrorActionPreference = 'Stop'
$baselinePython = $Python
$baselineArguments = @('-u', (Join-Path $PSScriptRoot 'train_chapter4.py'), '--config', $Config)
if ($Check) { $baselineArguments += '--check' }
if ($Resume) { $baselineArguments += @('--resume', $Resume) }
Push-Location -LiteralPath $PSScriptRoot
try {
    & $baselinePython @baselineArguments
    $baselineExitCode = $LASTEXITCODE
} finally { Pop-Location }
exit $baselineExitCode
