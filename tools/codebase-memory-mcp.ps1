param(
  [Parameter(Mandatory=$true, Position=0)]
  [string]$Tool,

  [Parameter(ValueFromRemainingArguments=$true)]
  [string[]]$Args
)

$ErrorActionPreference = 'Stop'
$cfg = Join-Path $PSScriptRoot '..\config\mcporter.json'
$cfg = [System.IO.Path]::GetFullPath($cfg)

if (-not (Test-Path $cfg)) {
  throw "mcporter config not found at $cfg"
}

$argList = @('--config', $cfg, 'call', ("codebase-memory-mcp." + $Tool))
if ($Args) {
  $argList += $Args
}
$argList += @('--output', 'json')

& mcporter @argList
