param(
    [Parameter(Mandatory=$true)][string]$Python,
    [Parameter(Mandatory=$true)][string]$Data,
    [Parameter(Mandatory=$true)][string]$Output,
    [Parameter(Mandatory=$true)][string]$JobDir,
    [string]$Config,
    [string]$TaskName = 'CuML-CatBoost-Baseline',
    [ValidateSet('CPU','GPU')][string]$TaskType = 'GPU'
)
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$Root = Split-Path $PSScriptRoot -Parent
if (-not $Config) { $Config = Join-Path $Root 'baseline.json' }
$Python = (Resolve-Path $Python).Path
$Data = (Resolve-Path $Data).Path
$Config = (Resolve-Path $Config).Path
if ((Test-Path $Output) -or (Test-Path $JobDir)) { throw 'Use new output and job directories; existing runs are never overwritten.' }
if (Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue) { throw 'Task name already exists; inspect or choose a new name.' }
$Arguments = '-u "{0}" --expected-python "{1}" --data "{2}" --config "{3}" --output "{4}" --job-dir "{5}" --task-type {6}' -f (Join-Path $PSScriptRoot 'training_job.py'), $Python, $Data, $Config, $Output, $JobDir, $TaskType
$Action = New-ScheduledTaskAction -Execute $Python -Argument $Arguments -WorkingDirectory $Root
$Principal = New-ScheduledTaskPrincipal -UserId ([System.Security.Principal.WindowsIdentity]::GetCurrent().Name) -LogonType S4U -RunLevel Limited
$Settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -ExecutionTimeLimit ([TimeSpan]::Zero) -MultipleInstances IgnoreNew
$Task = New-ScheduledTask -Action $Action -Principal $Principal -Settings $Settings
Register-ScheduledTask -TaskName $TaskName -InputObject $Task | Out-Null
Start-ScheduledTask -TaskName $TaskName
Write-Output "Started scheduled task: $TaskName"
Write-Output "State: $JobDir\state.json"
Write-Output "Log: $JobDir\training.log"
