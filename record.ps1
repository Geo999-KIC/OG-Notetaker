param(
    [string]$Title = "Meeting",
    [ValidateSet("teams", "google-meet", "teams-or-meet", "other")]
    [string]$Platform = "teams-or-meet",
    [double]$Duration = 0,
    [switch]$NoMic,
    [switch]$NoScreen,
    [switch]$NoGemini,
    [switch]$NoNotion
)

$ErrorActionPreference = "Stop"
$Python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
$ArgsList = @("-m", "meeting_notetaker", "record", "--title", $Title, "--platform", $Platform)
if ($Duration -gt 0) { $ArgsList += @("--duration", $Duration) }
if ($NoMic) { $ArgsList += "--no-mic" }
if ($NoScreen) { $ArgsList += "--no-screen" }
if ($NoGemini) { $ArgsList += "--no-gemini" }
if ($NoNotion) { $ArgsList += "--no-notion" }

& $Python @ArgsList
