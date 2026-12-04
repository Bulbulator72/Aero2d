$ErrorActionPreference = 'Stop'
$appDirectory = Join-Path $PSScriptRoot 'Aero2d'
if ((Test-Path -LiteralPath (Join-Path $appDirectory 'setup_windows_cpu.ps1') -PathType Leaf) -and
    (Test-Path -LiteralPath (Join-Path $appDirectory '2_install_WINDOWS_cpu.bat') -PathType Leaf) -and
    (Test-Path -LiteralPath (Join-Path $appDirectory '7_aero2d_WINDOW.bat') -PathType Leaf)) {
    exit 0
}

$temporaryDirectory = $null
try {
    if (Test-Path -LiteralPath $appDirectory) {
        throw 'The Aero2d subfolder already exists. Extract the downloaded ZIP into a new folder.'
    }
    $temporaryDirectory = Join-Path $PSScriptRoot ('.unpacking-' + [guid]::NewGuid().ToString('N'))
    [IO.Directory]::CreateDirectory($temporaryDirectory) | Out-Null
    $archive = Join-Path $temporaryDirectory 'install.zip'
    $payload = Join-Path $PSScriptRoot 'payload'
    $expectedHash = 'b4009a45bb95586658d16ec84b16a5c3fbee861c95ece4f49959186de8fe0947'

    Write-Host 'Aero2d: unpacking and checking the offline installer...'
    $output = [IO.File]::Open($archive, [IO.FileMode]::CreateNew, [IO.FileAccess]::Write)
    try {
        foreach ($index in 1..20) {
            $part = Join-Path $payload ('{0:000}.part' -f $index)
            $inputStream = [IO.File]::OpenRead($part)
            try {
                $inputStream.CopyTo($output)
            } finally {
                $inputStream.Dispose()
            }
        }
    } finally {
        $output.Dispose()
    }

    if ((Get-FileHash -LiteralPath $archive -Algorithm SHA256).Hash -ine $expectedHash) {
        throw 'The download is incomplete or damaged. Download and extract the ZIP again.'
    }
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    $extracted = Join-Path $temporaryDirectory 'app'
    [IO.Compression.ZipFile]::ExtractToDirectory($archive, $extracted)
    [IO.Directory]::Move($extracted, $appDirectory)
} catch {
    $message = $_.Exception.Message
    try {
        Set-Content -LiteralPath (Join-Path $PSScriptRoot 'unpack-report.txt') -Value $message -Encoding UTF8
    } catch {
        Write-Warning $_.Exception.Message
    }
    Write-Host $message
    exit 1
} finally {
    if ($temporaryDirectory -and (Test-Path -LiteralPath $temporaryDirectory)) {
        Remove-Item -LiteralPath $temporaryDirectory -Recurse -Force -ErrorAction SilentlyContinue
    }
}
