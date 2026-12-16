param(
  [string]$Cuda = ""
)

& {
  param([string]$RequestedCuda)

  $ErrorActionPreference = "Stop"
  $ProgressPreference = "SilentlyContinue"
  [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12

  $Arch = if ($env:PROCESSOR_ARCHITEW6432) { $env:PROCESSOR_ARCHITEW6432 } else { $env:PROCESSOR_ARCHITECTURE }
  if ($Arch -ne "AMD64") {
    throw "tela requires Windows x86_64 (detected $Arch)."
  }

  $ExplicitCuda = if ($RequestedCuda) { $RequestedCuda } elseif ($env:TELA_CUDA) { $env:TELA_CUDA } else { "" }
  if ($ExplicitCuda) {
    $CudaVariant = $ExplicitCuda.Trim().ToLowerInvariant()
    if ($CudaVariant -eq "cu134") {
      Write-Host "Using requested CUDA variant: cu134 (L2 hints ON; requires NVIDIA driver CUDA 13.0+)"
    } elseif ($CudaVariant -eq "cu128") {
      Write-Host "Using requested CUDA variant: cu128 (CUDA 12.8+ driver)"
    } else {
      throw "Invalid CUDA variant '$ExplicitCuda' (expected 'cu134' or 'cu128')."
    }
  } else {
    $DriverCuda = ""
    $DriverMajor = 0
    $SmiCmd = Get-Command nvidia-smi -ErrorAction SilentlyContinue
    $SmiExe = if ($SmiCmd) { $SmiCmd.Source } elseif ($env:ProgramFiles) { Join-Path $env:ProgramFiles "NVIDIA Corporation\NVSMI\nvidia-smi.exe" } else { "" }
    if ($SmiExe -and (Test-Path $SmiExe)) {
      $PrevEap = $ErrorActionPreference
      try {
        $ErrorActionPreference = "Continue"
        $SmiOut = (& $SmiExe 2>$null | Out-String)
        if ($SmiOut -match 'CUDA (?:UMD )?Version:\s*(\d+)\.(\d+)') {
          $DriverMajor = [int]$Matches[1]
          $DriverCuda = "$($Matches[1]).$($Matches[2])"
        }
      } catch {
        $DriverCuda = ""
      } finally {
        $ErrorActionPreference = $PrevEap
      }
    }

    if ($DriverCuda) {
      if ($DriverMajor -ge 13) {
        $CudaVariant = "cu134"
        Write-Host "Detected NVIDIA driver CUDA $DriverCuda -> installing cu134 (L2 hints ON)"
      } else {
        $CudaVariant = "cu128"
        Write-Host "Detected NVIDIA driver CUDA $DriverCuda -> installing cu128 (CUDA 12.x driver fallback)"
      }
    } else {
      $CudaVariant = "cu128"
      Write-Host "nvidia-smi unavailable -> defaulting to cu128 (override with TELA_CUDA=cu134 or -Cuda cu134)"
    }
  }

  $Repo = "sfumato-ai/tela"
  $Asset = "tela-windows-x86_64-$CudaVariant.zip"
  $Version = if ($env:TELA_VERSION) { $env:TELA_VERSION } else { "latest" }
  $InstallDir = if ($env:TELA_INSTALL_DIR) { $env:TELA_INSTALL_DIR } else { Join-Path $env:LOCALAPPDATA "tela" }

  if ($Version -eq "latest") {
    $Url = "https://github.com/$Repo/releases/latest/download/$Asset"
  } else {
    $Tag = if ($Version.StartsWith("v")) { $Version } else { "v$Version" }
    $Url = "https://github.com/$Repo/releases/download/$Tag/$Asset"
  }

  $BinDir = Join-Path $InstallDir "bin"
  $TelaExe = Join-Path $BinDir "tela.exe"
  $Tmp = Join-Path ([IO.Path]::GetTempPath()) ("tela-install-" + [Guid]::NewGuid().ToString("N"))
  $Archive = Join-Path $Tmp $Asset

  try {
    New-Item -ItemType Directory -Force -Path $Tmp | Out-Null
    Write-Host "Downloading $Asset ($Version)..."
    Invoke-WebRequest -Uri $Url -OutFile $Archive -UseBasicParsing
    New-Item -ItemType Directory -Force -Path $InstallDir | Out-Null
    Remove-Item -Force $TelaExe -ErrorAction SilentlyContinue
    Expand-Archive -Path $Archive -DestinationPath $InstallDir -Force
  } finally {
    Remove-Item -Recurse -Force $Tmp -ErrorAction SilentlyContinue
  }

  if (-not (Test-Path $TelaExe)) {
    throw "Missing $TelaExe after extraction."
  }

  $NormBin = $BinDir.TrimEnd([char[]]'\/')
  $UserEntries = @([Environment]::GetEnvironmentVariable("Path", "User") -split ";" | Where-Object { $_ })
  $HasUserPath = [bool]($UserEntries | Where-Object { $_.TrimEnd([char[]]'\/') -ieq $NormBin })
  if (-not $HasUserPath) {
    [Environment]::SetEnvironmentVariable("Path", (($UserEntries + $BinDir) -join ";"), "User")
  }
  if (-not (($env:Path -split ";") | Where-Object { $_ -and $_.TrimEnd([char[]]'\/') -ieq $NormBin })) {
    $env:Path = "$BinDir;$env:Path"
  }

  $ErrorActionPreference = "Continue"
  & $TelaExe --help *> $null
  if ($LASTEXITCODE -ne 0) {
    throw "$TelaExe failed --help check."
  }

  Write-Host "Installed tela to $TelaExe"
  & $TelaExe doctor
  if (-not $HasUserPath) {
    Write-Host "`nAdded $BinDir to User PATH (restart open terminals to pick it up)."
  }
} -RequestedCuda $Cuda
