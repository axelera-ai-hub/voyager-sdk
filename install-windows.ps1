# Copyright Axelera AI, 2026
<#
.SYNOPSIS
    Set up the Voyager SDK for native inference on Windows 11.

.DESCRIPTION
    Automates docs/user-guides/windows-setup.md. Each step checks what is
    already in place and skips itself if there is nothing to do, so the script
    is safe to run again after a failure or an interruption.

      1. Grant your account the "Lock pages in memory" privilege
      2. Remove Axelera packages and drivers from an older release
      3. Check the Axelera driver (and install it if Windows Update has not)
      4. Install Python 3.13 and create the venv-win virtual environment
      5. Download and run the Axelera Device, Runtime and Services installers
      6. Install the Axelera Python packages into venv-win
      7. Install a GLSL compiler (the Vulkan SDK) for the Vulkan renderer
      8. Verify the result

    The script needs Administrator rights and asks for them if it was started
    without. Accept the prompt with the account you will use the SDK from: the
    privilege and the runtime environment variables are set for that account.

    A full log is written to windows-packages\install-windows.log.

.PARAMETER Switchtec
    Also install the Switchtec PCIe switch driver. Required for the Axelera
    Server 150p card.

.PARAMETER RemoveOld
    Remove Axelera packages and drivers from an older release without asking.

.PARAMETER KeepOld
    Never remove anything. The script stops if older Axelera packages are
    installed, since the new ones cannot be installed alongside them.
    With neither -RemoveOld nor -KeepOld, the script asks before removing.

.PARAMETER SkipDriver
    Do not check or install the Axelera driver.

.PARAMETER SkipVulkan
    Do not install the GLSL compiler. Use this if you only render with
    --display opencv, console or none.

.PARAMETER PythonExe
    Use this Python interpreter instead of locating or installing Python 3.13.

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File .\install-windows.ps1

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File .\install-windows.ps1 -Switchtec -RemoveOld
#>
[CmdletBinding()]
param(
    [switch]$Switchtec,
    [switch]$RemoveOld,
    [switch]$KeepOld,
    [switch]$SkipDriver,
    [switch]$SkipVulkan,
    [string]$PythonExe,
    # Set when the script relaunches itself elevated, so the new window stays
    # open long enough to read the summary.
    [switch]$Relaunched
)

$ErrorActionPreference = 'Stop'

# --- Versions -----------------------------------------------------------------
# Keep these in step with docs/user-guides/windows-setup.md.
$DriverVersion   = [version]'1.5.0.0'
$DriverUrl       = 'https://software.axelera.ai/artifactory/axelera-win/driver/1.5.x/Axelera-1.5.0.zip'
$SwitchtecUrl    = 'https://software.axelera.ai/artifactory/axelera-win/driver/1.3.x/switchtec-kmdf-0.7_2019.zip'
$PackageSeries   = '1.10'
$PackageUrl      = 'https://software.axelera.ai/artifactory/axelera-win/packages/1.10.x'
$PipIndex        = 'https://software.axelera.ai/artifactory/api/pypi/axelera-pypi/simple'
$PipPackages     = @('axelera-runtime==1.10.0', 'axelera-types==1.10.0', 'axelera-runtime2')
$PythonVersion   = '3.13'
$PythonWingetId  = 'Python.Python.3.13'
$AxeleraPciId    = 'PCI\VEN_1F9D*'
$SwitchtecPciId  = 'PCI\VEN_11F8*'

# The installers, in the order they must run, and the name each one registers
# under in Apps & features.
$Installers = @(
    @{ File = 'axelera-win-device-installer.exe';   Name = 'Axelera Device Package' },
    @{ File = 'axelera-win-runtime-installer.exe';  Name = 'Axelera Runtime' },
    @{ File = 'axelera-win-services-installer.exe'; Name = 'Axelera Services' }
)

$GuideUrl  = 'docs/user-guides/windows-setup.md'
$SdkDir    = $PSScriptRoot
$Downloads = Join-Path $SdkDir 'windows-packages'
$VenvDir   = Join-Path $SdkDir 'venv-win'
$VenvPy    = Join-Path $VenvDir 'Scripts\python.exe'

# --- Helpers ------------------------------------------------------------------

$script:Actions = New-Object System.Collections.Generic.List[string]
$script:Problems = New-Object System.Collections.Generic.List[string]

function Write-Step($Text) { Write-Host ''; Write-Host "==> $Text" -ForegroundColor Cyan }
function Write-Ok($Text)   { Write-Host "    [ok]   $Text" -ForegroundColor Green }
function Write-Info($Text) { Write-Host "    $Text" }
function Write-Warn($Text) {
    Write-Host "    [warn] $Text" -ForegroundColor Yellow
    $script:Problems.Add($Text)
}

function Test-Administrator {
    $identity = [Security.Principal.WindowsIdentity]::GetCurrent()
    (New-Object Security.Principal.WindowsPrincipal $identity).IsInRole(
        [Security.Principal.WindowsBuiltInRole]::Administrator)
}

# Installers write environment variables to the registry, which a running
# process does not see. Reload them so later steps find what was installed.
function Update-SessionEnvironment {
    foreach ($scope in 'Machine', 'User') {
        $vars = [Environment]::GetEnvironmentVariables($scope)
        foreach ($name in $vars.Keys) {
            if ($name -ne 'Path') { Set-Item -Path "Env:$name" -Value $vars[$name] }
        }
    }
    $env:Path = [Environment]::GetEnvironmentVariable('Path', 'Machine') + ';' +
                [Environment]::GetEnvironmentVariable('Path', 'User')
}

function Invoke-Download($Url, $Destination) {
    Write-Info "Downloading $Url"
    # curl.exe ships with Windows 11 and is much faster than Invoke-WebRequest
    # on Windows PowerShell 5.1.
    & curl.exe -fsSL --retry 3 -o $Destination $Url
    if ($LASTEXITCODE -ne 0) { throw "Download failed: $Url" }
}

function Expand-Download($Url) {
    $zip = Join-Path $Downloads (Split-Path $Url -Leaf)
    $dir = Join-Path $Downloads ([IO.Path]::GetFileNameWithoutExtension($zip))
    Invoke-Download $Url $zip
    if (Test-Path $dir) { Remove-Item -Recurse -Force $dir }
    Expand-Archive -Path $zip -DestinationPath $dir -Force
    $dir
}

function Install-DriverFolder($Dir) {
    Write-Info "Installing driver from $Dir"
    & pnputil.exe /add-driver (Join-Path $Dir '*.inf') /subdirs /install | Out-Host
    # 3010: installed, reboot required. 259: staged, no device needed updating.
    if ($LASTEXITCODE -notin 0, 3010, 259) {
        throw "pnputil failed with exit code $LASTEXITCODE"
    }
    if ($LASTEXITCODE -eq 3010) { $script:Actions.Add('A driver install asked for a reboot.') }
}

function Get-AxeleraDevices {
    Get-PnpDevice -PresentOnly -ErrorAction SilentlyContinue |
        Where-Object { $_.InstanceId -like $AxeleraPciId } |
        ForEach-Object {
            $version = (Get-PnpDeviceProperty -InstanceId $_.InstanceId `
                -KeyName 'DEVPKEY_Device_DriverVersion' -ErrorAction SilentlyContinue).Data
            $inf = (Get-PnpDeviceProperty -InstanceId $_.InstanceId `
                -KeyName 'DEVPKEY_Device_DriverInfPath' -ErrorAction SilentlyContinue).Data
            [pscustomobject]@{
                Name    = $_.FriendlyName
                Version = if ($version) { [version]$version } else { $null }
                Inf     = $inf
            }
        }
}

function Get-InstalledAxeleraApps {
    $keys = @(
        'HKLM:\Software\Microsoft\Windows\CurrentVersion\Uninstall\*',
        'HKLM:\Software\WOW6432Node\Microsoft\Windows\CurrentVersion\Uninstall\*',
        'HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\*'
    )
    # The installers put the version in the name ("Axelera Runtime 1.10.0") and
    # leave DisplayVersion empty, so read it from whichever carries it.
    Get-ItemProperty $keys -ErrorAction SilentlyContinue |
        Where-Object { $_.DisplayName -like 'Axelera*' } |
        ForEach-Object {
            $version = $_.DisplayVersion
            if (-not $version -and $_.DisplayName -match '\d+\.\d+\.\d+\S*') { $version = $Matches[0] }
            [pscustomobject]@{
                Name      = $_.DisplayName
                Version   = $version
                Key       = $_.PSPath
                Uninstall = if ($_.QuietUninstallString) { $_.QuietUninstallString }
                            elseif ($_.UninstallString) { "$($_.UninstallString) /S" }
            }
        }
}

function Uninstall-AxeleraApp($App) {
    Write-Info "Uninstalling $($App.Name)"
    if ($App.Uninstall -notmatch '^\s*(?:"([^"]+)"|(\S+))\s*(.*)$') {
        throw "No uninstall command is registered for $($App.Name); remove it via Settings > Apps."
    }
    $exe = if ($Matches[1]) { $Matches[1] } else { $Matches[2] }
    $start = @{ FilePath = $exe; Wait = $true }
    if ($Matches[3]) { $start.ArgumentList = $Matches[3] }
    Start-Process @start
    # The uninstallers hand off to a copy of themselves and return at once, so
    # wait for the entry to leave Apps & features instead.
    $deadline = (Get-Date).AddMinutes(5)
    while (Test-Path $App.Key) {
        if ((Get-Date) -gt $deadline) { throw "$($App.Name) did not finish uninstalling; remove it via Settings > Apps." }
        Start-Sleep -Seconds 2
    }
}

function Remove-DeviceDriver($Inf) {
    Write-Info "Removing driver package $Inf"
    & pnputil.exe /delete-driver $Inf /uninstall /force | Out-Host
    if ($LASTEXITCODE -notin 0, 3010) { throw "pnputil could not remove $Inf (exit code $LASTEXITCODE)" }
}

# -RemoveOld and -KeepOld answer for the user; with neither, ask.
function Confirm-Removal {
    if ($RemoveOld) { return $true }
    if ($KeepOld) { return $false }
    $answer = Read-Host '    Remove them now? [y/N]'
    $answer -match '^(y|yes)$'
}

# Windows PowerShell 5.1 strips double quotes from arguments to native
# programs, so the Python one-liners below only use single quotes.
function Find-Python {
    if ($PythonExe) { return $PythonExe }
    # py.exe reports a missing version on stderr, which 'Stop' turns into an error.
    $ErrorActionPreference = 'Continue'
    if (Get-Command py.exe -ErrorAction SilentlyContinue) {
        $exe = & py.exe "-$PythonVersion" -c 'import sys; print(sys.executable)' 2>$null
        if ($LASTEXITCODE -eq 0 -and $exe) { return $exe.Trim() }
    }
    $exe = Get-Command python.exe -ErrorAction SilentlyContinue |
        Where-Object { $_.Source -notlike '*\WindowsApps\*' } |
        Select-Object -First 1
    if ($exe) {
        $version = & $exe.Source -c 'import sys; print(''%d.%d'' % sys.version_info[:2])'
        if ($version -eq $PythonVersion) { return $exe.Source }
    }
    $null
}

if ($RemoveOld -and $KeepOld) { throw 'Pass -RemoveOld or -KeepOld, not both.' }

# --- Elevation ----------------------------------------------------------------

if (-not (Test-Administrator)) {
    Write-Host 'Administrator rights are needed; asking for them now.'
    $forward = @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', "`"$PSCommandPath`"", '-Relaunched')
    foreach ($p in $PSBoundParameters.GetEnumerator()) {
        if ($p.Value -is [switch]) { if ($p.Value) { $forward += "-$($p.Key)" } }
        else { $forward += "-$($p.Key)", "`"$($p.Value)`"" }
    }
    Start-Process powershell.exe -Verb RunAs -ArgumentList $forward -Wait
    exit
}

New-Item -ItemType Directory -Force -Path $Downloads | Out-Null
Start-Transcript -Path (Join-Path $Downloads 'install-windows.log') -Append | Out-Null

try {
    Write-Host "Voyager SDK Windows setup in $SdkDir"

    $me = [Security.Principal.WindowsIdentity]::GetCurrent()
    $console = (Get-CimInstance Win32_ComputerSystem).UserName
    if ($console -and $console -ne $me.Name) {
        Write-Warn ("Running as $($me.Name), but $console is signed in. Settings are made for " +
                    "$($me.Name); rerun as $console if that is who will use the SDK.")
    }

    # --- 1. Lock pages in memory ---------------------------------------------
    Write-Step 'Granting "Lock pages in memory"'
    $sid = $me.User.Value
    $tmp = Join-Path $env:TEMP 'axelera-secpol'
    New-Item -ItemType Directory -Force -Path $tmp | Out-Null
    & secedit.exe /export /areas USER_RIGHTS /cfg "$tmp\current.inf" | Out-Null
    $line = Get-Content "$tmp\current.inf" | Where-Object { $_ -like 'SeLockMemoryPrivilege*' }
    $holders = if ($line) { ($line -split '=', 2)[1].Trim() -split ',' } else { @() }
    if ($holders -contains "*$sid") {
        Write-Ok "$($me.Name) already holds the privilege"
    } else {
        $holders = @($holders | Where-Object { $_ }) + "*$sid"
        @(
            '[Unicode]', 'Unicode=yes',
            '[Version]', 'signature="$CHICAGO$"', 'Revision=1',
            '[Privilege Rights]', "SeLockMemoryPrivilege = $($holders -join ',')"
        ) | Set-Content -Encoding Unicode "$tmp\lock.inf"
        & secedit.exe /configure /db "$tmp\lock.sdb" /cfg "$tmp\lock.inf" /areas USER_RIGHTS | Out-Null
        if ($LASTEXITCODE -ne 0) { throw 'secedit could not grant the privilege' }
        Write-Ok "Granted to $($me.Name)"
        $script:Actions.Add('Sign out and back in for "Lock pages in memory" to take effect.')
    }
    Remove-Item -Recurse -Force $tmp

    # --- 2. Older Axelera software --------------------------------------------
    # This runs before the driver step: uninstalling an old Device Package can
    # take the driver with it.
    Write-Step 'Looking for Axelera software from an older release'
    $stale = @(Get-InstalledAxeleraApps | Where-Object { $_.Version -notlike "$PackageSeries.*" })
    $oldDrivers = @()
    if (-not $SkipDriver) {
        $oldDrivers = @(Get-AxeleraDevices |
            Where-Object { $_.Inf -like 'oem*.inf' -and $_.Version -and $_.Version -lt $DriverVersion } |
            Select-Object -ExpandProperty Inf -Unique)
    }
    if (-not $stale -and -not $oldDrivers) {
        Write-Ok 'Nothing to remove'
    } else {
        $stale | ForEach-Object { Write-Info "Package: $($_.Name)" }
        $oldDrivers | ForEach-Object { Write-Info "Driver older than ${DriverVersion}: $_" }
        if (Confirm-Removal) {
            # The Device Package goes last, as it is the first one installed.
            $stale | Sort-Object { $_.Name -like 'Axelera Device*' } | ForEach-Object { Uninstall-AxeleraApp $_ }
            $oldDrivers | ForEach-Object { Remove-DeviceDriver $_ }
            Write-Ok 'Older Axelera software removed'
            $script:Actions.Add('Reboot to finish removing the older Axelera software.')
        } elseif ($stale) {
            throw ("Uninstall the Axelera packages listed above via Settings > Apps > Installed apps, " +
                   "or rerun with -RemoveOld. Mixing package versions breaks the runtime.")
        } else {
            Write-Info 'Keeping the older driver; the new one is installed alongside it.'
        }
    }

    # --- 3. Drivers ------------------------------------------------------------
    if ($SkipDriver) {
        Write-Step 'Skipping the Axelera driver (-SkipDriver)'
    } else {
        Write-Step 'Checking the Axelera driver'
        $devices = @(Get-AxeleraDevices)
        if (-not $devices) {
            Write-Warn 'No Axelera PCIe device found. Check the card is seated and powered, then rerun.'
        } else {
            $outdated = @($devices | Where-Object { -not $_.Version -or $_.Version -lt $DriverVersion })
            if (-not $outdated) {
                $devices | ForEach-Object { Write-Ok "$($_.Name): driver $($_.Version)" }
            } else {
                # Windows Update normally installs this; it may be disabled or
                # not have caught up yet.
                Write-Info "Driver $DriverVersion or newer is missing; installing it."
                Install-DriverFolder (Expand-Download $DriverUrl)
                foreach ($d in Get-AxeleraDevices) {
                    if ($d.Version -and $d.Version -ge $DriverVersion) {
                        Write-Ok "$($d.Name): driver $($d.Version)"
                    } else {
                        Write-Warn ("$($d.Name) still reports driver '$($d.Version)'. Rerun with -RemoveOld, " +
                                    "or remove it by hand: see step 1c of $GuideUrl.")
                    }
                }
            }
        }

        if ($Switchtec) {
            Write-Step 'Installing the Switchtec driver'
            Install-DriverFolder (Expand-Download $SwitchtecUrl)
            Write-Ok 'Switchtec driver installed'
        } elseif (Get-PnpDevice -PresentOnly -ErrorAction SilentlyContinue |
                  Where-Object { $_.InstanceId -like $SwitchtecPciId }) {
            Write-Warn 'A Switchtec PCIe switch is present (150p card). Rerun with -Switchtec to install its driver.'
        }
    }

    # --- 4. Python and the virtual environment --------------------------------
    Write-Step "Setting up Python $PythonVersion"
    # Python's own installer rejects paths over 260 characters unless this is on.
    Set-ItemProperty 'HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem' LongPathsEnabled 1 -Type DWord

    $python = Find-Python
    if (-not $python) {
        if (-not (Get-Command winget.exe -ErrorAction SilentlyContinue)) {
            throw "Python $PythonVersion is not installed and winget is unavailable. Install it from python.org (step 3 of $GuideUrl), then rerun."
        }
        Write-Info "Installing Python $PythonVersion with winget"
        & winget.exe install --id $PythonWingetId --exact --silent `
            --accept-package-agreements --accept-source-agreements `
            --override '/quiet InstallAllUsers=1 PrependPath=1 Include_launcher=1'
        if ($LASTEXITCODE -ne 0) { throw "winget could not install Python $PythonVersion" }
        Update-SessionEnvironment
        $python = Find-Python
        if (-not $python) { throw "Python $PythonVersion was installed but cannot be found; open a new window and rerun." }
    }
    Write-Ok "Using $python"

    if (Test-Path $VenvPy) {
        Write-Ok "Virtual environment exists: $VenvDir"
    } else {
        & $python -m venv $VenvDir
        if ($LASTEXITCODE -ne 0) { throw 'Could not create the virtual environment' }
        Write-Ok "Created $VenvDir"
    }

    # --- 5. Axelera Windows packages ------------------------------------------
    Write-Step 'Installing the Axelera Windows packages'
    $installed = @(Get-InstalledAxeleraApps)
    foreach ($pkg in $Installers) {
        $have = $installed | Where-Object { $_.Name -like "$($pkg.Name)*" } | Select-Object -First 1
        if ($have) {
            Write-Ok "$($have.Name) is installed"
            continue
        }
        $exe = Join-Path $Downloads $pkg.File
        Invoke-Download "$PackageUrl/$($pkg.File)" $exe
        Write-Info "Running $($pkg.File); follow the installer window."
        $proc = Start-Process -FilePath $exe -Wait -PassThru
        if ($proc.ExitCode -notin 0, 3010) { throw "$($pkg.File) failed with exit code $($proc.ExitCode)" }
        Write-Ok "$($pkg.Name) installed"
        $script:Actions.Add('Reboot so the newly installed Axelera packages take effect.')
    }
    Update-SessionEnvironment

    # --- 6. Python packages ----------------------------------------------------
    Write-Step 'Installing the Axelera Python packages'
    & $VenvPy -m pip install --upgrade pip --quiet
    & $VenvPy -m pip install --extra-index-url $PipIndex @PipPackages
    if ($LASTEXITCODE -ne 0) { throw 'pip install failed' }
    Write-Ok 'Python packages installed'

    # --- 7. GLSL compiler ------------------------------------------------------
    if ($SkipVulkan) {
        Write-Step 'Skipping the GLSL compiler (-SkipVulkan)'
    } else {
        Write-Step 'Installing a GLSL compiler for the Vulkan renderer'
        if ($env:VULKAN_SDK -or (Get-Command glslangValidator.exe, glslang.exe -ErrorAction SilentlyContinue)) {
            Write-Ok 'A GLSL compiler is already available'
        } elseif (-not (Get-Command winget.exe -ErrorAction SilentlyContinue)) {
            Write-Warn "winget is unavailable; install a GLSL compiler by hand (step 4c of $GuideUrl)."
        } else {
            & winget.exe install --id KhronosGroup.VulkanSDK --exact --silent `
                --accept-package-agreements --accept-source-agreements
            if ($LASTEXITCODE -ne 0) {
                Write-Warn "winget could not install the Vulkan SDK; see step 4c of $GuideUrl."
            } else {
                Update-SessionEnvironment
                Write-Ok 'Vulkan SDK installed'
            }
        }
    }

    # --- 8. Verify -------------------------------------------------------------
    Write-Step 'Verifying'
    & $VenvPy -c 'import axelera.runtime, axelera.runtime2; print(''    [ok]   axelera.runtime and axelera.runtime2 import'')'
    if ($LASTEXITCODE -ne 0) { Write-Warn 'The Axelera Python packages do not import.' }
    if (-not $SkipVulkan) {
        & $VenvPy -c 'from axelera.runtime2 import display_vk_shaders as s; print(''    [ok]   GLSL compiler:'', s.compiler())'
        if ($LASTEXITCODE -ne 0) { Write-Warn 'The Vulkan renderer cannot find a GLSL compiler yet; it may after a new sign-in.' }
    }
}
catch {
    Write-Host ''
    Write-Host "ERROR: $($_.Exception.Message)" -ForegroundColor Red
    Write-Host "Fix the problem and rerun the script, or continue by hand from $GuideUrl."
    $script:Problems.Add($_.Exception.Message)
}
finally {
    Write-Host ''
    Write-Host '=== Summary ===' -ForegroundColor Cyan
    if ($script:Problems.Count) {
        Write-Host 'Needs attention:' -ForegroundColor Yellow
        $script:Problems | ForEach-Object { Write-Host "  - $_" }
    } else {
        Write-Host 'Setup completed without problems.' -ForegroundColor Green
    }
    $todo = $script:Actions | Select-Object -Unique
    if ($todo) {
        Write-Host 'Before using the SDK:'
        $todo | ForEach-Object { Write-Host "  - $_" }
    }
    Write-Host 'Then open a new terminal in this folder and activate the environment:'
    Write-Host '  venv-win\Scripts\activate.bat      (Command Prompt)'
    Write-Host '  .\venv-win\Scripts\Activate.ps1    (PowerShell)'
    Write-Host "Log: $(Join-Path $Downloads 'install-windows.log')"
    Stop-Transcript | Out-Null
    if ($Relaunched) { Read-Host 'Press Enter to close this window' | Out-Null }
}
