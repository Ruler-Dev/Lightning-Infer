# Mirrors scripts\windows\build.bat (same cmake arguments) without cmd.exe/.bat launches, at -j4, BelowNormal.
param([string]$BuildDir = 'build', [string]$Arch = '120a', [string]$Extra = '')
$ErrorActionPreference = 'Stop'
(Get-Process -Id $PID).PriorityClass = 'BelowNormal'
$repo = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot 'qwengine')).Path
$tc = if ($env:QWENGINE_TOOLCHAIN) { $env:QWENGINE_TOOLCHAIN } else { Join-Path $repo '.toolchain' }
$cuda = "$tc\Lib\site-packages\nvidia\cu13"
$vs = 'C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools'
Import-Module "$vs\Common7\Tools\Microsoft.VisualStudio.DevShell.dll"
Enter-VsDevShell -VsInstallPath $vs -SkipAutomaticLocation -DevCmdArguments '-arch=x64 -host_arch=x64' | Out-Null
$env:CUDA_PATH = $cuda
$env:CUDAToolkit_ROOT = $cuda
$env:PATH = "$tc\Scripts;$cuda\bin;$cuda\bin\x86_64;$cuda\nvvm\bin;$env:PATH"
Set-Location $repo
$ErrorActionPreference = 'Continue'
$cfg = @('-S','.','-B',$BuildDir,'-G','Ninja','-DCMAKE_BUILD_TYPE=Release',"-DCMAKE_CUDA_COMPILER=$cuda\bin\nvcc.exe","-DCMAKE_CUDA_ARCHITECTURES=$Arch","-DCUDAToolkit_ROOT=$cuda")
if ($Extra) { $cfg += $Extra.Split(' ') }
& cmake @cfg
if ($LASTEXITCODE -ne 0) { exit 1 }
& cmake --build $BuildDir -j 4
if ($LASTEXITCODE -ne 0) { exit 1 }
foreach ($d in 'cublas64_13.dll','cublasLt64_13.dll','cudart64_13.dll') { Copy-Item -Force "$cuda\bin\x86_64\$d" "$BuildDir\apps\" }
Write-Host "BUILD OK"
