$ErrorActionPreference = 'Stop'
$bash = 'C:\Program Files\Git\bin\bash.exe'
if (-not (Test-Path $bash)) {
    throw "Git Bash is required at $bash"
}
$env:CPATH = 'C:\msys64\mingw64\include;C:\msys64\mingw64\x86_64-w64-mingw32\include'
& $bash .buildkite/scripts/release-build.sh windows-x64
exit $LASTEXITCODE
