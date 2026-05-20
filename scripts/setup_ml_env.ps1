param(
    [string]$EnvPath = ".\.conda\bass-pitch-ml",
    [string]$Conda = "C:\ProgramData\anaconda3\Scripts\conda.exe"
)

$ErrorActionPreference = "Stop"
$env:PYTHONNOUSERSITE = "1"

if (-not (Test-Path $Conda)) {
    $Conda = "C:\ProgramData\miniconda3\Scripts\conda.exe"
}
if (-not (Test-Path $Conda)) {
    throw "Could not find conda.exe. Pass -Conda C:\path\to\conda.exe"
}

$python = Join-Path $EnvPath "python.exe"
if (-not (Test-Path $python)) {
    & $Conda create -y -p $EnvPath python=3.10
}

& $python -m pip install "setuptools<81" "numpy==1.23.5"
& $python -m pip install -e ".[audio,dev]"
& $python -m pip install "tensorflow==2.10.1" "basic-pitch==0.4.0"
& $python -m pip install "swift-f0==0.1.2"
& $python -m pip install --index-url "https://download.pytorch.org/whl/cpu" torch torchaudio
& $python -m pip install "pesto-pitch==2.0.1"

# CREPE 0.0.16 imports pkg_resources during setup; build isolation pulls a
# newer setuptools where that compatibility shim is absent.
& $python -m pip install --no-build-isolation "crepe==0.0.16"

$verify = @'
import basic_pitch
import crepe
import numpy
import pesto
import swift_f0
import tensorflow
import torch

print("numpy", numpy.__version__)
print("tensorflow", tensorflow.__version__)
print("crepe", getattr(crepe, "__version__", "ok"))
print("basic_pitch", getattr(basic_pitch, "__version__", "ok"))
print("swift_f0", getattr(swift_f0, "__version__", "ok"))
print("pesto", getattr(pesto, "__version__", "ok"))
print("torch", torch.__version__)
'@
$verify | & $python -
