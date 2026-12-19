#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
base=$PWD
sdk=$(realpath ../foam-native-parallel/cross/sdk)
export PATH="$sdk/usr/bin:$PATH"
src=$base/openfoam-OpenFOAM-v2312/src
model=$base/spalartallmarasrc-f9a17a5e
includes=(-I"$model/SpalartAllmarasRC")
for i in OpenFOAM OSspecific/MSwindows TurbulenceModels/turbulenceModels TurbulenceModels/incompressible finiteVolume meshTools fileFormats transportModels/incompressible; do includes+=(-I"$src/$i/lnInclude"); done
includes+=(-I"$src/transportModels")
dlls="$base/win/msys64/home/ofuser/OpenFOAM/OpenFOAM-v2312/platforms/win64MingwDPInt32Opt/bin"
out="$base/overlay/app/aero2d/openfoam_plugins"
mkdir -p "$out"
x86_64-w64-mingw32-g++-posix -std=gnu++14 -m64 -pthread -O3 -DNDEBUG -shared -DOPENFOAM=2312 -DWM_DP -DWM_LABEL_SIZE=32 -DNoRepository "${includes[@]}" \
 "$model/incompressible/customTurbulentTransportModels/customTurbulentTransportModels.C" "$base/mingw_compat.C" \
 -L"$dlls" -Wl,--no-undefined,--enable-runtime-pseudo-reloc,--enable-auto-import,--enable-auto-image-base,--strip-all \
 -lOpenFOAM -lPstream -lturbulenceModels -lincompressibleTurbulenceModels -lfiniteVolume -lmeshTools -lincompressibleTransportModels \
 -o "$out/libincompressibleSpalartAllmarasRC.dll"
