# Reproducible Build Guide — `gemma4_native.dll` / `libgemma4_native.so`

`gemma4-py` ships a prebuilt Windows DLL ([`gemma4/bin/gemma4_native.dll`](../gemma4/bin/gemma4_native.dll)) for zero-install air-gap deployment. For security audits and supply-chain verification, the DLL can be rebuilt from scratch from the **5 standalone C files** in `native/` with **zero external libraries**.

---

## 1. Source Manifest (Zero External Dependencies)

| File | Compilation ISA | Purpose |
|---|---|---|
| [`native/gemma4_native.h`](gemma4_native.h) | — | Public C ABI exported by the DLL |
| [`native/gemma4_internal.h`](gemma4_internal.h) | — | Internal structs, GGML quant block layouts, kernel vtable |
| [`native/gemma4_engine.c`](gemma4_engine.c) | Baseline x86-64 | `mmap` loader, runtime `CPUID`/`XGETBV` dispatch, Gemma 4 forward pass, PLE Q8_0 loader |
| [`native/gemma4_pool.c`](gemma4_pool.c) | Baseline x86-64 | Low-latency hybrid spin-wait thread pool (Win32 SRWLock+CV / POSIX pthread) |
| [`native/kernels_scalar.c`](kernels_scalar.c) | Baseline x86-64 | Universal scalar fallback + FP16 LUT + row dequantization |
| [`native/kernels_avx2.c`](kernels_avx2.c) | `/arch:AVX2` (`-mavx2 -mfma -mf16c`) | `AVX2` and VEX-only `AVX2_VNNI` (`vpdpbusd`) kernels (Intel Core Ultra 235U / 12th–14th Gen / AMD) |
| [`native/kernels_avx512.c`](kernels_avx512.c) | `/arch:AVX512` (`-mavx512f ... -mavx512vnni`) | `AVX512` and `AVX512_VNNI` kernels (AMD Zen 4/5, Intel Ice Lake / Sapphire Rapids+) |

> **Why Multi-TU Compilation?**  
> Compiling `gemma4_engine.c`, `gemma4_pool.c`, and `kernels_scalar.c` with **baseline x86-64** ensures the DLL's startup and CPUID detection never execute AVX2/AVX-512 instructions on older CPUs. Only `kernels_avx2.c` and `kernels_avx512.c` are compiled with SIMD flags, and their functions are called strictly behind runtime `CPUID` + `XGETBV` guards.

---

## 2. Reproducing the Windows DLL (`gemma4_native.dll`)

### Prerequisites
- **Visual Studio 2022 Build Tools** (or Community/Pro/Enterprise) with the **"Desktop development with C++"** (MSVC x64) workload.
- No CMake, no vcpkg, no third-party libraries required.

### One-Command Build
```powershell
.\native\build_win.ps1
```

### Exact Compiler & Linker Commands Executed
```bat
:: Common flags:
::   /O2 /Oi /Ot /fp:fast  - max optimization
::   /MT                   - static C runtime (zero VCRUNTIME140.dll dependency!)
::   /Brepro               - deterministic PE headers (zero random timestamps)
::   /W3 /wd4996           - clean warning level 3
::   /DGEMMA4_BUILDING_DLL - exports GEMMA4_API symbols

cl /nologo /c /O2 /Oi /Ot /fp:fast /MT /Brepro /W3 /wd4996 /DGEMMA4_BUILDING_DLL /Inative /Fo:native\build\gemma4_engine.obj  native\gemma4_engine.c
cl /nologo /c /O2 /Oi /Ot /fp:fast /MT /Brepro /W3 /wd4996 /DGEMMA4_BUILDING_DLL /Inative /Fo:native\build\gemma4_pool.obj    native\build\gemma4_pool.c
cl /nologo /c /O2 /Oi /Ot /fp:fast /MT /Brepro /W3 /wd4996 /DGEMMA4_BUILDING_DLL /Inative /Fo:native\build\kernels_scalar.obj native\kernels_scalar.c
cl /nologo /c /O2 /Oi /Ot /fp:fast /MT /Brepro /W3 /wd4996 /DGEMMA4_BUILDING_DLL /Inative /arch:AVX2    /Fo:native\build\kernels_avx2.obj   native\kernels_avx2.c
cl /nologo /c /O2 /Oi /Ot /fp:fast /MT /Brepro /W3 /wd4996 /DGEMMA4_BUILDING_DLL /Inative /arch:AVX512  /Fo:native\build\kernels_avx512.obj native\kernels_avx512.c

link /nologo /DLL /Brepro /NOCOFFGRPINFO /OPT:REF /OPT:ICF ^
     /OUT:gemma4\bin\gemma4_native.dll ^
     /IMPLIB:native\build\gemma4_native.lib ^
     native\build\gemma4_engine.obj ^
     native\build\gemma4_pool.obj ^
     native\build\kernels_scalar.obj ^
     native\build\kernels_avx2.obj ^
     native\build\kernels_avx512.obj ^
     kernel32.lib
```

### Checked-In Binary Provenance & Checksum
The prebuilt `gemma4/bin/gemma4_native.dll` committed in this repository was built with `.\native\build_win.ps1` using:
- **Toolchain**: Visual Studio 2022 Build Tools — MSVC `19.44.35207` (x64)
- **Windows SDK**: `10.0.26100.0`
- **Size**: `435,200` bytes
- **SHA-256**: `f98c3b7a65bc728de54a2f8f764310df9ed656b926d9561c98fcca1ac6cefb4f`
- **Determinism**: Verified identical SHA-256 across back-to-back builds (`/Brepro`).

---

## 3. Security & ISA Verification Audits

### A. Verify Single OS Dependency (`KERNEL32.dll` only)
```powershell
dumpbin /nologo /dependents gemma4\bin\gemma4_native.dll
```
Expected output:
```text
  Image has the following dependencies:

    KERNEL32.dll
```

### B. Verify Zero EVEX / AVX-512 Leakage in `kernels_avx2.obj` (Intel Core Ultra 235U Safety)
```powershell
dumpbin /disasm native\build\kernels_avx2.obj > native\build\avx2_disasm.txt
python -c "
import re
txt = open('native/build/avx2_disasm.txt', errors='ignore').read()
insns = re.findall(r'^\s+[0-9A-F]+:\s+([0-9A-F]{2})\b.*$', txt, re.M)
evex = sum(1 for b in insns if b == '62')
zmm  = sum(1 for l in txt.splitlines() if 'zmm' in l.lower())
print(f'total={len(insns)} evex={evex} zmm={zmm}')
assert evex == 0 and zmm == 0
"
```

### C. Verify End-to-End Parity & Unit Tests
```powershell
python -m unittest discover -s tests -v
```

---

## 4. Building on Linux (`libgemma4_native.so`)

```bash
bash native/build_linux.sh
# Produces: gemma4/bin/libgemma4_native.so
# Dependencies: libc, libm, libpthread only
```

The GitHub Actions workflow [`.github/workflows/build-and-test.yml`](../.github/workflows/build-and-test.yml) automatically runs both Windows and Linux builds from source, audits DLL dependencies and zero-EVEX safety, runs all unit tests, and verifies the air-gap bundle on every push.
