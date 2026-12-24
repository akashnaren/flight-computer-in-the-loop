# Emulator

Stage 4. Run C inference for the quantized detector as a periodic task on an emulated flight-class CPU, and measure instructions and cycles against a deadline.

The target is RISC-V RV32IM with Zicsr, built by `riscv64-unknown-elf-gcc` and run on `qemu-system-riscv32 -machine virt`. RISC-V is a flight-class stand-in. Most ESA flight computers have historically used SPARC LEON processors.

```bash
make -C emulator
python -m pipeline.stage4 --data-dir data
```

The firmware uses static allocation only. Weights come from `quantization/headers/`. The linker keeps code, BSS, and the stack inside `0x80000000`–`0x81000000`. Mission samples are loaded at `0x82000000` so the downward-growing stack cannot overwrite them. `PHDRS` splits the image into an RX text segment and an RW data segment. Design notes are in `docs/design/stage4.md`.
