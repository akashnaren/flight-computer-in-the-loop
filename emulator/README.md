# Emulator

Stage 4. Run C inference for the quantized detector as a periodic task on an emulated flight-class CPU, and measure instructions and cycles against a deadline.

The default stand-in is RISC-V (RV32IM) via QEMU or Renode. Most ESA flight computers have historically used SPARC LEON processors, and RISC-V is an emerging option, so this target is a flight-class stand-in. An emulator of our own is optional later.
