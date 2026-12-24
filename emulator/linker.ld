ENTRY(_start)

MEMORY
{
    /* Firmware, BSS, and stack stay below the bulk sample window at 0x82000000. */
    RAM (rwx) : ORIGIN = 0x80000000, LENGTH = 16M
}

PHDRS
{
    text PT_LOAD FLAGS(5); /* PF_R | PF_X */
    data PT_LOAD FLAGS(6); /* PF_R | PF_W */
}

SECTIONS
{
    .text : {
        *(.init)
        *(.text*)
    } > RAM :text

    .rodata : {
        *(.rodata*)
        *(.srodata*)
    } > RAM :text

    . = ALIGN(16);

    .data : {
        *(.data*)
        *(.sdata*)
    } > RAM :data

    .bss : {
        *(.bss*)
        *(.sbss*)
        *(COMMON)
    } > RAM :data

    . = ALIGN(16);
    _stack_top = ORIGIN(RAM) + LENGTH(RAM);

    /DISCARD/ : {
        *(.comment)
        *(.note*)
        *(.eh_frame*)
        *(.riscv.attributes)
    }
}
