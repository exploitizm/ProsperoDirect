/* Layout of a title for third_party/ps5link, written from what its module.c asks for:
   - .text at address 0, in a page of the file of its own; the entry point must not be 0
   - .eh_frame_hdr first in the read-only segment: that segment's place in the file is taken from it
   - .got and its like start a segment of their own, with room behind them for the process parameters ps5link writes there
   - .dynamic starts the last segment, which also has the writable data
   The symbol and relocation tables are written anew by ps5link, so they may lie behind the read-only data. */
PAGE = 0x4000;
PARAMETERS = 0x800;

PHDRS
{
    code      PT_LOAD    FLAGS(5);
    constant  PT_LOAD    FLAGS(4);
    relocated PT_LOAD    FLAGS(6);
    writable  PT_LOAD    FLAGS(6);
    dyn       PT_DYNAMIC FLAGS(6);
}

SECTIONS
{
    .text 0 : ALIGN(PAGE) { . = . + 64; *(.text) *(.text.*) } :code
    .plt : { *(.plt) *(.plt.*) } :code

    .eh_frame_hdr ALIGN(PAGE) : { *(.eh_frame_hdr) } :constant
    .rodata : { *(.rodata) *(.rodata.*) } :constant
    .eh_frame : { *(.eh_frame) } :constant
    .dynstr : { *(.dynstr) } :constant
    .dynsym : { *(.dynsym) } :constant
    .gnu.hash : { *(.gnu.hash) } :constant
    .hash : { *(.hash) } :constant
    .rela.plt : { *(.rela.plt) } :constant
    .rela.dyn : { *(.rela.dyn) } :constant

    .got ALIGN(PAGE) : { *(.got) } :relocated
    .got.plt : { *(.got.plt) } :relocated
    .data.rel.ro : { *(.data.rel.ro) *(.data.rel.ro.*) } :relocated

    .dynamic ALIGN(. + PARAMETERS, PAGE) : { *(.dynamic) } :writable :dyn
    .data : { *(.data) *(.data.*) } :writable
    .bss : { *(.bss) *(.bss.*) *(COMMON) } :writable

    /DISCARD/ : { *(.note) *(.note.*) *(.comment) }
}
