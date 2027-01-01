// No colour at all: for draws that only write depth, and for programs without a pixel shader.
//@ stage fs
//@ wave 64
//@ sgprs 16
//@ vgprs 4
//@ reg CX_SPI_PS_INPUT_ENA 0x2             perspective centre: one input has to be on
//@ reg CX_SPI_PS_INPUT_ADDR 0x2
//@ reg CX_SPI_BARYC_CNTL 0
//@ reg CX_SPI_SHADER_Z_FORMAT 0
//@ reg CX_SPI_SHADER_COL_FORMAT 0
//@ reg CX_CB_SHADER_MASK 0
//@ reg CX_DB_SHADER_CONTROL 0x8010         early Z then late; DUAL_QUAD_DISABLE as on every chip without RB+
//@ reg CX_PA_SC_SHADER_CONTROL 0
    exp null off, off, off, off done vm
    s_endpgm
