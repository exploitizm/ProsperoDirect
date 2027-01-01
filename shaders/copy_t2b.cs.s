// An image's texels to a buffer: see copy.inc.
//@ include copy.regs
.include "copy.inc"
    COPY_BEGIN
    BUFFER_INDEX
    LOAD_IMAGE SQ_RSRC_IMG_2D_ARRAY
    buffer_store_format_xyzw v[12:15], v8, s[24:27], 0 idxen glc
    COPY_END
