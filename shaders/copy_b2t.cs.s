// A buffer's elements to an image: see copy.inc.
//@ include copy.regs
.include "copy.inc"
    COPY_BEGIN
    BUFFER_INDEX
    s_waitcnt lgkmcnt(0)
    buffer_load_format_xyzw v[12:15], v8, s[16:19], 0 idxen
    s_waitcnt vmcnt(0)
    STORE_IMAGE SQ_RSRC_IMG_2D_ARRAY
    COPY_END
