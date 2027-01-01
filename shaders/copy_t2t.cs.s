// An image's texels to another image: see copy.inc.
//@ include copy.regs
.include "copy.inc"
    COPY_BEGIN
    LOAD_IMAGE SQ_RSRC_IMG_2D_ARRAY
    STORE_IMAGE SQ_RSRC_IMG_2D_ARRAY
    COPY_END
