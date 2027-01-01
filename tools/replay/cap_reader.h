// Clean-room streaming reader for zstd-compressed NVN2 capture streams (version 1).
// Returns structured error codes on malformed or truncated inputs; never asserts on untrusted data.
#pragma once

#include <stddef.h>
#include <stdint.h>
#include "cap_types.h"

typedef enum {
    CAP_OK = 0,
    CAP_ERR_IO = -1,
    CAP_ERR_OOM = -2,
    CAP_ERR_ZSTD = -3,
    CAP_ERR_EOF = -4,
    CAP_ERR_BAD_MAGIC = -5,
    CAP_ERR_BAD_VERSION = -6,
    CAP_ERR_BAD_RECORD = -7,
    CAP_ERR_BAD_OP_STREAM = -8,
    CAP_ERR_BAD_FIXUP = -9,
    CAP_ERR_CALLBACK_ABORT = -10
} CapResult;

const char *cap_result_str(CapResult r);

typedef struct CapReader CapReader;

// One decoded recording inside a CAP_SUBMIT record.
// Pointer fix-ups (pinned PdirectNvn2Tex* fields) have already been validated and patched to point into
// the reader's per-serial pin table (valid for the lifetime of the CapReader).
typedef struct {
    const uint8_t *ops;     // 8-byte aligned op stream starting at CAP_OP_BEGIN and ending at CAP_OP_END
    uint64_t       bytes;
    uint64_t       nfix;
} CapSubmitRec;

// Callbacks for streaming record consumption. Any callback may be NULL to skip that record type.
// Returning non-zero from a callback stops reading with CAP_ERR_CALLBACK_ABORT.
typedef struct {
    int (*on_meta)(void *ctx, const CapMeta *meta);
    int (*on_mem)(void *ctx, uint64_t addr, const uint8_t *data, uint64_t len);
    int (*on_zero)(void *ctx, uint64_t addr, uint64_t len);
    int (*on_pool_init)(void *ctx, uint64_t pool_addr);
    int (*on_pool_fini)(void *ctx, uint64_t pool_addr);
    int (*on_mapv)(void *ctx, uint64_t vpool_addr, const CapMappingReq *reqs, uint64_t count);
    int (*on_texreg)(void *ctx, const CapTexReg *reg);
    int (*on_sampreg)(void *ctx, int32_t id, const PdirectNvn2SampPar *par);
    int (*on_texrel)(void *ctx, const PdirectNvn2Tex *tex);
    int (*on_progrel)(void *ctx, uint64_t prog_addr);
    int (*on_submit)(void *ctx, const CapSubmitRec *recs, uint64_t nrecs);
    int (*on_present)(void *ctx, const CapPresent *pres);
    int (*on_wtex)(void *ctx, const CapWtex *wtex, const uint8_t *data);
    int (*on_wimg)(void *ctx, const CapWimg *wimg, const uint8_t *data);
    int (*on_gwritten)(void *ctx, uint64_t addr, uint64_t size);
    int (*on_gpumem)(void *ctx, uint64_t addr, const uint8_t *data, uint64_t len);
    int (*on_sparse)(void *ctx, const uint8_t *key, uint64_t klen, const uint8_t *data, uint64_t len);
    int (*on_finish)(void *ctx);
    int (*on_frame)(void *ctx, uint64_t frame_num);
    // Optional: notified for every record header before dispatch (even if payload callback is NULL).
    int (*on_record_hdr)(void *ctx, const CapHdr *hdr);
} CapCallbacks;

typedef struct {
    // If non-zero, payloads for CAP_WTEX, CAP_WIMG, CAP_GPUMEM, CAP_SPARSE are streamed/skipped
    // without allocating multi-MiB buffers; callbacks receive data == NULL for skipped payloads.
    int skip_bulk_payloads;
    // If non-zero, retain decoded CAP_SUBMIT op buffers for the lifetime of the reader
    // (needed by replay; leave 0 for streaming audit to keep RAM flat).
    int retain_submit_buffers;
    // Maximum single record payload size accepted (0 = default 512 MiB).
    uint64_t max_record_bytes;
} CapReaderOpts;

typedef struct {
    uint64_t rec_count[CAP_LAST + 1];
    uint64_t rec_bytes[CAP_LAST + 1];
    uint64_t total_records;
    uint64_t total_uncompressed_bytes;
    uint64_t pinned_textures;
    uint64_t unknown_records;
} CapReaderStats;

CapResult cap_reader_open(const char *path, const CapReaderOpts *opts, CapReader **out);
CapResult cap_reader_run(CapReader *r, const CapCallbacks *cb, void *ctx);
void      cap_reader_stats(const CapReader *r, CapReaderStats *out);
const char *cap_reader_last_error(const CapReader *r);
void      cap_reader_close(CapReader *r);

// Validate an op stream buffer [ops, ops + bytes) and verify all op headers stay in bounds,
// are 8-byte aligned, and terminate at CAP_OP_END. Returns CAP_OK or CAP_ERR_BAD_OP_STREAM.
CapResult cap_validate_op_stream(const uint8_t *ops, uint64_t bytes, uint64_t *out_op_count);

// Helper: walk one op stream invoking fn for each op.
typedef int (*CapOpVisitFn)(void *ctx, const CapOpHdr *hdr, const void *payload, uint64_t payload_bytes);
CapResult cap_walk_ops(const uint8_t *ops, uint64_t bytes, CapOpVisitFn fn, void *ctx);
