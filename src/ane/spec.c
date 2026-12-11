/* Hand-written proto3 encoder for the four Core ML NE matmul programs
 * (SPEC §5.2-5.3). Only varint (0) and length-delimited (2) wire types;
 * embedded messages are length + bytes; map entries are sub-messages with
 * 1=key, 2=value; int32/int64 values are sign-extended 64-bit varints;
 * packed repeated int64 is one length-delimited run of varints. */
#include "ane/spec.h"

#include "app/error.h"

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>

#define MIL_BOOL 1
#define MIL_STRING 2
#define MIL_FLOAT16 10
#define MIL_INT32 23
#define COREML_FLOAT16_DTYPE 65552
#define COREML_SPEC_VERSION 9
#define COREML_OPSET "CoreML8"

#define ANE_MANIFEST_UUID "6C3E2A49-5B1D-4E0F-8A27-3D9F1C4B7E62"

/* enc_value immediate kinds (Value.tensorType is always set; the
 * immediateValue tensor carries one of these). */
enum { H3I_ENC_INTS = 0, H3I_ENC_BOOL = 1, H3I_ENC_STR = 2 };

/* op_desc.const_kind: -1 = a real op, 0 = const int pair, 1 = const
 * bool. Distinct numbering from H3I_ENC_* on purpose: const ops also
 * carry an output ValueType, real ops do not. */
enum { H3I_CONST_NONE = -1, H3I_CONST_INTS = 0, H3I_CONST_BOOL = 1 };

typedef struct {
    uint8_t *buf;
    size_t len, cap;
} pbuf;

static int pb_reserve(pbuf *b, size_t n)
{
    if (b->len + n <= b->cap) {
        return 1;
    }
    size_t cap = b->cap ? b->cap * 2 : 256;
    while (cap < b->len + n) {
        cap *= 2;
    }
    uint8_t *nb = (uint8_t *)realloc(b->buf, cap);
    if (nb == NULL) {
        return 0;
    }
    b->buf = nb;
    b->cap = cap;
    return 1;
}

static int pb_raw(pbuf *b, const void *data, size_t n)
{
    if (!pb_reserve(b, n)) {
        return 0;
    }
    memcpy(b->buf + b->len, data, n);
    b->len += n;
    return 1;
}

static int pb_varint(pbuf *b, uint64_t v)
{
    uint8_t tmp[10];
    int n = 0;
    while (v > 0x7f) {
        tmp[n++] = (uint8_t)(v & 0x7f) | 0x80;
        v >>= 7;
    }
    tmp[n++] = (uint8_t)v;
    return pb_raw(b, tmp, (size_t)n);
}

static int pb_tag(pbuf *b, int field, int wire)
{
    return pb_varint(b, ((uint64_t)field << 3) | (uint64_t)wire);
}

/* varint field (wire type 0). */
static int pb_vi(pbuf *b, int field, uint64_t v)
{
    return pb_tag(b, field, 0) && pb_varint(b, v);
}

/* signed int field as sign-extended 64-bit varint. */
static int pb_si(pbuf *b, int field, int64_t v)
{
    return pb_tag(b, field, 0) && pb_varint(b, (uint64_t)v);
}

static int pb_str(pbuf *b, int field, const char *s)
{
    size_t n = strlen(s);
    return pb_tag(b, field, 2) && pb_varint(b, n) && pb_raw(b, s, n);
}

static int pb_bytes(pbuf *b, int field, const void *data, size_t n)
{
    return pb_tag(b, field, 2) && pb_varint(b, n) && pb_raw(b, data, n);
}

static int pb_embed(pbuf *b, int field, const pbuf *sub)
{
    return pb_bytes(b, field, sub->buf, sub->len);
}

static void pbuf_free(pbuf *b)
{
    free(b->buf);
    b->buf = NULL;
    b->len = b->cap = 0;
}

/* packed repeated int64: one length-delimited run of varints. */
static int pb_packed_i64(pbuf *b, int field, const int64_t *vals, int n)
{
    pbuf inner = {0};
    int ok = 1;
    for (int i = 0; i < n && ok; i++) {
        ok = pb_varint(&inner, (uint64_t)vals[i]);
    }
    if (ok) {
        ok = pb_bytes(b, field, inner.buf, inner.len);
    }
    pbuf_free(&inner);
    return ok;
}

/* TensorType: 1 dataType, 2 rank (omitted when 0),
 * 3 repeated Dimension{1 constant -> ConstantDimension{1 size}}. */
static int enc_tensor_type(pbuf *tt, int dtype, int rank,
                           const uint32_t *dims)
{
    int ok = pb_si(tt, 1, dtype);
    if (rank != 0) {
        ok = ok && pb_si(tt, 2, rank);
    }
    for (int i = 0; ok && i < rank; i++) {
        pbuf dim = {0};
        pbuf cd = {0};
        ok = ok && pb_si(&cd, 1, (int64_t)dims[i]);
        ok = ok && pb_embed(&dim, 1, &cd);
        ok = ok && pb_embed(tt, 3, &dim);
        pbuf_free(&cd);
        pbuf_free(&dim);
    }
    return ok;
}

/* ValueType wrapper: field -> {1 tensorType}. */
static int enc_value_type(pbuf *b, int field, int dtype, int rank,
                          const uint32_t *dims)
{
    pbuf tt = {0};
    int ok = enc_tensor_type(&tt, dtype, rank, dims);
    pbuf vt = {0};
    ok = ok && pb_embed(&vt, 1, &tt);
    ok = ok && pb_embed(b, field, &vt);
    pbuf_free(&tt);
    pbuf_free(&vt);
    return ok;
}

/* NamedValueType: 1 name, 2 type. */
static int enc_nv(pbuf *b, int field, const char *name, int dtype, int rank,
                  const uint32_t *dims)
{
    pbuf nv = {0};
    int ok = pb_str(&nv, 1, name);
    ok = ok && enc_value_type(&nv, 2, dtype, rank, dims);
    ok = ok && pb_embed(b, field, &nv);
    pbuf_free(&nv);
    return ok;
}

/* TensorValue: 2 ints / 3 bools / 4 strings, each {1 values}. */
static int enc_tv_ints(pbuf *b, const int64_t *vals, int n)
{
    pbuf v = {0};
    int ok = pb_packed_i64(&v, 1, vals, n);
    ok = ok && pb_bytes(b, 2, v.buf, v.len);
    pbuf_free(&v);
    return ok;
}

static int enc_tv_bool(pbuf *b, int val)
{
    /* RepeatedBools{1 values}: packed bytes under field 1. */
    pbuf rb = {0};
    uint8_t byte = val ? 1 : 0;
    int ok = pb_bytes(&rb, 1, &byte, 1);
    ok = ok && pb_bytes(b, 3, rb.buf, rb.len);
    pbuf_free(&rb);
    return ok;
}

static int enc_tv_string(pbuf *b, const char *s)
{
    pbuf v = {0};
    int ok = pb_str(&v, 1, s);
    ok = ok && pb_bytes(b, 4, v.buf, v.len);
    pbuf_free(&v);
    return ok;
}

/* Value: 2 type, 3 immediateValue{1 tensor}. */
static int enc_value(pbuf *b, int field, int dtype, int rank,
                     const uint32_t *dims, int kind, const int64_t *ivals,
                     int bval, const char *sval)
{
    pbuf v = {0};
    int ok = enc_value_type(&v, 2, dtype, rank, dims);
    pbuf iv = {0};
    pbuf tv = {0};
    if (kind == H3I_ENC_INTS) {
        ok = ok && enc_tv_ints(&tv, ivals, 2);
    } else if (kind == H3I_ENC_BOOL) {
        ok = ok && enc_tv_bool(&tv, bval);
    } else {
        ok = ok && enc_tv_string(&tv, sval);
    }
    ok = ok && pb_embed(&iv, 1, &tv);
    ok = ok && pb_embed(&v, 3, &iv);
    ok = ok && pb_embed(b, field, &v);
    pbuf_free(&tv);
    pbuf_free(&iv);
    pbuf_free(&v);
    return ok;
}

/* Argument: 1 repeated Binding{1 name}. */
static int enc_argument(pbuf *b, int field, const char *const *binds, int n)
{
    pbuf arg = {0};
    int ok = 1;
    for (int i = 0; i < n && ok; i++) {
        pbuf bind = {0};
        ok = pb_str(&bind, 1, binds[i]);
        ok = ok && pb_embed(&arg, 1, &bind);
        pbuf_free(&bind);
    }
    ok = ok && pb_embed(b, field, &arg);
    pbuf_free(&arg);
    return ok;
}

/* One Operation: 1 type, 2 inputs map (arg -> Argument), 3 outputs,
 * 5 attributes map ("val" first for consts, then "name"). */
typedef struct {
    const char *type;
    const char *const *in_args;
    const char *const *in_binds;
    int nin;
    const char *out_name;
    int out_dtype;
    uint32_t orows, ocols;
    int const_kind; /* H3I_CONST_* */
    int64_t ivals[2];
    int bval;
} op_desc;

static int emit_op(pbuf *ops, const op_desc *d)
{
    pbuf o = {0};
    int attr_field = 5;
    {
        const char *af = getenv("H3I_SPEC_ATTRFIELD");
        if (af != NULL && *af != '\0') attr_field = atoi(af);
    }
    int const_noout = getenv("H3I_SPEC_CONSTNOOUT") != NULL &&
                      getenv("H3I_SPEC_CONSTNOOUT")[0] != '\0';
    int ok = pb_str(&o, 1, d->type);
    for (int i = 0; ok && i < d->nin; i++) {
        pbuf e = {0};
        ok = pb_str(&e, 1, d->in_args[i]);
        ok = ok && enc_argument(&e, 2, &d->in_binds[i], 1);
        ok = ok && pb_bytes(&o, 2, e.buf, e.len);
        pbuf_free(&e);
    }
    if (d->const_kind == H3I_CONST_INTS && !const_noout) {
        /* a const int pair is rank 1 with two dims (SPEC §5.3). */
        uint32_t dims1[1] = {2};
        ok = ok && enc_nv(&o, 3, d->out_name, d->out_dtype, 1, dims1);
    } else if (d->const_kind == H3I_CONST_BOOL && !const_noout) {
        ok = ok && enc_nv(&o, 3, d->out_name, d->out_dtype, 0, NULL);
    } else if (d->const_kind == H3I_CONST_NONE) {
        uint32_t dims[2] = {d->orows, d->ocols};
        ok = ok && enc_nv(&o, 3, d->out_name, d->out_dtype, 2, dims);
    }
    if (d->const_kind != H3I_CONST_NONE) {
        pbuf e = {0};
        uint32_t dims1[1] = {2};
        const char *valkey = getenv("H3I_SPEC_VALKEY");
        ok = pb_str(&e, 1, (valkey != NULL && *valkey != '\0') ? valkey
                                                                : "val");
        if (d->const_kind == H3I_CONST_INTS) {
            ok = ok && enc_value(&e, 2, MIL_INT32, 1, dims1, H3I_ENC_INTS,
                                 d->ivals, 0, NULL);
        } else {
            ok = ok && enc_value(&e, 2, MIL_BOOL, 0, NULL, H3I_ENC_BOOL, NULL,
                                 d->bval, NULL);
        }
        ok = ok && pb_bytes(&o, attr_field, e.buf, e.len);
        pbuf_free(&e);
    }
    {
        pbuf e = {0};
        ok = ok && pb_str(&e, 1, "name");
        ok = ok && enc_value(&e, 2, MIL_STRING, 0, NULL, H3I_ENC_STR, NULL, 0,
                             d->out_name);
        ok = ok && pb_bytes(&o, attr_field, e.buf, e.len);
        pbuf_free(&e);
    }
    if (ok) {
        ok = pb_embed(ops, 3, &o);
    }
    pbuf_free(&o);
    return ok;
}

/* FeatureDescription: 1 name, 3 type{5 multiArrayType{1 shape, 2 dtype}}. */
static int enc_feature(pbuf *desc, int field, const char *name, uint32_t rows,
                       uint32_t cols)
{
    pbuf f = {0};
    int ok = pb_str(&f, 1, name);
    pbuf at = {0};
    int64_t shape[2] = {(int64_t)rows, (int64_t)cols};
    ok = ok && pb_packed_i64(&at, 1, shape, 2);
    ok = ok && pb_si(&at, 2, COREML_FLOAT16_DTYPE);
    pbuf ft = {0};
    ok = ok && pb_embed(&ft, 5, &at);
    pbuf_free(&at);
    ok = ok && pb_embed(&f, 3, &ft);
    pbuf_free(&ft);
    ok = ok && pb_embed(desc, field, &f);
    pbuf_free(&f);
    return ok;
}

static int mkdir_p(const char *path)
{
    char tmp[1024];
    size_t n = strlen(path);
    if (n >= sizeof tmp) {
        return 0;
    }
    memcpy(tmp, path, n + 1);
    for (size_t i = 1; i < n; i++) {
        if (tmp[i] == '/') {
            tmp[i] = '\0';
            if (mkdir(tmp, 0755) != 0 && errno != EEXIST) {
                return 0;
            }
            tmp[i] = '/';
        }
    }
    if (mkdir(tmp, 0755) != 0 && errno != EEXIST) {
        return 0;
    }
    return 1;
}

static int write_file(const char *path, const void *data, size_t n)
{
    FILE *f = fopen(path, "wb");
    if (f == NULL) {
        return 0;
    }
    size_t w = fwrite(data, 1, n, f);
    fclose(f);
    return w == n;
}

static const char MANIFEST[] =
    "{\n"
    "    \"fileFormatVersion\": \"1.0.0\",\n"
    "    \"itemInfoEntries\": {\n"
    "        \"" ANE_MANIFEST_UUID "\": {\n"
    "            \"author\": \"com.apple.CoreML\",\n"
    "            \"description\": \"CoreML Model Specification\",\n"
    "            \"name\": \"model.mlmodel\",\n"
    "            \"path\": \"com.apple.CoreML/model.mlmodel\"\n"
    "        }\n"
    "    },\n"
    "    \"rootModelIdentifier\": \"" ANE_MANIFEST_UUID "\"\n"
    "}\n";

/* Emits one slice group: the const int pair <prefix>_<k>_begin /
 * <prefix>_<k>_end and the slice_by_index <prefix>_<k> of `src`
 * (SPEC §5.2). The consts hold the ranges [b0,b1] and [e0,e1]; the
 * slice output is [orows, ocols]. Returns 0 on allocation failure. */
static int emit_slice_group(pbuf *ops, const char *prefix, uint32_t k,
                            const char *src, int64_t b0, int64_t b1,
                            int64_t e0, int64_t e1, uint32_t orows,
                            uint32_t ocols)
{
    op_desc d;
    char nm[96], b1n[96], b2n[96];
    const char *ia[3] = {"x", "begin", "end"};

    memset(&d, 0, sizeof d);
    d.type = "const";
    d.out_dtype = MIL_INT32;
    d.const_kind = H3I_CONST_INTS;
    d.orows = 2;
    snprintf(nm, sizeof nm, "%s_%u_begin", prefix, k);
    d.out_name = nm;
    d.ivals[0] = b0;
    d.ivals[1] = b1;
    if (!emit_op(ops, &d)) {
        return 0;
    }
    snprintf(nm, sizeof nm, "%s_%u_end", prefix, k);
    d.out_name = nm;
    d.ivals[0] = e0;
    d.ivals[1] = e1;
    if (!emit_op(ops, &d)) {
        return 0;
    }
    snprintf(b1n, sizeof b1n, "%s_%u_begin", prefix, k);
    snprintf(b2n, sizeof b2n, "%s_%u_end", prefix, k);
    const char *ib[3] = {src, b1n, b2n};
    snprintf(nm, sizeof nm, "%s_%u", prefix, k);
    memset(&d, 0, sizeof d);
    d.type = "slice_by_index";
    d.const_kind = H3I_CONST_NONE;
    d.in_args = ia;
    d.in_binds = ib;
    d.nin = 3;
    d.out_name = nm;
    d.out_dtype = MIL_FLOAT16;
    d.orows = orows;
    d.ocols = ocols;
    return emit_op(ops, &d);
}

/* 1. Column slices of x: P chunks of H3I_ANE_CHUNK columns each. */
static int emit_x_slices(pbuf *ops, uint32_t rows, uint32_t P)
{
    for (uint32_t k = 0; k < P; k++) {
        if (!emit_slice_group(ops, "x", k, "x", 0,
                              (int64_t)(k * H3I_ANE_CHUNK), (int64_t)rows,
                              (int64_t)((k + 1) * H3I_ANE_CHUNK), rows,
                              H3I_ANE_CHUNK)) {
            return 0;
        }
    }
    return 1;
}

/* 2. Split sums: per-chunk matmuls of x against each weight matrix,
 * folded into a running total (SPEC §5.2). mlpin has two matrices
 * (wg, wu); the other ops have one. `cout` is the output width for
 * non-mlpin models. */
static int emit_weight_splits(pbuf *ops, int model, uint32_t rows,
                              uint32_t cout, uint32_t P)
{
    for (int s = 0; s < (model == 2 ? 2 : 1); s++) {
        const char *w = model == 2 ? (s == 0 ? "wg" : "wu") : "w";
        const char *sum = model == 2 ? (s == 0 ? "gate" : "up") : "y";
        uint32_t sc = model == 2 ? 14336 : cout;
        for (uint32_t k = 0; k < P; k++) {
            if (!emit_slice_group(ops, w, k, w, (int64_t)(k * H3I_ANE_CHUNK),
                                  0, (int64_t)((k + 1) * H3I_ANE_CHUNK),
                                  (int64_t)sc, H3I_ANE_CHUNK, sc)) {
                return 0;
            }
            op_desc d;
            memset(&d, 0, sizeof d);
            char nm[96];
            const char *ia2[4] = {"x", "y", "transpose_x", "transpose_y"};
            char tx[96], ty[96], pk[96];
            snprintf(tx, sizeof tx, "%s_product_%u_transpose_x", sum, k);
            snprintf(ty, sizeof ty, "%s_product_%u_transpose_y", sum, k);
            snprintf(pk, sizeof pk, "%s_product_%u", sum, k);
            /* matmul binds: x=<x_k>, y=<w_k>, transpose_x, transpose_y */
            char xk[64], wk[96];
            snprintf(xk, sizeof xk, "x_%u", k);
            snprintf(wk, sizeof wk, "%s_%u", w, k);
            const char *ibm[4] = {xk, wk, tx, ty};
            memset(&d, 0, sizeof d);
            d.type = "const";
            snprintf(nm, sizeof nm, "%s", tx);
            d.out_name = nm;
            d.out_dtype = MIL_BOOL;
            d.const_kind = H3I_CONST_BOOL;
            d.bval = 0;
            if (!emit_op(ops, &d)) {
                return 0;
            }
            snprintf(nm, sizeof nm, "%s", ty);
            d.out_name = nm;
            d.const_kind = H3I_CONST_BOOL;
            d.bval = 0; /* SPEC §5.2: transpose_y is false */
            if (!emit_op(ops, &d)) {
                return 0;
            }
            snprintf(nm, sizeof nm, "%s", pk);
            memset(&d, 0, sizeof d);
            d.type = "matmul";
            d.const_kind = H3I_CONST_NONE;
            d.in_args = ia2;
            d.in_binds = ibm;
            d.nin = 4;
            d.out_name = nm;
            d.out_dtype = MIL_FLOAT16;
            d.orows = rows;
            d.ocols = sc;
            if (!emit_op(ops, &d)) {
                return 0;
            }
            if (k > 0) {
                char prev[96], cur[96], an[96];
                /* the running total is product_0 after k==0, sum_{k-1}
                 * after that (SPEC §5.2 split_sum). */
                if (k - 1 == 0) {
                    snprintf(prev, sizeof prev, "%s_product_0", sum);
                } else {
                    snprintf(prev, sizeof prev, "%s_sum_%u", sum, k - 1);
                }
                snprintf(cur, sizeof cur, "%s_product_%u", sum, k);
                snprintf(an, sizeof an, k + 1 == P ? "%s" : "%s_sum_%u", sum,
                         k);
                const char *ia3[2] = {"x", "y"};
                const char *ib2[2] = {prev, cur};
                memset(&d, 0, sizeof d);
                d.type = "add";
                d.const_kind = H3I_CONST_NONE;
                d.in_args = ia3;
                d.in_binds = ib2;
                d.nin = 2;
                d.out_name = an;
                d.out_dtype = MIL_FLOAT16;
                d.orows = rows;
                d.ocols = sc;
                if (!emit_op(ops, &d)) {
                    return 0;
                }
            }
        }
    }
    return 1;
}

/* 3. mlpin body: silu(gate) * up -> y (SPEC §5.2). */
static int emit_mlpin_body(pbuf *ops, uint32_t rows)
{
    op_desc d;
    memset(&d, 0, sizeof d);
    const char *ia[1] = {"x"};
    const char *ib[1] = {"gate"};
    d.type = "silu";
    d.const_kind = H3I_CONST_NONE;
    d.in_args = ia;
    d.in_binds = ib;
    d.nin = 1;
    d.out_name = "activated";
    d.out_dtype = MIL_FLOAT16;
    d.orows = rows;
    d.ocols = 14336;
    if (!emit_op(ops, &d)) {
        return 0;
    }
    const char *ia2[2] = {"x", "y"};
    const char *ib2[2] = {"activated", "up"};
    memset(&d, 0, sizeof d);
    d.type = "mul";
    d.const_kind = H3I_CONST_NONE;
    d.in_args = ia2;
    d.in_binds = ib2;
    d.nin = 2;
    d.out_name = "y";
    d.out_dtype = MIL_FLOAT16;
    d.orows = rows;
    d.ocols = 14336;
    return emit_op(ops, &d);
}

/* Function / Program / ModelDescription / Model assembly; `out` receives
 * the serialized Model. Fails only on allocation failure. */
static int encode_model(int model, uint32_t rows, uint32_t cin, uint32_t cout,
                        const pbuf *ops, pbuf *out)
{
    pbuf fn = {0}, blk = {0}, bs = {0}, prog = {0}, fe = {0}, md = {0};
    uint32_t fd[2] = {rows, cin};
    /* Function: 1 inputs, 2 opset, 3 block_specializations. */
    int ok = enc_nv(&fn, 1, "x", MIL_FLOAT16, 2, fd);
    if (model == 2) {
        uint32_t wd[2] = {cin, 14336};
        ok = ok && enc_nv(&fn, 1, "wg", MIL_FLOAT16, 2, wd);
        ok = ok && enc_nv(&fn, 1, "wu", MIL_FLOAT16, 2, wd);
    } else {
        fd[0] = cin;
        fd[1] = cout;
        ok = ok && enc_nv(&fn, 1, "w", MIL_FLOAT16, 2, fd);
    }
    ok = ok && pb_str(&fn, 2, COREML_OPSET);
    ok = ok && pb_str(&blk, 2, "y");
    /* ops already holds the repeated field-3 entries; append verbatim. */
    ok = ok && pb_raw(&blk, ops->buf, ops->len);
    ok = ok && pb_str(&bs, 1, COREML_OPSET);
    ok = ok && pb_embed(&bs, 2, &blk);
    ok = ok && pb_embed(&fn, 3, &bs);
    /* Program: 1 version, 2 functions map. */
    ok = ok && pb_vi(&prog, 1, 1);
    ok = ok && pb_str(&fe, 1, "main");
    ok = ok && pb_embed(&fe, 2, &fn);
    ok = ok && pb_embed(&prog, 2, &fe);
    /* ModelDescription: 1 inputs (repeated), 10 output. */
    ok = ok && enc_feature(&md, 1, "x", rows, cin);
    if (model == 2) {
        ok = ok && enc_feature(&md, 1, "wg", cin, 14336);
        ok = ok && enc_feature(&md, 1, "wu", cin, 14336);
    } else {
        ok = ok && enc_feature(&md, 1, "w", cin, cout);
    }
    ok = ok && enc_feature(&md, 10, "y", rows, cout);
    /* Model: 1 specificationVersion, 2 description, 502 mlProgram. */
    ok = ok && pb_vi(out, 1, COREML_SPEC_VERSION);
    ok = ok && pb_embed(out, 2, &md);
    ok = ok && pb_embed(out, 502, &prog);
    pbuf_free(&fn);
    pbuf_free(&blk);
    pbuf_free(&bs);
    pbuf_free(&prog);
    pbuf_free(&fe);
    pbuf_free(&md);
    return ok;
}

/* Package layout: <dir>/model.mlpackage/{Manifest.json,
 * Data/com.apple.CoreML/model.mlmodel}. */
static int write_package(const char *dir, const pbuf *modelbuf, char *error,
                         size_t error_size)
{
    char path[1024];
    char sub[1024];
    snprintf(path, sizeof path, "%s/model.mlpackage", dir);
    if (!mkdir_p(path)) {
        h3i_fail(error, error_size, "ANE spec: cannot create %s", path);
        return 0;
    }
    snprintf(sub, sizeof sub, "%s/Data/com.apple.CoreML", path);
    if (!mkdir_p(sub)) {
        h3i_fail(error, error_size, "ANE spec: cannot create %s", sub);
        return 0;
    }
    snprintf(sub, sizeof sub, "%s/Manifest.json", path);
    int ok = write_file(sub, MANIFEST, sizeof MANIFEST - 1);
    snprintf(sub, sizeof sub, "%s/Data/com.apple.CoreML/model.mlmodel", path);
    ok = ok && write_file(sub, modelbuf->buf, modelbuf->len);
    if (!ok) {
        h3i_fail(error, error_size, "ANE spec: cannot write package under %s",
                 dir);
        return 0;
    }
    return 1;
}

int h3i_ane_spec_write(int model, uint32_t rows, const char *dir,
                       char *error, size_t error_size)
{
    static const uint32_t CIN[4] = {5376, 7168, 5376, 14336};
    static const uint32_t COUT[4] = {21504, 5376, 14336, 5376};
    uint32_t cin = CIN[model], cout = COUT[model];
    uint32_t P = cin / H3I_ANE_CHUNK;
    pbuf ops = {0};
    int ok = emit_x_slices(&ops, rows, P);
    ok = ok && emit_weight_splits(&ops, model, rows, cout, P);
    ok = ok && (model != 2 || emit_mlpin_body(&ops, rows));
    if (!ok) {
        pbuf_free(&ops);
        h3i_fail(error, error_size, "ANE spec: out of memory");
        return 0;
    }

    /* Debug bisect: H3I_SPEC_BISECT=N keeps only the first N field-3
     * operation entries (every prefix is self-contained: definitions
     * precede uses). */
    {
        const char *bis = getenv("H3I_SPEC_BISECT");
        if (bis != NULL && *bis != '\0') {
            int keep = atoi(bis);
            pbuf trimmed = {0};
            size_t i = 0;
            int n = 0;
            while (i < ops.len && n < keep) {
                if (ops.buf[i] != 0x1a) {
                    break;
                }
                size_t j = i + 1;
                uint64_t ln = 0;
                int sh = 0;
                while (j < ops.len && (ops.buf[j] & 0x80) != 0) {
                    ln |= (uint64_t)(ops.buf[j] & 0x7f) << sh;
                    sh += 7;
                    j++;
                }
                if (j >= ops.len) {
                    break; /* truncated varint: keep what we have */
                }
                ln |= (uint64_t)ops.buf[j] << sh;
                j++;
                size_t end = j + ln;
                if (end > ops.len) {
                    break;
                }
                if (!pb_raw(&trimmed, ops.buf + i, end - i)) {
                    n = -1;
                    break;
                }
                i = end;
                n++;
            }
            pbuf_free(&ops);
            if (n < 0) {
                h3i_fail(error, error_size, "ANE spec: bisect walk failed");
                return 0;
            }
            ops = trimmed;
        }
    }

    pbuf modelbuf = {0};
    if (!encode_model(model, rows, cin, cout, &ops, &modelbuf)) {
        pbuf_free(&ops);
        pbuf_free(&modelbuf);
        h3i_fail(error, error_size, "ANE spec: out of memory");
        return 0;
    }
    pbuf_free(&ops);
    int wok = write_package(dir, &modelbuf, error, error_size);
    pbuf_free(&modelbuf);
    return wok;
}