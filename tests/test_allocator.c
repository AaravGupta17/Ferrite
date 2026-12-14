// tests/test_allocator.c
#include <stdio.h>
#include <assert.h>
#include <stdint.h>
#include <string.h>
#include "../core/allocator.h"

#define ARENA_SIZE (1024 * 1024)  /* 1MB test arena */
static unsigned char arena_buf[ARENA_SIZE] __attribute__((aligned(64)));


static void test_basic_alloc(void) {
    FeArena a;
    fe_arena_init(&a, arena_buf, ARENA_SIZE);

    void *p1 = fe_arena_alloc(&a, 64, 8);
    void *p2 = fe_arena_alloc(&a, 128, 8);

    assert(p1 != NULL);
    assert(p2 != NULL);
    assert((uintptr_t)p1 % 8 == 0);   /* alignment respected */
    assert((uintptr_t)p2 % 8 == 0);
    assert((unsigned char *)p2 >= (unsigned char *)p1 + 64);

    printf("PASS test_basic_alloc\n");
}

static void test_alignment(void) {
    FeArena a;
    fe_arena_init(&a, arena_buf, ARENA_SIZE);

    /* Force a misaligned starting offset */
    fe_arena_alloc(&a, 3, 1);

    void *p = fe_arena_alloc(&a, 16, 64);
    assert(p != NULL);
    assert((uintptr_t)p % 64 == 0);   /* must be 64-byte aligned */

    printf("PASS test_alignment\n");
}

static void test_reset(void) {
    FeArena a;
    fe_arena_init(&a, arena_buf, ARENA_SIZE);

    void *p1 = fe_arena_alloc(&a, 256, 8);
    assert(fe_arena_used(&a) > 0);

    fe_arena_reset(&a);
    assert(fe_arena_used(&a) == 0);

    /* After reset, same address should be returned */
    void *p2 = fe_arena_alloc(&a, 256, 8);
    assert(p1 == p2);

    printf("PASS test_reset\n");
}

static void test_exhaustion(void) {
    FeArena a;
    unsigned char small_buf[128];
    fe_arena_init(&a, small_buf, 128);

    void *p1 = fe_arena_alloc(&a, 64, 8);
    void *p2 = fe_arena_alloc(&a, 64, 8);
    void *p3 = fe_arena_alloc(&a, 8, 8);   /* should fail */

    assert(p1 != NULL);
    assert(p2 != NULL);
    assert(p3 == NULL);

    printf("PASS test_exhaustion\n");
}

static void test_arena_tensor(void) {
    FeArena a;
    fe_arena_init(&a, arena_buf, ARENA_SIZE);

    int shape[] = {3, 4};
    FeTensor *t = fe_arena_alloc_tensor(&a, DTYPE_FLOAT32, 2, shape);

    assert(t != NULL);
    assert(t->owns_data == false);
    assert(t->strides[0] == 4);
    assert(t->strides[1] == 1);
    assert(t->nbytes == 3 * 4 * 4);

    /* Write and read back */
    int idx[] = {1, 2};
    fe_tensor_set_f32(t, idx, 99.0f);
    assert(fe_tensor_get_f32(t, idx) == 99.0f);

    size_t used = fe_arena_used(&a);
    fe_arena_reset(&a);
    assert(fe_arena_used(&a) == 0);
    assert(fe_arena_peak(&a) == used);  /* peak preserved */

    printf("PASS test_arena_tensor\n");
}

/* F-05: invalid shapes are rejected before the arena is touched — offset,
 * peak and contents all unchanged — for both arena tensor constructors. */
static void test_arena_tensor_shape_validation(void) {
    FeArena a;
    fe_arena_init(&a, arena_buf, ARENA_SIZE);
    assert(fe_arena_alloc(&a, 40, 8));          /* non-zero starting offset */
    const size_t used0 = fe_arena_used(&a), peak0 = fe_arena_peak(&a);
    for (size_t i = used0; i < 4096; i++) arena_buf[i] = 0x5A;
    static float flash[4];

    int big[FERRITE_MAX_DIMS + 1];
    for (int i = 0; i <= FERRITE_MAX_DIMS; i++) big[i] = 2;
    int neg[] = {4, -1};
    int wrap[] = {1 << 20, 1 << 20, 1 << 20, 1 << 20};  /* bytes wrap to 0 */
    int count[] = {65536, 32768};                       /* 2^31 elements */
    int stride[] = {0, 65536, 32768};                   /* 0 elements, stride 2^31 */
    struct { FeDtype dt; int ndim; const int *shape; } bad[] = {
        {DTYPE_FLOAT32, 0, big}, {DTYPE_FLOAT32, -1, big},
        {DTYPE_FLOAT32, FERRITE_MAX_DIMS + 1, big},
        {DTYPE_FLOAT32, 2, neg}, {DTYPE_FLOAT32, 4, wrap},
        {DTYPE_INT8, 2, count}, {DTYPE_FLOAT32, 3, stride},
        {(FeDtype)99, 2, big}, {DTYPE_FLOAT32, 2, NULL},
    };
    for (size_t i = 0; i < sizeof bad / sizeof bad[0]; i++) {
        assert(fe_arena_alloc_tensor(&a, bad[i].dt, bad[i].ndim, bad[i].shape) == NULL);
        assert(fe_arena_alloc_tensor_view(&a, bad[i].dt, bad[i].ndim, bad[i].shape,
                                          flash) == NULL);
        assert(fe_arena_used(&a) == used0 && fe_arena_peak(&a) == peak0);
    }
    for (size_t i = used0; i < 4096; i++) assert(arena_buf[i] == 0x5A);

    /* Valid shapes, including a zero extent and the stride boundary. */
    int ok[] = {0, 65535, 32768};
    FeTensor *t = fe_arena_alloc_tensor(&a, DTYPE_FLOAT32, 3, ok);
    assert(t && t->nbytes == 0 && t->strides[0] == 2147450880 && t->strides[1] == 32768);
    FeTensor *v = fe_arena_alloc_tensor_view(&a, DTYPE_FLOAT32, 1, (int[]){4}, flash);
    assert(v && v->data == flash && v->nbytes == sizeof flash && v->strides[0] == 1);
    printf("PASS test_arena_tensor_shape_validation\n");
}

/* ------------------------------------------------------------------------
 * F-06: arena safety and failure atomicity.
 *
 * Every arena below sits inside g_buf between two guard regions. Tests write
 * a tag through every pointer they get back, so an allocation that strayed
 * outside its arena would clobber a guard (and ASan would see it too).
 * ------------------------------------------------------------------------ */

#define GUARD 256
#define CAP   8192
#define SKEW_MAX 64
static unsigned char g_buf[GUARD + SKEW_MAX + CAP + GUARD] __attribute__((aligned(64)));
static unsigned char g_snap[CAP];

#define GUARD_BYTE 0xA5

/* Fill the whole buffer (guards included) and open an arena of `cap` bytes
 * whose base address is `skew` bytes past a 64-byte boundary. */
static unsigned char *guarded_arena(FeArena *a, size_t skew, size_t cap) {
    assert(skew < SKEW_MAX && cap <= CAP);
    memset(g_buf, GUARD_BYTE, sizeof g_buf);
    unsigned char *base = g_buf + GUARD + skew;
    assert(fe_arena_init(a, base, cap) == FE_OK);
    assert(((uintptr_t)base & 63u) == skew);
    return base;
}

/* Everything outside [base, base + cap) is still the guard pattern. */
static void check_guards(const FeArena *a) {
    for (unsigned char *p = g_buf; p < a->base; p++) assert(*p == GUARD_BYTE);
    for (unsigned char *p = a->base + a->size; p < g_buf + sizeof g_buf; p++)
        assert(*p == GUARD_BYTE);
}

typedef struct { unsigned char *base; size_t size, offset, peak; } Snap;

static Snap snap(const FeArena *a) {
    memcpy(g_snap, a->base, a->size);
    return (Snap){a->base, a->size, a->offset, a->peak};
}

/* A failed call changed nothing: metadata, contents, guards. */
static void check_unchanged(const FeArena *a, Snap s) {
    assert(a->base == s.base && a->size == s.size);
    assert(a->offset == s.offset && a->peak == s.peak);
    assert(memcmp(g_snap, a->base, a->size) == 0);
    check_guards(a);
}

/* Allocate, check the address and bounds, then tag the bytes. */
static unsigned char *alloc_ok(FeArena *a, size_t size, size_t align,
                               unsigned char tag) {
    const size_t before = a->offset;
    unsigned char *p = fe_arena_alloc(a, size, align);
    assert(p != NULL);
    assert((uintptr_t)p % align == 0);                   /* the address itself */
    assert(p >= a->base + before);                       /* never below the bump */
    assert((size_t)(p - a->base) <= a->size);
    assert(size <= a->size - (size_t)(p - a->base));     /* end inside arena */
    assert(a->offset == (size_t)(p - a->base) + size);   /* bump lands at end */
    assert((size_t)(p - (a->base + before)) < align);    /* minimal padding */
    memset(p, tag, size);
    return p;
}

static void test_exact_fit_and_overflow_by_one(void) {
    FeArena a;
    unsigned char *base = guarded_arena(&a, 0, 128);
    unsigned char *p1 = alloc_ok(&a, 100, 1, 0x11);
    unsigned char *p2 = alloc_ok(&a, 28, 1, 0x22);       /* exactly fills it */
    assert(p1 == base && p2 == base + 100 && fe_arena_used(&a) == 128);
    Snap s = snap(&a);
    assert(fe_arena_alloc(&a, 1, 1) == NULL);
    check_unchanged(&a, s);

    fe_arena_reset(&a);
    alloc_ok(&a, 100, 1, 0x33);
    s = snap(&a);
    assert(fe_arena_alloc(&a, 29, 1) == NULL);           /* one byte too many */
    check_unchanged(&a, s);
    assert(alloc_ok(&a, 28, 1, 0x44) == base + 100);     /* next fit is where expected */
    check_guards(&a);
    printf("PASS test_exact_fit_and_overflow_by_one\n");
}

static void test_zero_byte_and_zero_capacity(void) {
    FeArena a;
    unsigned char *base = guarded_arena(&a, 1, 64);      /* base is odd */
    assert(fe_arena_alloc(&a, 0, 1) == base && a.offset == 0);
    /* Zero bytes still align: the padding is consumed, nothing else. */
    unsigned char *z = fe_arena_alloc(&a, 0, 64);
    assert(z == base + 63 && a.offset == 63 && (uintptr_t)z % 64 == 0);
    alloc_ok(&a, 1, 1, 0x55);                            /* now exactly full */
    assert(fe_arena_alloc(&a, 0, 1) == base + 64);       /* one past the end, valid */
    assert(a.offset == 64);
    /* base + 64 is 1 mod 64, so a 64-aligned zero-byte block does not fit. */
    Snap s = snap(&a);
    assert(fe_arena_alloc(&a, 0, 64) == NULL);
    check_unchanged(&a, s);

    /* A zero-capacity arena cannot be initialised ... */
    FeArena zc;
    assert(fe_arena_init(&zc, g_buf, 0) == FE_ERR_NULL);
    /* ... and a hand-built one only satisfies zero-byte requests. */
    zc = (FeArena){g_buf, 0, 0, 0};
    assert(fe_arena_alloc(&zc, 0, 1) == g_buf);
    assert(fe_arena_alloc(&zc, 1, 1) == NULL);
    assert(zc.offset == 0 && zc.peak == 0);
    check_guards(&a);
    printf("PASS test_zero_byte_and_zero_capacity\n");
}

/* Every power-of-two alignment up to 4096, from every base misalignment. */
static void test_alignment_every_base(void) {
    for (size_t skew = 0; skew < SKEW_MAX; skew++) {
        for (size_t align = 1; align <= 4096; align <<= 1) {
            FeArena a;
            unsigned char *base = guarded_arena(&a, skew, CAP);
            alloc_ok(&a, 1, 1, 0x66);                    /* misalign the bump */
            unsigned char *p = alloc_ok(&a, 7, align, 0x77);
            assert(p >= base + 1);
            check_guards(&a);
        }
    }
    printf("PASS test_alignment_every_base\n");
}

/* Mixed sizes and alignments in sequence: every block aligned, disjoint and
 * in bounds, and every earlier block's bytes survive every later one. */
static void test_alignment_mixed_sequence(void) {
    static const size_t aligns[] = {1, 2, 4, 8, 16, 32, 64, 128, 256};
    static const size_t sizes[]  = {0, 1, 3, 7, 8, 13, 64, 65, 100, 255};
    for (size_t skew = 0; skew < SKEW_MAX; skew += 7) {
        FeArena a;
        guarded_arena(&a, skew, CAP);
        unsigned char *blk[256];
        size_t len[256];
        int n = 0;
        uint32_t rng = 12345u + (uint32_t)skew;
        for (;;) {
            rng = rng * 1103515245u + 12345u;
            size_t al = aligns[(rng >> 8) % (sizeof aligns / sizeof aligns[0])];
            size_t sz = sizes[(rng >> 16) % (sizeof sizes / sizeof sizes[0])];
            Snap s = snap(&a);
            unsigned char *p = fe_arena_alloc(&a, sz, al);
            if (!p) { check_unchanged(&a, s); break; }   /* first misfit: atomic */
            assert(n < 256);
            assert((uintptr_t)p % al == 0);
            if (n > 0) assert(p >= blk[n - 1] + len[n - 1]);
            assert(sz <= a.size - (size_t)(p - a.base));
            memset(p, (unsigned char)(n + 1), sz);
            blk[n] = p; len[n] = sz; n++;
        }
        assert(n > 20);
        for (int i = 0; i < n; i++)
            for (size_t j = 0; j < len[i]; j++)
                assert(blk[i][j] == (unsigned char)(i + 1));
        check_guards(&a);
    }
    printf("PASS test_alignment_mixed_sequence\n");
}

static void test_invalid_alignment(void) {
    FeArena a;
    guarded_arena(&a, 3, 1024);
    alloc_ok(&a, 40, 8, 0x12);
    const size_t top = (size_t)1 << (sizeof(size_t) * 8 - 1);
    const size_t bad[] = {0, 3, 5, 6, 7, 12, 24, 48, 63, 65, 96, 100,
                          top + 1, top | (top >> 1), SIZE_MAX, SIZE_MAX - 1};
    for (size_t i = 0; i < sizeof bad / sizeof bad[0]; i++) {
        Snap s = snap(&a);
        assert(fe_arena_alloc(&a, 1, bad[i]) == NULL);
        assert(fe_arena_alloc(&a, 0, bad[i]) == NULL);
        check_unchanged(&a, s);
    }
    /* Every valid alignment up to the largest power of two: succeeds exactly
     * when the padding the address needs fits, otherwise refused unchanged.
     * Past the arena's size the padding is huge, and must not wrap. */
    for (size_t al = 1; al != 0; al <<= 1) {
        const uintptr_t cur = (uintptr_t)(a.base + a.offset);
        const size_t pad = (size_t)(-cur & (uintptr_t)(al - 1));
        const size_t rem = a.size - a.offset;
        Snap s = snap(&a);
        void *p = fe_arena_alloc(&a, 1, al);
        if (pad + 1 <= rem) {
            assert(p == a.base + s.offset + pad && (uintptr_t)p % al == 0);
            a.offset = s.offset; a.peak = s.peak;        /* undo for the next round */
        } else {
            assert(p == NULL);
        }
        check_unchanged(&a, s);
    }
    /* After all of that, the next allocation lands exactly where it should:
     * base is 3 mod 8, so the first block started at +5 and ended at +45. */
    unsigned char *p = alloc_ok(&a, 8, 8, 0x13);
    assert(p == a.base + 45);
    check_guards(&a);
    printf("PASS test_invalid_alignment\n");
}

/* Sizes chosen so the old `aligned - base + size` wrapped: with offset 40,
 * size SIZE_MAX gave new_offset 39 — past the bounds check, bump moved back. */
static void test_arithmetic_boundaries(void) {
    FeArena a;
    unsigned char *base = guarded_arena(&a, 0, 4096);
    alloc_ok(&a, 40, 8, 0x21);
    const size_t rem = a.size - a.offset;
    const size_t addr = (size_t)(uintptr_t)base;
    const size_t sizes[] = {
        SIZE_MAX, SIZE_MAX - 1, SIZE_MAX - 39, SIZE_MAX - 40, SIZE_MAX - 63,
        SIZE_MAX - rem, SIZE_MAX - rem + 1, SIZE_MAX / 2, SIZE_MAX / 2 + 1,
        (size_t)0 - addr, (size_t)0 - addr - 40, rem + 1, 4096, 4097,
        (size_t)-1 * sizeof(float),          /* (size_t)N * 4 for N == -1 */
        (size_t)(SIZE_MAX / 4 + 1) * 4,      /* wraps to 0 in the caller: legal */
    };
    const size_t aligns[] = {1, 8, 64, 4096};
    for (size_t i = 0; i < sizeof sizes / sizeof sizes[0]; i++) {
        for (size_t k = 0; k < sizeof aligns / sizeof aligns[0]; k++) {
            Snap s = snap(&a);
            void *p = fe_arena_alloc(&a, sizes[i], aligns[k]);
            if (sizes[i] == 0) {
                /* the multiplication wrapped to 0 before the arena saw it;
                 * that is a zero-byte request, satisfied in bounds */
                if (p) { assert((size_t)((unsigned char *)p - base) <= a.size);
                         a.offset = s.offset; a.peak = s.peak; }
                continue;
            }
            assert(p == NULL);
            check_unchanged(&a, s);
        }
    }
    /* Padding overflow: the largest power of two as an alignment. */
    const size_t top = (size_t)1 << (sizeof(size_t) * 8 - 1);
    Snap s = snap(&a);
    assert(fe_arena_alloc(&a, SIZE_MAX, top) == NULL);
    assert(fe_arena_alloc(&a, 1, top) == NULL);
    check_unchanged(&a, s);

    /* And the arena is still perfectly usable at the expected spot. */
    assert(alloc_ok(&a, rem, 1, 0x22) == base + 40);
    assert(a.offset == a.size);
    check_guards(&a);
    printf("PASS test_arithmetic_boundaries\n");
}

static void test_invalid_arena(void) {
    /* NULL arena: every entry point is safe. */
    assert(fe_arena_alloc(NULL, 8, 8) == NULL);
    fe_arena_reset(NULL);
    assert(fe_arena_used(NULL) == 0 && fe_arena_peak(NULL) == 0);
    int shape[] = {2, 2};
    static float flash[4];
    assert(fe_arena_alloc_tensor(NULL, DTYPE_FLOAT32, 2, shape) == NULL);
    assert(fe_arena_alloc_tensor_view(NULL, DTYPE_FLOAT32, 2, shape, flash) == NULL);

    /* Zero-initialised, never-initialised arena. */
    FeArena z = {0};
    assert(fe_arena_alloc(&z, 0, 1) == NULL && fe_arena_alloc(&z, 8, 8) == NULL);
    assert(z.offset == 0 && z.peak == 0);

    /* NULL base with a nonzero size (e.g. a failed init left it that way). */
    FeArena nb = {NULL, 64, 0, 0};
    assert(fe_arena_alloc(&nb, 8, 8) == NULL && nb.offset == 0);

    /* offset > size: refuse rather than compute from a bad bump pointer. */
    FeArena a;
    guarded_arena(&a, 0, 256);
    a.offset = a.size + 1;
    a.peak = a.offset;
    assert(fe_arena_alloc(&a, 0, 1) == NULL && fe_arena_alloc(&a, 8, 8) == NULL);
    assert(fe_arena_alloc_tensor(&a, DTYPE_FLOAT32, 2, shape) == NULL);
    assert(a.offset == a.size + 1 && a.peak == a.size + 1);
    a.offset = SIZE_MAX;
    assert(fe_arena_alloc(&a, 1, 1) == NULL && a.offset == SIZE_MAX);
    fe_arena_reset(&a);                                  /* reset recovers it */
    assert(alloc_ok(&a, 8, 8, 0x31) == a.base);
    check_guards(&a);
    printf("PASS test_invalid_arena\n");
}

static void test_lifecycle(void) {
    FeArena a;
    unsigned char *base = guarded_arena(&a, 5, 1024);
    unsigned char *first[1024 / 16];
    for (int round = 0; round < 3; round++) {
        int n = 0;
        unsigned char *p;
        while ((p = fe_arena_alloc(&a, 16, 16)) != NULL) {
            assert((uintptr_t)p % 16 == 0);
            if (round == 0) first[n] = p;
            else assert(p == first[n]);                  /* reuse: same addresses */
            memset(p, (unsigned char)(round + 1), 16);
            n++;
        }
        /* 11 bytes of padding at the front, then 63 full blocks of 16. */
        assert(n == 63 && first[0] == base + 11);
        assert(a.offset == 11 + 63 * 16 && a.peak == a.offset);
        Snap s = snap(&a);
        assert(fe_arena_alloc(&a, 16, 16) == NULL);      /* full: atomic */
        check_unchanged(&a, s);
        const size_t peak = a.peak;
        fe_arena_reset(&a);
        fe_arena_reset(&a);                              /* repeat: harmless */
        assert(fe_arena_used(&a) == 0 && fe_arena_peak(&a) == peak);
    }
    /* Reset does not clear contents: the last round's bytes are still there. */
    assert(first[5][0] == 3);
    check_guards(&a);
    printf("PASS test_lifecycle\n");
}

/* Arena tensors: F-05 validation first, exhaustion rolls back offset AND
 * peak without writing anything, and valid layout is unchanged. */
static void test_tensor_atomicity(void) {
    const size_t hdr = sizeof(FeTensor);
    int shape[] = {4, 8};                     /* 128 bytes of float32 */

    /* Reference layout from an ample arena with a 64-aligned base. */
    FeArena a;
    unsigned char *base = guarded_arena(&a, 0, CAP);
    FeTensor *t = fe_arena_alloc_tensor(&a, DTYPE_FLOAT32, 2, shape);
    assert(t && (unsigned char *)t == base);
    const size_t data_off = (hdr + 63) & ~(size_t)63;
    assert((unsigned char *)t->data == base + data_off);
    assert(t->nbytes == 128 && t->strides[0] == 8 && t->strides[1] == 1);
    assert(a.offset == data_off + 128);
    memset(t->data, 0x41, t->nbytes);
    check_guards(&a);

    /* Exact fit succeeds; one byte short fails with nothing changed. */
    const size_t need = data_off + 128;
    base = guarded_arena(&a, 0, need);
    assert(fe_arena_alloc_tensor(&a, DTYPE_FLOAT32, 2, shape) != NULL);
    assert(a.offset == need);
    check_guards(&a);

    base = guarded_arena(&a, 0, need - 1);
    Snap s = snap(&a);
    assert(fe_arena_alloc_tensor(&a, DTYPE_FLOAT32, 2, shape) == NULL);
    check_unchanged(&a, s);                   /* peak too: header was given back */

    /* Same with earlier allocations present and a non-zero peak above. */
    base = guarded_arena(&a, 0, need + 64);
    unsigned char *pre = alloc_ok(&a, 64, 64, 0x5C);
    s = snap(&a);
    assert(fe_arena_alloc_tensor(&a, DTYPE_FLOAT32, 2, (int[]){4, 9}) == NULL);
    check_unchanged(&a, s);
    for (int i = 0; i < 64; i++) assert(pre[i] == 0x5C);

    /* A subsequent valid allocation lands where the failed one would have. */
    t = fe_arena_alloc_tensor(&a, DTYPE_FLOAT32, 2, shape);
    assert(t && (unsigned char *)t == base + 64);
    assert((unsigned char *)t->data == base + 64 + data_off);
    assert(a.offset == a.size);
    memset(t->data, 0x42, t->nbytes);
    check_guards(&a);

    /* Invalid shapes never touch the arena, even when it is nearly full. */
    int wrap[] = {1 << 20, 1 << 20, 1 << 20, 1 << 20};
    base = guarded_arena(&a, 0, 256);
    alloc_ok(&a, 8, 8, 0x5D);
    s = snap(&a);
    assert(fe_arena_alloc_tensor(&a, DTYPE_FLOAT32, 4, wrap) == NULL);
    assert(fe_arena_alloc_tensor(&a, DTYPE_FLOAT32, 2, (int[]){-1, 2}) == NULL);
    check_unchanged(&a, s);

    /* View: header only; exhaustion is atomic too. */
    static float flash[32];
    base = guarded_arena(&a, 0, hdr - 1);
    s = snap(&a);
    assert(fe_arena_alloc_tensor_view(&a, DTYPE_FLOAT32, 2, shape, flash) == NULL);
    check_unchanged(&a, s);
    base = guarded_arena(&a, 0, hdr);
    FeTensor *v = fe_arena_alloc_tensor_view(&a, DTYPE_FLOAT32, 2, shape, flash);
    assert(v && (unsigned char *)v == base && v->data == flash && a.offset == hdr);
    check_guards(&a);
    printf("PASS test_tensor_atomicity\n");
}

int main(void) {
    test_basic_alloc();
    test_alignment();
    test_reset();
    test_exhaustion();
    test_arena_tensor();
    test_arena_tensor_shape_validation();
    test_exact_fit_and_overflow_by_one();
    test_zero_byte_and_zero_capacity();
    test_alignment_every_base();
    test_alignment_mixed_sequence();
    test_invalid_alignment();
    test_arithmetic_boundaries();
    test_invalid_arena();
    test_lifecycle();
    test_tensor_atomicity();
    printf("\nAll tests passed.\n");
    return 0;
}