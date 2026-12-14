// tests/test_windows_header.c — F-04: the planner's public header must
// compile in a Windows translation unit that includes <windows.h> first.
//
// <windows.h> defines `near` and `far` as empty macros (minwindef.h).
// FePlanWorkspace once exposed a field named `near`, so this include order
// failed with "expected identifier or '(' before '['". Building this file is
// the regression test; running it also checks that the workspace API works
// from such a translation unit. Built and registered on WIN32 only.
#include <windows.h>
#include "../planner/memory_planner.h"

/* Guard against the test going vacuous: if <windows.h> ever stops defining
 * `near`, this file would no longer exercise the collision. */
#ifndef near
#error "<windows.h> no longer defines near; test_windows_header is vacuous"
#endif

#include <assert.h>
#include <stdio.h>

static FePlanWorkspace ws;

int main(void) {
    fe_plan_workspace_init(&ws);

    /* Two buffers with overlapping lifetimes must not share memory. */
    FePlanBuffer b[2] = {
        {.size = 64, .first = 0, .last = 1, .offset = 0},
        {.size = 64, .first = 1, .last = 2, .offset = 0},
    };
    for (int a = FE_PLAN_GREEDY_V1; a <= FE_PLAN_PORTFOLIO; a++) {
        size_t peak = fe_plan_place_ws(b, 2, (FePlanAlgo)a, &ws);
        assert(peak == 128);
        assert(b[0].offset != b[1].offset);
    }
    printf("PASS test_windows_header (<windows.h> before memory_planner.h)\n");
    return 0;
}
