/* Reads rows of floats from stdin ("nan" for missing) and prints the C margin of each. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include "lwxgb_model.h"

int main(void)
{
    float x[LWXGB_N_FEATURES];
    char tok[64];
    for (;;) {
        for (int j = 0; j < LWXGB_N_FEATURES; j++) {
            if (scanf("%63s", tok) != 1) return 0;
            x[j] = strtof(tok, NULL);
        }
        printf("%.9g\n", (double)lwxgb_margin(x));
    }
}
