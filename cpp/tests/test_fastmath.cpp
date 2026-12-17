// fast_sin / fast_sin16 against libm sinf over the phase range the decoder sees (alpha * x), and the 16-lane version against the scalar one.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include "fastmath.h"
using namespace dtts;
int main() {
    double worst = 0, worst16 = 0;
    for (double x = -3000; x <= 3000; x += 0.00731) {
        const float xf = (float)x;
        worst = std::max(worst, std::fabs((double)fast_sin(xf) - std::sin((double)xf)));
    }
    float in[16], out[16];
    for (double x0 = -3000; x0 <= 3000; x0 += 0.0731) {
        for (int j = 0; j < 16; j++) in[j] = (float)(x0 + 0.0123 * j);
        st16(out, fast_sin16(ld16(in)));
        for (int j = 0; j < 16; j++) worst16 = std::max(worst16, std::fabs((double)out[j] - std::sin((double)in[j])));
    }
    printf("max |fast_sin - sin| over [-3000, 3000]: scalar %.3e, 16-lane %.3e\n", worst, worst16);
    return (worst < 2e-6 && worst16 < 2e-6) ? 0 : 1;
}
