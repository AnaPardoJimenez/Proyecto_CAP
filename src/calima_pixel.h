#ifndef CALIMA_PIXEL_H
#define CALIMA_PIXEL_H

#include <stdint.h>

#ifdef __CUDACC__
__host__ __device__
#endif
static inline bool procesar_pixel_calima(const uint8_t* entrada, uint8_t* salida) {
    const uint8_t r = entrada[0];
    const uint8_t g = entrada[1];
    const uint8_t b = entrada[2];

    const bool calima = r >= 115 && r <= 245 && g >= 90 && g <= 225 && b >= 55 && b <= 195 &&
                        r > g && g > b && r - b >= 22 && r - g >= 7 && g - b >= 10;
    if (calima) {
        salida[0] = r;
        salida[1] = g;
        salida[2] = b;
    } else {
        const uint8_t gris = (uint8_t)(0.2989f * r + 0.5870f * g + 0.1140f * b);
        salida[0] = gris;
        salida[1] = gris;
        salida[2] = gris;
    }
    return calima;
}

#endif
