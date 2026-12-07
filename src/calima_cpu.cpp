#include <chrono>
#include <cstdlib>
#include <memory>

#include "calima_pixel.h"

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

struct ResultadoCPU {
    int ancho;
    int alto;
    unsigned long long pixeles_totales;
    unsigned long long pixeles_calima;
    double porcentaje;
    double tiempo_ms;
    int seleccionada;
};

// -1 indica un error de lectura, -2 de memoria y -3 de escritura.
extern "C" int cpu_procesar_imagen(const char* entrada, const char* salida,
                                  double umbral, int calidad, ResultadoCPU* res) {
    *res = {};
    std::unique_ptr<uint8_t, decltype(&stbi_image_free)> rgb(
        stbi_load(entrada, &res->ancho, &res->alto, nullptr, 3), stbi_image_free);
    if (!rgb) {
        return -1;
    }

    res->pixeles_totales = static_cast<size_t>(res->ancho) * res->alto;
    const size_t bytes = res->pixeles_totales * 3;
    std::unique_ptr<uint8_t, decltype(&std::free)> transformada(
        static_cast<uint8_t*>(std::malloc(bytes)), std::free);
    if (!transformada) {
        return -2;
    }

    const uint8_t* origen = rgb.get();
    uint8_t* destino = transformada.get();
    unsigned long long conteo = 0;
    const auto inicio = std::chrono::steady_clock::now();
    for (size_t offset = 0; offset < bytes; offset += 3) {
        conteo += procesar_pixel_calima(origen + offset, destino + offset);
    }
    const auto final = std::chrono::steady_clock::now();
    res->tiempo_ms = std::chrono::duration<double, std::milli>(final - inicio).count();
    res->pixeles_calima = conteo;
    res->porcentaje = static_cast<double>(conteo) / res->pixeles_totales * 100.0;
    res->seleccionada = res->porcentaje > umbral;

    if (res->seleccionada &&
        !stbi_write_jpg(salida, res->ancho, res->alto, 3, destino, calidad)) {
        return -3;
    }
    return 0;
}
