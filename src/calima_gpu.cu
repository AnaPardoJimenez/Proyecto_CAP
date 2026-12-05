#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <unistd.h>
#include <sys/time.h>

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

#define MAX_CHUNK_BYTES (60ULL * 1024ULL * 1024ULL) // Tamaño máximo del trozo de imagen que se ejecuta en el mismo kernel

// Códigos de estado para tolerancia a fallos espaciales
#define STATUS_OK 0
#define STATUS_SEU_INVALID_COUNT 1
#define STATUS_SEU_BORDERLINE 2
#define STATUS_SEFI_RESET 3
#define STATUS_ERROR -1

// Estructura del resultado del procesamiento
typedef struct {    
    int width;                          // Ancho de la imagen
    int height;                         // Alto de la imagen
    int num_chunks;                     // Numero de trozos de 60MB en los que se ha dividido la imagen
    unsigned long long total_pixels;    // Pixeles de la imagen 
    unsigned long long calima_pixels;   // Pixeles de la imagen marcados como calima
    double p_calima;                    // Porcentaje de calima
    int seleccionada;                   // Si la imagen se ha seleccionado como evento de calima
    double t_h2d_ms;                    // Tiempo de carga desde el host hasta el kernel
    double t_kernel_ms;                 // Tiempo de procesamiento del kernel
    double t_d2h_ms;                    // Tiempo de carga desde el kernel hasta el host
    int status;                         // Status de la resolución
} ResultadoGPU;

static uint8_t* d_in = NULL;
static uint8_t* d_out = NULL;
static unsigned int* d_count = NULL;
static int gpu_inicializada = 0;

static double ahora_ms(void) {
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return (tv.tv_sec * 1000.0) + (tv.tv_usec / 1000.0);
}

/**
 * Kernel CUDA
 * 
 * in: Puntero de memoria de la imagen sin procesar
 * out: Puntero de memoria de la imagen procesada
 * num_pixles: Los pixeles que tiene la imagen a procesar
 * global_count: 
 */
__global__ void calima_kernel(const uint8_t* __restrict__ in, uint8_t* __restrict__ out, size_t num_pixels, unsigned int* __restrict__ global_count) {
    extern __shared__ unsigned int array_pixeles[];

    // Recorremos la imagen en 1D y con el stride en lugar de en 2D
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)blockDim.x * gridDim.x;
    unsigned int local_count = 0;

    // Cada hilo ejecuta mas de un pixel a partir de un grid-stride
    for (size_t i = idx; i < num_pixels; i += stride) {
        size_t base = i * 3;
        uint8_t r = in[base];
        uint8_t g = in[base + 1];
        uint8_t b = in[base + 2];

        // Se evaluan las reglas definidas para detectar la calima
        bool es_calima = (r >= 115 && r <= 245) && (g >= 90  && g <= 225) && (b >= 55  && b <= 195) &&  // (1)
                         (r > g && g > b) &&                                                            // (2)
                         ((int)r - (int)b >= 22) && ((int)r - (int)g >= 7) && ((int)g - (int)b >= 10);  // (3)

        // Si hay calima, se suma el numero 1 al recuento de pxiles con calima del hilo y se deja como esta y si no se pasa a grises
        if (es_calima) {
            local_count++;
            out[base]     = r;
            out[base + 1] = g;
            out[base + 2] = b;
        } else {
            uint8_t y = (uint8_t)(0.2989f * (float)r + 0.5870f * (float)g + 0.1140f * (float)b);
            out[base]     = y;
            out[base + 1] = y;
            out[base + 2] = y;
        }
    }

    // Cada hilo guarda el numero de pixeles detectados con calima
    array_pixeles[threadIdx.x] = local_count;
    __syncthreads();

    // Hace la reducción evitando la divergencia del warp
    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            array_pixeles[threadIdx.x] += array_pixeles[threadIdx.x + s];
        }
        __syncthreads();
    }

    // Solo el hilo 0 copia el valor de 
    if (threadIdx.x == 0) {
        atomicAdd(global_count, array_pixeles[0]);
    }
}

extern "C" {

// Reserva memoria para las imagenes (un mismo espacio que se va sustituyendo) y para el contador de pixeles por imagen
int gpu_init(void) {
    if (gpu_inicializada) return 0;

    if (cudaMalloc((void**)&d_in, MAX_CHUNK_BYTES) != cudaSuccess) return -1;
    if (cudaMalloc((void**)&d_out, MAX_CHUNK_BYTES) != cudaSuccess) {
        cudaFree(d_in);
        return -1;
    }
    if (cudaMalloc((void**)&d_count, sizeof(unsigned int)) != cudaSuccess) {
        cudaFree(d_in);
        cudaFree(d_out);
        return -1;
    }

    gpu_inicializada = 1;
    return 0;
}

// Limpia las reservas de memoria
void gpu_cleanup(void) {
    if (!gpu_inicializada) return;
    if (d_in) cudaFree(d_in);
    if (d_out) cudaFree(d_out);
    if (d_count) cudaFree(d_count);
    d_in = NULL;
    d_out = NULL;
    d_count = NULL;
    gpu_inicializada = 0;
}

// Reseteo del kernel tras un evento SEFI (cuelgue por radiacion)
int gpu_reset_sefi(void) {
    cudaDeviceReset();
    d_in = NULL;
    d_out = NULL;
    d_count = NULL;
    gpu_inicializada = 0;
    return gpu_init();
}

/**
 * Procesa una imagen
 * 
 * input_path: Ruta de la imagen a procesar
 * output_path: Ruta de la imagen tras el procesamiento, que se puede usar o no
 * p_umbral: Procentaje umbral que determina si se marca como evento de calima
 * jpeg_quality: Nivel de compresión JPEG entre 1 y 100 (fijado a 85 en src/config.py)
 * block_size: Tamaño del bloque CUDA que se usa (Numero de hilos por bloque)
 * grid_size: Tamaño del grid CUDA que se usa (Numero de bloques lanzados en la malla 1D)
 * inject_sue: Indica si se deben simular eventos SEU (modificacion de bits por radiacion) 
 * simulate_sefi: Indica si se deben simular evento SEFI (cuelgues del kernel CUDA)
 * timeout_ms: Timeout en el que el host espera a que termine el kernel
 */
ResultadoGPU gpu_procesar_imagen(const char* input_path, const char* output_path, double p_umbral, int jpeg_quality, int block_size, int grid_size, 
                                 int inject_seu, int simulate_sefi, double timeout_ms) {
    ResultadoGPU res;
    memset(&res, 0, sizeof(ResultadoGPU));
    res.status = STATUS_OK;

    // Si no se ha inicializado la GPU correctamente, se marca el error en el procesamiento
    if (!gpu_inicializada && gpu_init() != 0) {
        res.status = STATUS_ERROR;
        return res;
    }

    // Calcula el tamaño de la imagen y establece 3 bytes por pixel
    int width = 0, height = 0, channels = 0;
    uint8_t* h_in = stbi_load(input_path, &width, &height, &channels, 3);
    if (!h_in) {
        res.status = STATUS_ERROR;
        return res;
    }

    res.width = width;
    res.height = height;
    res.total_pixels = (unsigned long long)width * (unsigned long long)height;

    // Calula el numero de trazos de tamaño MAX_CHUNK_BYTES en los que se divide la imagen. Si no hay trozos, se marca el error
    size_t row_bytes = (size_t)width * 3;
    int max_rows_per_chunk = (int)(MAX_CHUNK_BYTES / row_bytes);
    if (max_rows_per_chunk <= 0) {
        stbi_image_free(h_in);
        res.status = STATUS_ERROR;
        return res;
    }

    int num_chunks = (height + max_rows_per_chunk - 1) / max_rows_per_chunk;
    res.num_chunks = num_chunks;

    // Se reserva en el host la memoria en la que se construye la imagen tras el procesamiento. En la GPU ya se ha reservado este espacio
    uint8_t* h_out = (uint8_t*)malloc((size_t)width * (size_t)height * 3);
    if (!h_out) {
        stbi_image_free(h_in);
        res.status = STATUS_ERROR;
        return res;
    }

    // Se establece el contador de píxeles a 0
    cudaMemset(d_count, 0, sizeof(unsigned int));

    // Se crean los eventos para el cálculo de tiempos
    cudaEvent_t ev_start, ev_stop;
    cudaEventCreate(&ev_start);
    cudaEventCreate(&ev_stop);

    size_t shared_mem_bytes = (size_t)block_size * sizeof(unsigned int);

    // Se van lanzando cada trozo de imagen
    for (int start_row = 0; start_row < height; start_row += max_rows_per_chunk) {
        int rows_in_chunk = height - start_row;
        if (rows_in_chunk > max_rows_per_chunk) {
            rows_in_chunk = max_rows_per_chunk;
        }

        // Se calcula el numero de pixeles de la imagen
        size_t chunk_pixels = (size_t)rows_in_chunk * (size_t)width;
        size_t chunk_bytes = chunk_pixels * 3;
        size_t byte_offset = (size_t)start_row * row_bytes;
        float ms = 0.0f;

        // Se realiza la copia de la imagen del host al kernel, tomando el tiempo con los eventos
        cudaEventRecord(ev_start, 0);
        cudaMemcpy(d_in, h_in + byte_offset, chunk_bytes, cudaMemcpyHostToDevice);
        cudaEventRecord(ev_stop, 0);
        cudaEventSynchronize(ev_stop);
        cudaEventElapsedTime(&ms, ev_start, ev_stop);
        res.t_h2d_ms += (double)ms;

        // Se ejecuta el kernel, tomando el tiempo con los eventos
        cudaEventRecord(ev_start, 0);
        calima_kernel<<<grid_size, block_size, shared_mem_bytes>>>(
            d_in, d_out, chunk_pixels, d_count
        );
        cudaEventRecord(ev_stop, 0);

        // No se espera a que acabe el kernel y se establece el timeout para esperar al kernel. Si salta el timeout, se para el kernel y si no significa que ya ha terminado.
        // Sustituye a cudaEventSynchronize(ev_stop)
        // El if nunca se ejecuta ya que no es posible que se quede colgado el kernel, pero indica el procedimiento a seguir en el espacio
        double t_watch_start = ahora_ms();
        while (cudaEventQuery(ev_stop) == cudaErrorNotReady) {
            if ((ahora_ms() - t_watch_start) > timeout_ms) {
                cudaEventDestroy(ev_start);
                cudaEventDestroy(ev_stop);
                free(h_out);
                stbi_image_free(h_in);
                gpu_reset_sefi();
                res.status = STATUS_SEFI_RESET;
                return res;
            }
            usleep(50);
        }

        // Se simula un evento SEFI y se reinicia el kernel, marcando la imagen como que se ha tenido que resetear, simulando que el if anterior se ha ejecutado
        if (simulate_sefi == 1) {
            cudaEventDestroy(ev_start);
            cudaEventDestroy(ev_stop);
            free(h_out);
            stbi_image_free(h_in);
            gpu_reset_sefi();
            res.status = STATUS_SEFI_RESET;
            return res;
        }

        cudaEventElapsedTime(&ms, ev_start, ev_stop);
        res.t_kernel_ms += (double)ms;

        // Si hay múltiples bloques (>60 MB), se vuelva cada bloque al host para no sobrescribir d_out
        if (num_chunks > 1) {
            cudaEventRecord(ev_start, 0);
            cudaMemcpy(h_out + byte_offset, d_out, chunk_bytes, cudaMemcpyDeviceToHost);
            cudaEventRecord(ev_stop, 0);
            cudaEventSynchronize(ev_stop);
            cudaEventElapsedTime(&ms, ev_start, ev_stop);
            res.t_d2h_ms += (double)ms;
        }
    }

    // Se lee el contador de pixeles en la imagen
    unsigned int h_count = 0;
    cudaMemcpy(&h_count, d_count, sizeof(unsigned int), cudaMemcpyDeviceToHost);

    // Se simula, si así se indica, que un bit del contador se ha modificado por un evento SEU.
    // Se usa un bit alto para simular un error mucho mayor
    if (inject_seu == 1) {
        h_count ^= (1U << 30);
    }

    // Se calcula el porcentaje de calima
    res.calima_pixels = (unsigned long long)h_count;
    res.p_calima = ((double)h_count / (double)res.total_pixels) * 100.0;

    // Se genera la tolerancia ante fallo SEU, comprobando que la modificacion del pixel no ha hecho que haya más pixeles de calima que pixles totales o que se haya
    // modificado el contador de forma que un pequeño bit provoque que la decisión sea contraria.
    // Para ello, se establece un umbral que indica si la imagen deberia ir a la cola de segunda decision para asegurar el porcentaje
    const double EPSILON_UMBRAL = 0.25; // Banda de incertidumbre +/- 0.25%
    if ((unsigned long long)h_count > res.total_pixels) {
        res.status = STATUS_SEU_INVALID_COUNT;
    } else if (fabs(res.p_calima - p_umbral) < EPSILON_UMBRAL) {
        res.status = STATUS_SEU_BORDERLINE;
    }

    // Se copia la imagen transformada al host cuando se supera el umbral, indicando que la imagen se selecciona
    if (res.status == STATUS_OK && res.p_calima > p_umbral) {
        res.seleccionada = 1;
        if (num_chunks == 1) {
            float ms = 0.0f;
            size_t total_bytes = res.total_pixels * 3;

            // Se copia la imagen al host, tomando el tiempo con los eventos
            cudaEventRecord(ev_start, 0);
            cudaMemcpy(h_out, d_out, total_bytes, cudaMemcpyDeviceToHost);
            cudaEventRecord(ev_stop, 0);
            cudaEventSynchronize(ev_stop);
            cudaEventElapsedTime(&ms, ev_start, ev_stop);
            res.t_d2h_ms = (double)ms;
        }

        // Se guarda la imagen en la ruta indicada
        if (output_path != NULL && output_path[0] != '\0') {
            stbi_write_jpg(output_path, width, height, 3, h_out, jpeg_quality);
        }
    } else {
        res.seleccionada = 0;
        if (num_chunks > 1) {
            // Si no se selecciona para descarga, no se transmite
            res.t_d2h_ms = 0.0;
        }
    }

    // Se liberan los recursos
    cudaEventDestroy(ev_start);
    cudaEventDestroy(ev_stop);
    free(h_out);
    stbi_image_free(h_in);
    return res;
}

} // extern "C"