#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <signal.h>
#include <stdbool.h>
#include <sched.h>
#include <math.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include "dao.h"
#include "toml.h"
#include "utils.h"

#define TIME_VERBOSE 1
#define PRINT_RATE 1
#define MAX_FS 1000

// ---------- Structures ----------

struct {
    char *modes;
    char *pixels;
    char *pixels_masked;
    char *mask;
    char *bias_image;
    char *S2M;
    char *flux;
    char *slopes_3;   // NOTE: kept the shm name for compatibility with
                       // downstream consumers, but this now holds
                       // flux-normalized raw intensities, not
                       // reference-subtracted slopes. Rename across the
                       // stack later if you want the naming to match.
} shm_path;

struct {
    int64_t n_pixels;
    int64_t sem_nb;

} config;

static int end = 0;               // termination flag
// termination function for SIGINT callback
static void endme(){
    end = 1;
}

// ---------- Main ----------
// Function to check CUDA errors
#define CHECK_CUDA(call) do {                                 \
    cudaError_t err = call;                                   \
    if (err != cudaSuccess) {                                 \
        fprintf(stderr, "CUDA error at %s:%d: %s\n",          \
                __FILE__, __LINE__, cudaGetErrorString(err)); \
        exit(EXIT_FAILURE);                                   \
    }                                                         \
} while (0)


// Function to check cuBLAS errors
#define CHECK_CUBLAS(call) do {                               \
    cublasStatus_t stat = call;                               \
    if (stat != CUBLAS_STATUS_SUCCESS) {                      \
        fprintf(stderr, "cuBLAS error at %s:%d\n",            \
                __FILE__, __LINE__);                          \
        exit(EXIT_FAILURE);                                   \
    }                                                         \
} while (0)

void compute_modes_with_cublas(cublasHandle_t handle,
                               const float* d_S2M,
                               const float* d_slopes,
                               float* d_modes,
                               int n_modes, int n_slopes) {
    const float alpha = 1.0f;
    const float beta  = 0.0f;

    // y = A * x
    // A is n_modes x n_slopes in row-major
    // Tell cuBLAS to treat A as transposed
    CHECK_CUBLAS(cublasSgemv(handle,
                             CUBLAS_OP_T,      // transpose
                             n_slopes,         // rows in column-major view
                             n_modes,          // cols in column-major view
                             &alpha,
                             d_S2M, n_slopes,  // lda = n_slopes
                             d_slopes, 1,      // vector x
                             &beta,
                             d_modes, 1));     // result y
}
int load_shm_path() {
    char errbuf[200];
    toml_table_t *root = load_toml("../config/shm_path.toml", errbuf, sizeof(errbuf));
    if (!root) return 1;

    toml_table_t *HW = toml_table_in(root, "HW");
    if (HW) {
        toml_rtos(toml_raw_in(HW, "modes_in_custom"), &shm_path.modes);  
        toml_rtos(toml_raw_in(HW, "pixels_3sided"),   &shm_path.pixels);
        toml_rtos(toml_raw_in(HW, "pixels_masked_3sided"),   &shm_path.pixels_masked);
        toml_rtos(toml_raw_in(HW, "flux"),   &shm_path.flux);
        toml_rtos(toml_raw_in(HW, "slopes_3"),   &shm_path.slopes_3);
    }
    toml_table_t *calibration = toml_table_in(root, "calibration");
    if (calibration) {
        toml_rtos(toml_raw_in(calibration, "mask"),         &shm_path.mask);  
        toml_rtos(toml_raw_in(calibration, "bias_image"),   &shm_path.bias_image);
        toml_rtos(toml_raw_in(calibration, "S2M"),          &shm_path.S2M);
        // ref_img_norm intentionally no longer loaded -- we feed raw
        // (flux-normalized) intensities to S2M, no reference subtraction.
    }
    toml_free(root);
    return 0;
}

int load_config() {
    char errbuf[200];
    toml_table_t *root = load_toml("../config/config.toml", errbuf, sizeof(errbuf));
    if (!root) return 1;

    toml_table_t *common    = toml_table_in(root, "common");
    toml_table_t *sem_nb    = toml_table_in(root, "sem_nb");
    if (common) toml_rtoi(toml_raw_in(common, "n_pixels"),  &config.n_pixels);
    if (sem_nb)    toml_rtoi(toml_raw_in(sem_nb, "pix2modes"),          &config.sem_nb);

    toml_free(root);
    return 0;
}

void free_shm_path() {
    free(shm_path.modes);
    free(shm_path.pixels);
    free(shm_path.mask);
    free(shm_path.bias_image);
    free(shm_path.S2M);
    free(shm_path.pixels_masked);
    free(shm_path.flux);
    free(shm_path.slopes_3);
}

int real_time_loop(){
  signal(SIGINT, endme);
  struct timespec timeout;
  IMAGE *pixels_shm = (IMAGE*) malloc(sizeof(IMAGE));
  IMAGE *pixels_masked_shm = (IMAGE*) malloc(sizeof(IMAGE));
  IMAGE *flux_shm = (IMAGE*) malloc(sizeof(IMAGE));
  IMAGE *modes_shm = (IMAGE*) malloc(sizeof(IMAGE));
  IMAGE *mask_shm = (IMAGE*) malloc(sizeof(IMAGE));
  IMAGE *bias_image_shm = (IMAGE*) malloc(sizeof(IMAGE));
  IMAGE *S2M_shm = (IMAGE*) malloc(sizeof(IMAGE));
  IMAGE *slopes_3_shm = (IMAGE*) malloc(sizeof(IMAGE));
  daoShmShm2Img(shm_path.modes, modes_shm);
  daoShmShm2Img(shm_path.pixels, pixels_shm);
  daoShmShm2Img(shm_path.pixels_masked, pixels_masked_shm);
  daoShmShm2Img(shm_path.flux, flux_shm);
  daoShmShm2Img(shm_path.mask, mask_shm);
  daoShmShm2Img(shm_path.bias_image, bias_image_shm);
  daoShmShm2Img(shm_path.S2M, S2M_shm);
  daoShmShm2Img(shm_path.slopes_3, slopes_3_shm);

  uint32_t n_pix = pixels_shm->md[0].size[0] ;
  uint32_t n_slopes = S2M_shm->md[0].size[1];
  uint32_t n_modes = S2M_shm->md[0].size[0];
  float* slopes = malloc(n_slopes * sizeof(float));
  float norm_flux = 0.0f;

  
  // Device pointers
  float *d_S2M, *d_slopes, *d_modes;
  CHECK_CUDA(cudaMalloc((void**)&d_S2M, n_modes * n_slopes * sizeof(float)));
  CHECK_CUDA(cudaMalloc((void**)&d_slopes, n_slopes * sizeof(float)));
  CHECK_CUDA(cudaMalloc((void**)&d_modes, n_modes * sizeof(float)));

  // Copy data to device
  CHECK_CUDA(cudaMemcpy(d_S2M, S2M_shm->array.F, n_modes * n_slopes * sizeof(float), cudaMemcpyHostToDevice));


  // cuBLAS handle
  cublasHandle_t handle;
  CHECK_CUBLAS(cublasCreate(&handle));

  #if TIME_VERBOSE
    double* loop_time_array = calloc((int)(PRINT_RATE*MAX_FS), sizeof(double));
    double last_loop_time = get_time_seconds();
    double computation_time = 0, wfs_time = 0;
    int counter = 0;
    double time_at_last_print = get_time_seconds();
    double start_wfs, start_compute, now, dt;

  #endif
  while(!end){
    clock_gettime(CLOCK_REALTIME, &timeout);
    timeout.tv_sec += 1; // 1 second timeout
    #if TIME_VERBOSE
      now = get_time_seconds();
      dt = now - last_loop_time;
      loop_time_array[counter] = dt;
      last_loop_time = now;
      start_wfs = get_time_seconds();
    #endif
    if (daoShmWaitForSemaphoreTimeout(pixels_shm, config.sem_nb, &timeout) != -1){
      #if TIME_VERBOSE
        wfs_time += get_time_seconds() - start_wfs;
        start_compute = get_time_seconds();
      #endif
      modes_shm->md[0].cnt2 = pixels_shm->md[0].cnt2;
      pixels_masked_shm->md[0].cnt2 = pixels_shm->md[0].cnt2;
      flux_shm->md[0].cnt2 = pixels_shm->md[0].cnt2;
      slopes_3_shm->md[0].cnt2 = pixels_shm->md[0].cnt2;
      norm_flux = 0.0f;
      for (uint32_t i = 0; i < n_pix; i++) {
        for (uint32_t j = 0; j < n_pix; j++) {
          uint32_t idx = i * n_pix + j;
          float corrected = (float)pixels_shm->array.UI16[idx] - (float)bias_image_shm->array.UI16[idx];
          float masked = corrected * (float)mask_shm->array.UI16[idx];
          pixels_masked_shm->array.F[idx] = masked;
          norm_flux += (float)masked;
        }
      }
      daoShmImagePart2ShmFinalize(pixels_masked_shm);
      norm_flux = fabsf(norm_flux);
      flux_shm->array.F[0] = norm_flux;
      daoShmImagePart2ShmFinalize(flux_shm);

      // Pass 2: fill the WFS signal vector with flux-normalized raw
      // intensities -- no reference subtraction, no SH-style slope
      // computation. This is the pyramid "intensity" signal, not a slope.
      uint32_t idx_slopes = 0;
      for (uint32_t i = 0; i < n_pix; i++) {
        for (uint32_t j = 0; j < n_pix; j++) {
          uint32_t idx = i * n_pix + j;
          if (mask_shm->array.UI16[idx] > 0) {
            float normalized = pixels_masked_shm->array.F[idx] / norm_flux;

            if (idx_slopes < n_slopes) {
              slopes_3_shm->array.F[idx_slopes++] = normalized;
            }
          }
        }
      }

      CHECK_CUDA(cudaMemcpy(d_slopes, slopes_3_shm->array.F, n_slopes * sizeof(float), cudaMemcpyHostToDevice));
      compute_modes_with_cublas(handle, d_S2M, d_slopes, d_modes, n_modes, n_slopes);

      // Copy result back
      CHECK_CUDA(cudaMemcpy(modes_shm->array.F, d_modes, n_modes * sizeof(float), cudaMemcpyDeviceToHost));
      daoShmImagePart2ShmFinalize(modes_shm);
      daoShmImagePart2ShmFinalize(slopes_3_shm);
      #if TIME_VERBOSE
        computation_time += get_time_seconds() - start_compute;
      #endif


      #if TIME_VERBOSE
        // ---- Periodic logging
        if (get_time_seconds() - time_at_last_print > PRINT_RATE) {
                // ---- Compute mean loop time ----
            double sum = 0.;
            for (int k = 0; k < counter; k++) {
                sum += loop_time_array[k];
            }
            double loop_time_mean = sum / counter;

            // ---- Compute max ----
            double max_val = loop_time_array[0];
            for (int k = 0; k < counter; k++) {
                if (loop_time_array[k] > max_val) {
                    max_val = loop_time_array[k];
                }
            }

            // ---- Count frame misses (loop_time > 2*mean) ----
            int frame_missed = 0;
            for (int k = 0; k < counter; k++) {
                if (loop_time_array[k] > 2.0 * loop_time_mean) {
                    frame_missed++;
                }
            }

            // ---- Print results ----
            printf("Mean Loop rate = %.2f Hz\n", 1.0 / loop_time_mean);
            printf("Mean Loop time = %.2f ms\n", loop_time_mean * 1e3);
            printf("Mean WFS time = %.2f ms\n", (wfs_time / counter) * 1e3);
            printf("Mean Computation time = %.2f ms\n", (computation_time / counter) * 1e3);
            printf("Max loop time = %.2f ms\n", max_val * 1e3);
            printf("Frames missed = %d\n\n", frame_missed);
            // Reset counters
            computation_time = wfs_time = 0;
            counter = -1;
            time_at_last_print = get_time_seconds();
        }
        counter++;
      #endif
    }
    else printf("Not receiving frames ! \n");
  }

  // Cleanup
  free(slopes);
  free(pixels_masked_shm);
  free(flux_shm);
  free(pixels_shm);
  free(modes_shm);
  free(mask_shm);
  free(bias_image_shm);
  free(S2M_shm);
  free(slopes_3_shm);
  cublasDestroy(handle);
  cudaFree(d_S2M);
  cudaFree(d_slopes);
  cudaFree(d_modes);
  return 0;
}

int main(void) {
  int RT_priority = 93; //any number from 0-99
  struct sched_param schedpar;

  schedpar.sched_priority = RT_priority;
  sched_setscheduler(0, SCHED_FIFO, &schedpar);
  load_shm_path();
  load_config();
  real_time_loop();
  free_shm_path();


  return 0;
}