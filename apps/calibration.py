import dao
import numpy as np
import toml
import time
from matplotlib import pyplot as plt
import os
import ctypes
import astropy.io.fits as fits

daoLogLevel = ctypes.c_int.in_dll(dao.daoLib, "daoLogLevel")
daoLogLevel.value = 0

this_script_dir = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(this_script_dir, '../config/config.toml'), 'r') as f:
    config = toml.load(f)
with open(os.path.join(this_script_dir, '../config/shm_path.toml'), 'r') as f:
    shm_path = toml.load(f)


def get_pixels(pixels_shm, bias):
    return np.clip(pixels_shm.get_data().astype(np.int32) - bias.astype(np.int32), 0, None).astype(np.uint16)


def get_pixels_masked(pixels_shm, bias, mask):
    pixels = get_pixels(pixels_shm, bias)
    return pixels[mask]


def get_flux(pixels_masked):
    # Same quantity the real-time loop computes as norm_flux: sum of the
    # bias-subtracted, masked pixels.
    return np.abs(np.sum(pixels_masked.astype(np.float64)))


def get_pixels_masked_normalized(pixels_shm, bias, mask, flux_floor=1e-6):
    """Bias-subtract, mask, and normalize by flux -- mirrors the real-time
    loop's `pixels_masked / norm_flux` step. Returns (normalized, flux)."""
    pixels_masked = get_pixels_masked(pixels_shm, bias, mask).astype(np.float64)
    flux = get_flux(pixels_masked)
    if flux < flux_floor:
        raise RuntimeError(f"Measured flux ({flux:.3g}) is at/below floor "
                            f"({flux_floor:.3g}) -- check source flux / DM state.")
    return (pixels_masked / flux).astype(np.float32), flux


n_modes = config['common']['n_modes']
amp = config['calibration']['amp']
sem_nb = config['sem_nb']['calib']
wait_time = config['calibration']['wait_time']
threshold = config['calibration']['threshold']
max_voltage = config['hrtc']['max_voltage']
pixels_shm = dao.shm(shm_path['HW']['pixels_4sided'])

M2V = dao.shm(shm_path['KL_mat']['M2V']).get_data()

pixels = pixels_shm.get_data()
n_pixels = pixels.shape[0]
dm_shm = dao.shm(shm_path['HW']['flat_dm'])

S2M_shm = dao.shm(shm_path['KL_mat']['S2M'])
# No ref_img_norm shm anymore -- reconstruction is done directly on
# flux-normalized raw intensities, not on a reference-subtracted slope.

arr_bias = np.zeros_like(pixels, dtype=np.uint32)
arr_mask = np.zeros_like(pixels, dtype=np.uint32)
n_voltages = dm_shm.get_data().shape[0]

# ---------- Bias ----------
n = 8
dm_shm.set_data(np.zeros(n_voltages, dtype=np.float32))
for i in range(2**n):
    time.sleep(wait_time)
    arr_bias += pixels_shm.get_data().astype(np.uint32)
bias = (arr_bias >> n).astype(np.uint16)

plt.figure()
plt.imshow(bias)
plt.show()

# ---------- Mask ----------
# Left un-normalized: this is only used to decide which pixels ever see
# light, not to build a photometric quantity, so flux normalization isn't
# needed here.
n = 11
for i in range(2**n):
    voltages = np.random.rand(n_voltages) * max_voltage
    dm_shm.set_data(voltages.astype(np.float32))
    time.sleep(wait_time)
    pixels = get_pixels(pixels_shm, bias)
    arr_mask += pixels
arr_mask = (arr_mask >> n).astype(np.uint16)

plt.figure()
plt.imshow(arr_mask)

threshold = 0.9
mask = (arr_mask > threshold * np.mean(arr_mask))

plt.figure()
plt.imshow(mask)
plt.show()

# ---------- Interaction matrix (M2S), flux-normalized ----------
# The push/pull differencing here is a standard way to isolate each mode's
# linear response -- (push - pull)/(2*amp) cancels any constant offset
# automatically, whether or not you later subtract a reference at runtime.
# This part is unaffected by the slopes-vs-raw-intensities choice; what
# changes is only how the *runtime* signal is built (see the C loop --
# raw flux-normalized intensity, no reference subtraction).

amp = 0.1
wait_time = 0.1
dm_shm.set_data(np.zeros(n_voltages, dtype=np.float32))
M2S = np.zeros((np.sum(mask), n_modes))

for i in range(n_modes):
    dm_shm.set_data((M2V[:, i] * amp).astype(np.float32))
    time.sleep(wait_time)
    pix_norm, _ = get_pixels_masked_normalized(pixels_shm, bias, mask)
    M2S[:, i] += (pix_norm / amp).squeeze().copy() /2 *2

    dm_shm.set_data((-M2V[:, i] * amp).astype(np.float32))
    time.sleep(wait_time)
    pix_norm, _ = get_pixels_masked_normalized(pixels_shm, bias, mask)
    M2S[:, i] -= (pix_norm / amp).squeeze().copy() /2 *2

S2M = np.linalg.pinv(M2S)

# ---------- Validation: single mode response curve ----------
# Feeds the raw flux-normalized intensity straight into S2M, exactly what
# the real-time loop now does -- no reference subtraction.
n_points = 21
start = -amp * 2
end = amp * 2
x = np.linspace(start, end, num=n_points)
y0 = np.zeros(n_points)

mode = 10

for i in range(n_points):
    dm_shm.set_data((M2V[:, mode] * x[i]).astype(np.float32))
    time.sleep(wait_time)
    pix_norm, _ = get_pixels_masked_normalized(pixels_shm, bias, mask)
    y0[i] = (S2M @ pix_norm)[mode]

plt.figure()
plt.plot(x, y0)
plt.xlabel("amplitude applied")
plt.ylabel("amplitude read")
plt.title(f"mode {mode} calibration amp = {amp:.1f}")

dy0_dx = np.gradient(y0, x)

plt.figure()
plt.plot(x, dy0_dx)
plt.xlabel("amplitude applied")
plt.ylabel("derivative amplitude read")
plt.title(f"mode {mode} calibration amp = {amp:.1f}")

mode = 50

for i in range(n_points):
    dm_shm.set_data((M2V[:, mode] * x[i]).astype(np.float32))
    time.sleep(wait_time)
    pix_norm, _ = get_pixels_masked_normalized(pixels_shm, bias, mask)
    y0[i] = (S2M @ pix_norm)[mode]

plt.figure()
plt.plot(x, y0)
plt.xlabel("amplitude applied")
plt.ylabel("amplitude read")
plt.title(f"mode {mode} calibration amp = {amp:.1f}")

dy0_dx = np.gradient(y0, x)

plt.figure()
plt.plot(x, dy0_dx)
plt.xlabel("amplitude applied")
plt.ylabel("derivative amplitude read")
plt.title(f"mode {mode} calibration amp = {amp:.1f}")

plt.show()

# ---------- Push calibration results to shared memory ----------
S2M_shm.set_data(S2M[:n_modes, :].astype(np.float32))

# ---------- Save to disk ----------
fits.writeto("../data/mask.fits", mask.astype(np.uint16), overwrite=True)
fits.writeto("../data/bias.fits", bias, overwrite=True)
fits.writeto("../data/M2S.fits", M2S, overwrite=True)
fits.writeto("../data/S2M.fits", S2M, overwrite=True)

plt.figure()
pixels = pixels_shm.get_data()
plt.imshow(pixels)
# plt.show()

plt.figure()
pixels = pixels_shm.get_data() - bias.astype(np.uint16)
pixels =get_pixels(pixels_shm, bias)
plt.imshow(pixels)
plt.show()