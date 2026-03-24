import jax.numpy as np
from jax import Array
import interpax as ipx
import dLux.utils as dlu
from abcdLux.coords import unpack_size, pad_to, crop_to, unpack_coord_spec

__all__ = [
    "interp",
    "scale",
    "rotate",
    "fourier_interp",
    "rotate_fourier",
]


def interp(
    image: Array,
    knot_coords: Array,
    sample_coords: Array,
    method: str = "linear",
    fill: float = 0.0,
):
    """
    General interpolation function, wrapping interpax.interp2d

    Parameters
    ----------
    image : Array
        The input 2D image to interpolate
    knot_coords : Array
        The coordinates of the points in the image
    sample_coords : Array
        The coordinates to interpolate onto
    method : str = "linear"
        The interpolation method.
    fill : float = 0.0
        Default value outside knot_coords

    Returns
    -------
    array: Array
        The interpolated array.
    """
    xs, ys = knot_coords
    xpts, ypts = sample_coords.reshape(2, -1)

    return ipx.interp2d(
        ypts, xpts, ys[:, 0], xs[0], image, method=method, extrap=fill
    ).reshape(sample_coords[0].shape)


def scale(
    array: Array, npixels: int, ratio: float, method: str = "linear"
) -> Array:
    """
    Paraxially interpolates a square array based on the sampling ratio, and npixels_out.

    Parameters
    ----------
    array : Array
        The input field to interpolate, either in amplitude and phase, or real
        and imaginary.
    npixels : int
        The number of pixel in the output array.
    ratio : float
        The scale of the input relative to the output
    method : str = "linear"
        The interpolation method.

    Returns
    -------
    array : Array
        The interpolated array.
    """
    # Get coords arrays
    npixels_in = array.shape[-1]
    coords_in = dlu.pixel_coords(npixels_in, 1)
    coords_out = dlu.compress_coords(
        dlu.pixel_coords(npixels, 1),
        np.array([ratio, ratio]) * npixels / npixels_in,
    )

    # Interpolate
    return interp(array, coords_in, coords_out, method)


def rotate(array: Array, angle: Array, method: str = "linear") -> Array:
    """
    Rotates a square array by the angle, using interpolation.

    Parameters
    ----------
    array : Array
        The array to rotate.
    angle : Array, radians
        The angle to rotate the array by.
    method : str = "linear"
        The interpolation method.

    Returns
    -------
    array : Array
        The rotated array.
    """
    # Get coordinates
    npixels = array.shape[0]
    coords_in = dlu.nd_coords((npixels, npixels))
    coords_out = dlu.rotate_coords(coords_in, angle)

    # Interpolate
    return interp(array, coords_in, coords_out, method)


def _shear_fourier(
    u: Array,
    shear: float,
    axis: str,
) -> Array:
    """
    Apply a dimensionless shear using the Fourier shift theorem.

    Parameters
    ----------
    u : Array
        2D field of shape (Ny, Nx).
    shear : float
        Dimensionless shear coefficient, with coordinates measured in pixels.
    axis : str
        "x" : g(x, y) = f(x - shear*y, y)
        "y" : g(x, y) = f(x, y - shear*x)

    Returns
    -------
    Array
        Sheared field, same shape as u.
    """
    Ny, Nx = u.shape
    x, y = unpack_coord_spec(((Nx, Ny), (1.0, 1.0)))

    if axis == "x":
        kx = np.fft.fftfreq(Nx, d=1.0)          # cycles per pixel
        F = np.fft.fft(u, axis=-1)
        phase = np.exp(-2j * np.pi * shear * y[:, None] * kx[None, :])
        return np.fft.ifft(F * phase, axis=-1)

    elif axis == "y":
        ky = np.fft.fftfreq(Ny, d=1.0)          # cycles per pixel
        F = np.fft.fft(u, axis=0)
        phase = np.exp(-2j * np.pi * shear * x[None, :] * ky[:, None])
        return np.fft.ifft(F * phase, axis=0)

    else:
        raise ValueError("axis must be 'x' or 'y'")

def _rotate_fourier(
    u: Array,
    theta: float,
) -> Array:
    """
    Rotate a 2D field by angle theta using the exact three-shear decomposition.
    """
    a = -np.tan(theta / 2.0)
    b = np.sin(theta)

    u = _shear_fourier(u, a, axis="x")
    u = _shear_fourier(u, b, axis="y")
    u = _shear_fourier(u, a, axis="x")

    return u

def fourier_interp(
    u: Array,
    interp_fac: int | tuple[int, int],
) -> Array:
    """
    Fourier interpolation by zero-padding the Fourier plane.

    Assumes unit pixel spacing on input, so output spacing becomes
    smaller by the padding factor.
    """
    Ny_in, Nx_in = u.shape
    padfac_y, padfac_x = unpack_size(interp_fac)

    Ny_out = padfac_y * Ny_in
    Nx_out = padfac_x * Nx_in

    u_fft = np.fft.fftshift(np.fft.fft2(u))
    u_fft_pad = pad_to(u_fft, (Ny_out, Nx_out))

    u_interp = (Ny_out / Ny_in) * (Nx_out / Nx_in) * np.fft.ifft2(
        np.fft.ifftshift(u_fft_pad)
    )
    return u_interp

def fourier_rotate(
    u: Array,
    theta: float,
    pad_fac: int | tuple[int, int] = 2,
    interp_fac: int | tuple[int, int] = 2,
    real: bool = True,
) -> Array:
    """
    Rotate a 2D field by angle theta using the exact three-shear decomposition.

    Applying the method from Larkin et al. (1997), we pad in both the spatial
    and Fourier domains before performing the three-shear rotation.
    """

    Ny_in, Nx_in = u.shape
    npad = (Nx_in*pad_fac, Ny_in*pad_fac)
    u_pad = pad_to(u, npad)
    u_interp = fourier_interp(u_pad, interp_fac)
    u_rot = _rotate_fourier(u_interp, theta)
    u_crop = crop_to(u_rot[::interp_fac, ::interp_fac], (Nx_in, Ny_in))
    if real:
        return np.real(u_crop)
    else:
        return u_crop