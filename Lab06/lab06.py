"""
Computational Magnetic Resonance Imaging (CMRI) 2026/2027 Winter semester

- Author          : Jinho Kim, Haiting Huang
- Email           : <jinho.kim@fau.de>
- Contact         : <haiting.huang@fau.de>
"""
from typing import Tuple

import h5py
import numpy as np
import utils
from numpy.linalg import pinv


class Lab06_op:

    def load_data(self, dpath="data_brain_8coils.mat"):
        """
        Load data
        kdata: Fully sampled k-space data
        sens_maps: coil sensitivity maps
        noise_maps: noise-only scan
        psi: noise covariance matrix
        """
        # task 1.1
        mat = utils.load_data(dpath)
        kdata = mat["d"]
        sens_maps = mat["c"]
        noise_maps = mat["n"]
        psi = np.cov(noise_maps.T)

        self.set_self(kdata)

        return kdata, sens_maps, noise_maps, psi

    def set_self(self, kdata):
        self.PE, self.RO, self.nCoil = kdata.shape

    def load_SESNE(self, R, dpath=None):
        """
        Load SENSE reconstruction for later comparison with GRAPPA reconstruction
        """
        # task 1.2
        if dpath is None:
            dpath = utils._get_root() / "SENSE_recons.h5"

        with h5py.File(dpath, "r") as f:
            sense_recon = f[f"SENSE_R{R}"][...]

        return sense_recon

    def get_acs(self, kdata: np.ndarray, nACS: int) -> np.ndarray:
        """
        Get ACS from the kspace

        @param kdata:       The kspace data [PE, RO, nCoil]
        @param nACS:        The number of ACS lines

        @return: acs:       The auto-calibration signal [nACS, RO, nCoil], dtype: complex
        """
        # task 2.1.1
        # Your code here ...
        PE, RO, nCoil = kdata.shape
        center = PE // 2
        start_idx = center - nACS // 2
        acs = np.zeros((nACS, RO, nCoil), dtype=complex)
        acs = kdata[start_idx : start_idx + nACS, :, :]
        return acs

    def get_block_h(self, kernel_size: Tuple[int, int], R: int) -> int:
        """
        Get the height of the GRAPPA block

        @param kernel_size:     The GRAPPA kernel size, Union[(2, 3), (4, 5), (6, 7)]
        @param R:               The acceleration factor

        @return:                The height of the block
        """
        # task 2.1.2
        # Your code here ...
        kernel_PE = kernel_size[0]
        block_height = (kernel_PE - 1) * R + 1
        return block_height

    def get_block_w(self, kernel_size: Tuple[int, int]) -> int:
        """
        Get the width of the GRAPPA block

        @param kernel_size:     The GRAPPA kernel size, Union[(2, 3), (4, 5), (6, 7)]

        @return:                The width of the block
        """
        # task 2.1.3
        # Your code here ...
        return kernel_size[1]  # kernel_RO

    def get_n_b(self, nACS: int, kernel_size: Tuple[int, int], R: int, **kwargs) -> int:
        """
        Get the number of blocks required to slide over the ACS

        @param nACS:            The number of ACS lines
        @param kernel_size:     The GRAPPA kernel size, Union[(2, 3), (4, 5), (6, 7)]
        @param R:               The acceleration factor

        @return: n_b:           The number of blocks in the ACS
        """
        # PLEASE IGNORE HERE AND DO NOT MODIFY THIS PART.
        get_block_h = kwargs.get("get_block_h", self.get_block_h)
        get_block_w = kwargs.get("get_block_w", self.get_block_w)

        # task 2.1.4
        # Your code here ...
        block_h = get_block_h(kernel_size, R)
        block_w = get_block_w(kernel_size)

        n_b = (nACS - block_h + 1) * (self.RO - block_w + 1)

        return n_b

    def get_n_kc(self, kernel_size: Tuple[int, int]) -> int:
        """
        Get n_k * n_c. This is the number of coefficients required in weight calculation

        @param kernel_size:     The GRAPPA kernel size, Union[(2, 3), (4, 5), (6, 7)]

        @return: n_kc:          The number of coils and kernel size, n_kc in the lecture slides
        """
        # task 2.1.5
        # Your code here ...
        kernel_PE, kernel_RO = kernel_size

        n_kc = kernel_PE * kernel_RO * self.nCoil

        return n_kc

    def extract(
        self, acs: np.ndarray, nACS: int, kernel_size: Tuple[int, int], R: int, **kwargs
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Extract source and target points from ACS

        @param acs:             The auto-calibration signal [nACS, RO, nCoil]
        @param nACS:            The number of ACS lines
        @param kernel_size:     The GRAPPA kernel size, Union[(2, 3), (4, 5), (6, 7)]
        @param R:               The acceleration factor

        @return:
            src :               source points [n_b x n_kc], dtype: complex
            targ:               target points [R-1 x n_b x nCoil], dtype: complex
        """
        # PLEASE IGNORE HERE AND DO NOT MODIFY THIS PART.
        get_n_b = kwargs.get("get_n_b", self.get_n_b)
        get_n_kc = kwargs.get("get_n_kc", self.get_n_kc)
        get_block_h = kwargs.get("get_block_h", self.get_block_h)

        # task 2.1.6
        # Your code here ...
        kernel_PE, kernel_RO = kernel_size
        n_b = get_n_b(nACS, kernel_size, R)
        n_kc = get_n_kc(kernel_size)
        block_h = get_block_h(kernel_size, R)
        block_w = self.get_block_w(kernel_size)
        t0 = (kernel_PE // 2 - 1) * R + 1  # first traget row in block
        t1 = t0 + R - 1  # one past target row
        center = kernel_RO // 2

        src = np.zeros((n_b, n_kc), dtype=complex)
        targ = np.zeros((R-1, n_b, self.nCoil), dtype=complex)

        i = 0
        for y in range(nACS - block_h + 1):
            for x in range(self.RO - block_w + 1):
                block = acs[y : y + block_h, x : x + block_w, :]  # [block_h, block_w, nCoil]
                src[i] = block[::R].flatten()  # [kernel_PE, kernel_RO, nCoil].flatten() into [n_kc]
                targ[:, i, :] = block[t0 : t1, center, :]  # [R-1, nCoil]
                i += 1

        return src, targ

    def get_weights(self, src: np.ndarray, targ: np.ndarray) -> np.ndarray:
        """
        Get the weights for GRAPPA reconstruction.
        Use pinv function from numpy.linalg to get the pseudo-inverse.
        Use @ operator for matrix multiplication.

        @param src:         The source points [n_b x n_kc]
        @param targ:        The target points [R-1 x n_b x nCoil]

        @return:            The weights for GRAPPA reconstruction [R-1, n_kc, nCoil], dtype: complex
        """
        # task 2.1.7
        # Your code here ...
        weights = pinv(src) @ targ
        return weights

    def get_mask(self, kdata: np.ndarray, R: int) -> np.ndarray:
        """
        Get undersampling mask based on the acceleration factor R along phase-encoding direction.
        The first phase-encoding line should be kept

        @param kdata:       The kspace data [PE, RO, nCoil]
        @param R:           The acceleration factor

        @return:            Undersampling mask [PE, RO, nCoil], dtype: complex
        """
        # task 2.2.1
        # Your code here ...
        mask = np.zeros_like(kdata)
        mask[::R, :] = 1
        return mask

    def undersample(self, kdata: np.ndarray, R: int, acs: np.ndarray, nACS: int, **kwargs) -> np.ndarray:
        """
        Undersample the kdata along the PE direction while keeping the original size and the ACS.
        Apply the undersampling mask to the kdata and fill the ACS lines with the ACS data.

        @param kdata:       kdata [PE, RO, nCoil]
        @param R:           The acceleration factor
        @param acs:         The auto-calibration signal [nACS, RO, nCoil]
        @param nACS:        The number of ACS lines

        @return:            Undersampled kdata [PE, RO, nCoil], dtype: complex
        """
        # PLEASE IGNORE HERE AND DO NOT MODIFY THIS PART.
        get_mask = kwargs.get("get_mask", self.get_mask)

        # task 2.2.2
        # Your code here ...
        mask = get_mask(kdata, R)
        start_idx = self.PE // 2 - nACS // 2

        undersampled = kdata * mask
        undersampled[start_idx : start_idx + nACS] = acs

        return undersampled

    def get_pad_PE_up(self, kernel_PE: int, R: int) -> int:
        """
        Get the padding size for the PE direction (up)

        @param kernel_PE:       The PE size of the kernel
        @param R:               The acceleration factor

        @return:                The padding size
        """
        # task 2.3.1
        # Your code here ...
        ps = (kernel_PE // 2 - 1) * R
        return ps

    def get_pad_PE_down(self, kernel_PE: int, R: int) -> int:
        """
        Get the padding size for the PE direction (down)

        @param kernel_PE:       The PE size of the kernel
        @param R:               The acceleration factor

        @return:                The padding size
        """
        # task 2.3.1
        # Your code here ...
        gap = ((self.PE - 2) // R) * R
        ps = gap + (kernel_PE // 2) * R - (self.PE - 1)
        return ps

    def get_pad_RO_left(self, kernel_RO: int) -> int:
        """
        Get the padding size for the RO direction (left)

        @param kernel_RO:       The RO size of the kernel

        @return:                The padding size of the left readout direction
        """
        # task 2.3.1
        # Your code here ...
        ps = kernel_RO // 2
        return ps

    def get_pad_RO_right(self, kernel_RO: int) -> int:
        """
        Get the padding size for the RO direction (right)

        @param kernel_RO:       The RO size of the kernel

        @return:                The padding size of the right readout direction
        """
        # task 2.3.1
        # Your code here ...
        ps = kernel_RO // 2
        return ps

    def zero_padding(self, input_k: np.ndarray, kernel_size: Tuple[int, int], R: int, **kwargs) -> np.ndarray:
        """
        Zero padding for interpolation

        @param input_k:         Input kdata [PE, RO, nCoil]
        @param kernel_size:     The GRAPPA kernel size, Union[(2, 3), (4, 5), (6, 7)]
        @param R:               Acceleration factor

        @return:
            zp_kdata:           Zero-padded kspace [PE + pad_PE_up + pad_PE_down, RO + pad_RO_left + pad_RO_right, nCoil], dtype: complex
        """
        # PLEASE IGNORE HERE AND DO NOT MODIFY THIS PART.
        get_pad_PE_up = kwargs.get("get_pad_PE_up", self.get_pad_PE_up)
        get_pad_PE_down = kwargs.get("get_pad_PE_down", self.get_pad_PE_down)
        get_pad_RO_left = kwargs.get("get_pad_RO_left", self.get_pad_RO_left)
        get_pad_RO_right = kwargs.get("get_pad_RO_right", self.get_pad_RO_right)

        # task 2.3.2
        # Your code here ...
        kernel_PE, kernel_RO = kernel_size
        pad_PE_up = get_pad_PE_up(kernel_PE, R)
        pad_PE_down = get_pad_PE_down(kernel_PE, R)
        pad_RO_left = get_pad_RO_left(kernel_RO)
        pad_RO_right = get_pad_RO_right(kernel_RO)

        zp_kdata = np.pad(input_k, pad_width=((pad_PE_up, pad_PE_down), (pad_RO_left, pad_RO_right), (0, 0)), mode="constant")  # constant default is zero padding

        return zp_kdata

    def grappa_core(
        self, kdata_us: np.ndarray, weights: np.ndarray, kernel_size: Tuple[int, int], R: int, **kwargs
    ) -> np.ndarray:
        """
        This method interpolates missing kdata coefficients using GRAPPA weights

        @param kdata_us:        The undersampled kspace data [PE, RO, nCoil]
        @param weights:         The GRAPPA weights [R-1, n_kc, nCoil]
        @param kernel_size:     The GRAPPA kernel size, Union[(2, 3), (4, 5), (6, 7)]
        @param R:               The acceleration factor

        @return:                The GRAPPA reconstructed kspace [PE + pad_PE_up + pad_PE_down, RO + pad_RO_left + pad_RO_right, nCoil], dtype: complex
        """
        # PLEASE IGNORE HERE AND DO NOT MODIFY THIS PART.
        get_block_h = kwargs.get("get_block_h", self.get_block_h)
        zero_padding = kwargs.get("zero_padding", self.zero_padding)

        # task 2.4.1
        # Your code here ...
        kernel_PE, kernel_RO = kernel_size
        block_h = get_block_h(kernel_size, R)
        block_w = kernel_RO
        zero_padded = zero_padding(kdata_us, kernel_size, R)
        t0 = (kernel_PE // 2 - 1) * R + 1
        t1 = t0 + R - 1
        center = kernel_RO // 2

        for y in range(0, zero_padded.shape[0] - block_h + 1, R):
            for x in range(0, zero_padded.shape[1] - block_w + 1):
                src = zero_padded[y : y + block_h, x : x + block_w, :][::R].flatten()
                zero_padded[y + t0 : y + t1, x + center, :] = src @ weights

        grappa_k = zero_padded

        return grappa_k

    def crop2original(self, padded_input_k: np.ndarray, kernel_size: Tuple[int, int], R: int, **kwargs) -> np.ndarray:
        """
        Crop the padded kspace to its original size

        @param padded_input_k:      Padded kspace [PE + pad_PE_up + pad_PE_down, RO + pad_RO_left + pad_RO_right, nCoil]
        @param kernel_size:         The GRAPPA kernel size, Union[(2, 3), (4, 5), (6, 7)]
        @param R:                   Acceleration factor

        @return:                    Cropped kspace [PE, RO, nCoil], dtype: complex
        """
        # PLEASE IGNORE HERE AND DO NOT MODIFY THIS PART.
        get_pad_PE_up = kwargs.get("get_pad_PE_up", self.get_pad_PE_up)
        get_pad_RO_left = kwargs.get("get_pad_RO_left", self.get_pad_RO_left)

        # task 2.5.1
        # Your code here ...
        kernel_PE, kernel_RO = kernel_size
        pad_PE_up = get_pad_PE_up(kernel_PE, R)
        pad_RO_left = get_pad_RO_left(kernel_RO)

        padded_input_k = padded_input_k[pad_PE_up : pad_PE_up + self.PE, pad_RO_left : pad_RO_left + self.RO]

        return padded_input_k

    def data_consistency(self, input_k: np.ndarray, kdata_us: np.ndarray) -> np.ndarray:
        """
        Data consistency step for GRAPPA.
        The retained k-space data should remain consistent to its original data

        @param input_k:         GRAPPA reconstructed kspace [PE, RO, nCoil]
        @param kdata_us:        Undersampled kspace [PE, RO, nCoil]

        @return:                GRAPPA reconstructed kspace with the original signal [PE, RO, nCoil], dtype: complex
        """
        # task 2.6.1
        # Your code here ...
        measured_positions = kdata_us != 0
        dc_k = np.where(measured_positions, kdata_us, input_k)
        return dc_k

    def run_grappa(self, kdata: np.ndarray, nACS: int, kernel_size: Tuple[int, int], R: int) -> np.ndarray:
        """
        Running GRAPPA algorithm for the undersampled kdata at the acceleration factor R
        The GRAPPA algorithm is applyed with nACS ACS lines and kernel size.

        @param kdata:           The kspace data [PE, RO, nCoil]
        @param nACS:            The number of ACS lines
        @param kernel_size:     The GRAPPA kernel size, Union[(2, 3), (4, 5), (6, 7)]
        @param R:               The acceleration factor

        @return:                GRAPPA reconstructed kspace [PE, RO, nCoil], dtype: complex
        """
        acs = self.get_acs(kdata, nACS)
        src, targ = self.extract(acs, nACS, kernel_size, R)
        weights = self.get_weights(src, targ)

        kdata_us = self.undersample(kdata, R, acs, nACS)

        grappa_k_zp = self.grappa_core(kdata_us, weights, kernel_size, R)
        grappa_k_cropped = self.crop2original(grappa_k_zp, kernel_size, R)
        grappa_k = self.data_consistency(grappa_k_cropped, kdata_us)

        return grappa_k


if __name__ == "__main__":
    # %% Load modules
    # This import is necessary to run the code cell-by-cell
    from lab06 import *

    save_plots = False
    # %% 1.1 Load data
    op = Lab06_op()
    kdata, sens_maps, noise_maps, psi = op.load_data()

    # %% 2. Implement GRAPPA reconstruction methods above

    # %% 3. GRAPPA reconstruction
    # 3.1 fixed kernel size, varing acceleration rate
    kernel_size = (2, 3)
    nacs = 24
    R = [2, 3, 4]

    grappa_k = None
    recons = None

    ground_truth = None

    # plot and show NMSE of the reconstructions


    # %% 3.2 another fixed kernel size, varing acceleration rate
    kernel_size = (4, 5)

    grappa_k = None
    recons = None

    kernel_size = (6, 7)

    grappa_k = None
    recons = None

    # plot above reconstructions: kernel_size=[(2, 3), (4, 5), (6, 7)], R=[2, 3, 4], acs=24


    # %% 3.3 more ACS lines
    kernel_size = (2, 3)
    R = [2, 3, 4]
    nacs = [36, 48, 60]

    grappa_k = None
    recons = None

    # plot the reconstructions


    # %% 3.4 compare GRAPPA and SENSE
    kernel_size = (2, 3)
    nacs = 24
    R = [2, 3, 4]

    grappa_k = None
    recons_grappa = None

    recons_sense = None

    # plot SENSE and GRAPPA reconstruction