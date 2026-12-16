"""
Computational Magnetic Resonance Imaging (CMRI) 2026/2027 Winter semester

- Author          : Jinho Kim, Haiting Huang
- Email           : <jinho.kim@fau.de>
- Contact         : <haiting.huang@fau.de>
"""

from typing import Tuple

import matplotlib.pyplot as plt
import numpy as np
import pywt
import utils
from tqdm import tqdm


class Lab08_op:

    def load_data(self):
        """
        Load data
        kdata_fs: fully sampled k-space data
        kdata_us: undersampled k-space data
        """
        # task 1.1
        mat = utils.load_data("data_lab8.mat")
        kdata_fs = np.flip(mat["kfull"])
        kdata_us = np.flip(mat["kacc"])

        return kdata_fs, kdata_us

    def dwt2(
        self, x: np.ndarray, wavelet: str = "db4", mode: str = "periodization", level: int = 4, axes: tuple = (-2, -1)
    ) -> Tuple[np.ndarray, list]:
        """
        Discrete 2D wavelet transform

        Args:
            x (ndarray):                data to be transformed
            wavelet (str, optional):    wavelet to use. Defaults to 'db4'.
            mode (str, optional):       Signal extension mode. Defaults to 'periodization'.
            level (int, optional):      Decomposition level. Defaults to 4.
            axes (tuple, optional):     Axis over which to compute the DWT. Defaults to (-2, -1).

        Returns:
            Complex wavelet transformed data (coeff_arr, coeff_slice)
                - coeff_arr: Wavelet transform coefficient array. dtype=complex
                - coeff_slice: List of slices corresponding to each coefficient.
        """
        # task 1.2.1
        # Your code here ...
        real = x.real
        imag = x.imag
        coeffs_real = pywt.wavedec2(data=real, wavelet=wavelet, mode=mode, level=level, axes=axes)
        coeffs_imag = pywt.wavedec2(data=imag, wavelet=wavelet, mode=mode, level=level, axes=axes)

        coeff_arr_real, coeff_slice_real = pywt.coeffs_to_array(coeffs_real, axes=axes)
        coeff_arr_imag, coeff_slice_imag = pywt.coeffs_to_array(coeffs_imag, axes=axes)

        coeff_arr = coeff_arr_real + 1j * coeff_arr_imag
        coeff_slice = coeff_slice_real  # same as coeff_slice_imag

        return coeff_arr, coeff_slice

    def idwt2(
        self, coeff_arr: np.ndarray, coeff_slice: list, wavelet: str = "db4", mode: str = "periodization"
    ) -> np.ndarray:
        """
        Inverse discrete 2D wavelet transform

        Args:
            coeff_arr (ndarray):        Wavelet transform coefficient array
            coeff_slice (list):         List of slices corresponding to each coefficient
            wavelet (str, optional):    wavelet to use. Defaults to 'db4'.
            mode (str, optional):       Signal extension mode. Defaults to 'periodization'.

        Returns:
            rec_complex (ndarray):      Reconstructed complex data
        """
        # task 1.2.2
        # Your code here ...
        coeff_arr_real, coeff_arr_imag = coeff_arr.real, coeff_arr.imag
        coeffs_real = pywt.array_to_coeffs(arr=coeff_arr_real, coeff_slices=coeff_slice, output_format="wavedec2")
        coeffs_imag = pywt.array_to_coeffs(arr=coeff_arr_imag, coeff_slices=coeff_slice, output_format="wavedec2")

        real = pywt.waverec2(coeffs=coeffs_real, wavelet=wavelet, mode=mode)
        imag = pywt.waverec2(coeffs=coeffs_imag, wavelet=wavelet, mode=mode)

        rec_complex = real + 1j * imag

        return rec_complex

    def is_wt_sparser(self, gt: np.ndarray, coeff_arr_cmplx: np.ndarray) -> bool:
        """
        Is Wavelet Transform sparser than the ground truth?
        Compute the L1-norm of the ground truth and the wavelet transformed data.

        Args:
            gt (ndarray):               Ground truth image
            coeff_arr_cmplx (ndarray):  Complex wavelet transformed data

        Returns:
            bool:                       True if the wavelet transform is sparser than the ground truth
        """
        # task 1.2.4
        # Your code here ...

        l1_gt = np.sum(np.abs(gt))
        l1_wt = np.sum(np.abs(coeff_arr_cmplx))

        return l1_gt > l1_wt

    def compress(self, coeff_arr: np.ndarray, comp_factor: int) -> np.ndarray:
        """Compress wavelet coefficients by the comp_factor

        Args:
            coeff_arr (ndarray):        Wavelet coefficients
            comp_factor (int):          Compression factor

        Returns:
            coeff_arr:                  Compressed wavelet coefficients. dtype=complex
        """
        # task 1.3.1
        # Your code here ...
        N = coeff_arr.size
        k = N // comp_factor
        threshold = np.sort(np.abs(coeff_arr).ravel())[-k]

        coeff_arr = np.where(np.abs(coeff_arr) < threshold, 0, coeff_arr)

        return coeff_arr

    def calc_acc_rate(self, kdata_fs: np.ndarray, kdata_us: np.ndarray) -> float:
        """
        Calculate acceleration rate

        Args:
            kdata_fs (ndarray):         Fully sampled k-space data
            kdata_us (ndarray):         Undersampled k-space data

        Returns:
            acc_rate (float):           Acceleration rate
        """
        # task 2.1.1
        # Your code here ...
        acc_rate = np.count_nonzero(kdata_fs) / np.count_nonzero(kdata_us)

        return acc_rate

    def get_sampling_mask(self, kdata_us: np.ndarray) -> np.ndarray:
        """
        Get the sampling mask

        Args:
            kdata_us (ndarray):         Undersampled k-space data

        Returns:
            mask (ndarray):             Sampling mask, dtype=bool
        """
        # task 2.1.2
        # Your code here ...

        mask = kdata_us != 0
        return mask

    def soft_threshold(self, coeff_arr: np.ndarray, lamda: float) -> np.ndarray:
        """
        Soft-threshold

        Args:
            coeff_arr (ndarray):    Approximated coefficients
            lamda (float):          Threshold value

        Returns:
            Soft-thresholded coefficients. dtype=complex
        """
        # task 2.2.1
        # Your code here ...
        mag_new = np.maximum(np.abs(coeff_arr) - lamda, 0)
        phase = np.exp(1j * np.angle(coeff_arr))
        thresholded = mag_new * phase

        return thresholded

    def calc_cost(self, kdata: np.ndarray, m_n: np.ndarray, mask: np.ndarray, lamda: float, **kwargs) -> float:
        """
        Calculate the cost function of the CS reconstruction.
        ||Em-d||_2^2 + lambda||Tm||_1

        Args:
            kdata (ndarray):        Undersampled kspace
            m_n (ndarray):          Reconstructed image at n-th iteration
            mask (ndarray):         Sampling mask
            lamda (float):          Regularization parameter

        Returns:
            cost (float):              Cost function value
        """
        # PLEASE IGNORE HERE AND DO NOT MODIFY THIS PART.
        dwt2 = kwargs.get("dwt2", self.dwt2)

        # task 2.2.3
        # Your code here ...
        E = utils.fft2c(m_n) * mask  # E
        first = np.sum(np.abs(E - kdata) ** 2)  # ||Em-d||_2^2; squared L2 norm => without sqrt

        T, _ = dwt2(m_n)
        second = lamda * np.sum(np.abs(T))

        cost = first + second

        return cost

    def cs_ista_1(self, m_n: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """
        E * m_n
        @Return: complex-valued array 
        """
        # task 2.2.2
        ista_1 = utils.fft2c(m_n) * mask
        return ista_1

    def cs_ista_2(self, Em: np.ndarray, d: np.ndarray) -> np.ndarray:
        """
        ista_1 - d
        @Return: complex-valued array 
        """
        # task 2.2.2
        return Em - d

    def cs_ista_3(self, Em_d: np.ndarray) -> np.ndarray:
        """
        E^H * ista_2
        @Return: complex-valued array 
        """
        # task 2.2.2
        EH = utils.ifft2c(Em_d)
        # return EH * Em_d
        return utils.ifft2c(Em_d)

    def cs_ista_4(self, m_n: np.ndarray, EhDC: np.ndarray) -> np.ndarray:
        """
        m_n - ista_3
        @Return: complex-valued array 
        """
        # task 2.2.2
        return m_n - EhDC

    def cs_ista_5(self, m_n_EhDC: np.ndarray, **kwargs) -> Tuple[np.ndarray, list]:
        """
        T(ista_4)
        @Return: complex-valued array in np.ndarray
        """
        # PLEASE IGNORE HERE AND DO NOT MODIFY THIS PART.
        dwt2 = kwargs.get("dwt2", self.dwt2)

        # task 2.2.2
        return dwt2(m_n_EhDC)

    def cs_ista_6(self, T: np.ndarray, lamda: float, **kwargs) -> np.ndarray:
        """
        S(ista_5)
        @Return: complex-valued array 
        """
        # PLEASE IGNORE HERE AND DO NOT MODIFY THIS PART.
        soft_threshold = kwargs.get("soft_threshold", self.soft_threshold)

        # task 2.2.2
        return soft_threshold(T, lamda)

    def cs_ista_7(self, S: np.ndarray, slices: list, **kwargs) -> np.ndarray:
        """
        T^{-1}(ista_6)
        @Return: complex-valued array 
        """
        # PLEASE IGNORE HERE AND DO NOT MODIFY THIS PART.
        idwt2 = kwargs.get("idwt2", self.idwt2)

        # task 2.2.2
        return idwt2(S, slices)

    def cs_ista(
        self, kdata: np.ndarray, lamda_percent: float, n_it: int, show_pbar: bool = True, **kwargs
    ) -> np.ndarray:
        """
        Compressed Sensing using the iterative soft-threshold algorithm

        Args:
            kdata (ndarray):        Undersampled kspace
            lamda_percent (float):  Regularization parameter [%]
            n_it (int):             Maximum iteration number

        Returns:
            m (ndarray):            Final CS reconstructed image, dtype = complex
            inter_m (list):         A list containing the initial solution and and intermediate reconstructions
            costs (list):           A list containing the cost at each iteration
        """
        # PLEASE IGNORE HERE AND DO NOT MODIFY THIS PART.
        # To use nest kwargs, you can use the following code.
        # calc_cost(..., dwt2=kwargs.get("dwt2", self.dwt2))
        get_sampling_mask = kwargs.get("get_sampling_mask", self.get_sampling_mask)
        dwt2 = kwargs.get("dwt2", self.dwt2)
        calc_cost = kwargs.get("calc_cost", self.calc_cost)
        cs_ista_1 = kwargs.get("cs_ista_1", self.cs_ista_1)
        cs_ista_2 = kwargs.get("cs_ista_2", self.cs_ista_2)
        cs_ista_3 = kwargs.get("cs_ista_3", self.cs_ista_3)
        cs_ista_4 = kwargs.get("cs_ista_4", self.cs_ista_4)
        cs_ista_5 = kwargs.get("cs_ista_5", self.cs_ista_5)
        cs_ista_6 = kwargs.get("cs_ista_6", self.cs_ista_6)
        cs_ista_7 = kwargs.get("cs_ista_7", self.cs_ista_7)

        # TODO task 2.2.2
        lamda = lamda_percent / 100

        mask = get_sampling_mask(kdata)
        m_n = utils.ifft2c(kdata)  # Initial solution
        coeffs, _ = dwt2(m_n)
        threshold = np.max(np.abs(coeffs)) * lamda

        inter_m, costs = [], []

        if show_pbar:
            pbar = tqdm(total=n_it, unit="iter", leave=True)

        for it in range(n_it):
            inter_m.append(abs(m_n))

            # Iterative Soft Threshold Compressed Sensing Algorithm
            # TODO Your code here ...

            # Calculate the cost
            cost = calc_cost(kdata, m_n, mask, lamda)
            costs.append(cost)

            # Update the solution
            # TODO Your code here ...
            ista_1 = cs_ista_1(m_n, mask)
            ista_2 = cs_ista_2(ista_1, kdata)
            ista_3 = cs_ista_3(ista_2)
            ista_4 = cs_ista_4(m_n, ista_3)
            ista_5, slices = cs_ista_5(ista_4)
            ista_6 = cs_ista_6(ista_5, threshold)
            ista_7 = cs_ista_7(ista_6, slices)
            m_n = ista_7

            if show_pbar:
                pbar.set_description(desc=f"Iteration {it: 2d}")
                pbar.set_postfix({"Cost": f"{cost: .5f}"})
                pbar.update()

        inter_m.append(abs(m_n))
        return m_n, inter_m, costs[1:]


if __name__ == "__main__":
    # %% Load modules
    # This import is necessary to run the code cell-by-cell
    from lab08 import *

    save_plots = True
    # %% 1.1 Load data
    op = Lab08_op()
    kdata_fs, kdata_us = op.load_data()

    # %% 1.2 Wavelet transform
    # 1.2.1, 1.2.2 implementation of wavelet transforms

    # 1.2.3 reconstruct fully sampled k-space and show sparse representation
    gt = utils.ifft2c(kdata_fs)
    coeff_arr_cmplx, coeff_slice = op.dwt2(gt)

    # display fully sampled reconstruction and its sparse representation
    utils.imshow([gt], titles=["Ground truth"], filename="task_1-2_ground_truth.png" if save_plots else None)
    utils.imshow(
        [coeff_arr_cmplx], titles=["WT coefficients"], norm=0.3,
        filename="task_1-2_WT_coefficients.png" if save_plots else None
    )

    # 1.2.4 Compare the sparsity of these two representations
    sparser = op.is_wt_sparser(gt, coeff_arr_cmplx)
    print(f"Is Wavelet Transform sparser than the ground truth? : {sparser}")


    # %% 1.3 Thresholding
    # 1.3.1, 1.3.2 Implementation, thresholding and reconstruction
    C = [5, 10, 20]
    recons = []
    for factor in C:
        compressed = op.compress(coeff_arr_cmplx.copy(), factor)
        recon = op.idwt2(compressed, coeff_slice)
        recons.append(recon)

    # 1.3.3 plot compressed images with NMSE and error images
    norm_gt = utils.normalization(np.abs(gt))
    diff_imgs = [norm_gt - utils.normalization(np.abs(i)) for i in recons]

    utils.imshow(
        recons, gt=gt, titles=[f"Comppressed by factor {factor}" for factor in C],
        suptitle="Reconstruction",
        filename="task_1-3_reconstructions.png" if save_plots else None
    )
    utils.imshow(
        diff_imgs, titles=[f"Compressed by factor {factor}" for factor in C],
        suptitle="Reoncstruction error",
        filename="task_1-3_reconstruction_errors.png" if save_plots else None
    )

    # %% 2.1 undersampled k-space
    # 2.1.1 acceleration rate
    acc_ratio = op.calc_acc_rate(kdata_fs, kdata_us)

    print(f"Acceleration rate: {acc_ratio}")

    # 2.1.2 undersampling pattern
    sampling_mask = op.get_sampling_mask(kdata_us)

    utils.imshow([sampling_mask], titles=["Undersampling pattern"], filename="task_2-1_undersampling_pattern.png" if save_plots else None)

    # %% 2.2 compressed sensing reconstruction
    # 2.2.1 implementation of soft thresholding

    # 2.2.2 implement reconstruction

    # 2.2.3 calculate the cost

    # 2.3 reconstruct the undersampled kdata using compressed sensing iterative soft-thresholding algorithm
    lambdas = [5, 1, 0.5]
    cost_list = []
    for i, lamda in enumerate(lambdas, start=1):
        rec, inter_m, costs = op.cs_ista(kdata_us, lamda, 30)
        utils.create_gif(inter_m, f"CS-{i}")
        utils.imshow(
            [inter_m[0], rec, np.abs(gt) - (np.abs(rec)), np.abs(gt) - np.abs(inter_m[0])],
            gt=gt,
            titles=[
                "Initial solution",
                "CS reconstructed image",
                f"Error image (L1_norm: {np.linalg.norm(rec, ord=1):.2f})",
                "Initial recon error"
            ],
            suptitle=f"CS-ISTA (lambda={lamda})",
            filename=f"task_2-3_CS-ISTA_lambda{str(lamda).replace('.', ',')}.png" if save_plots else None
        )
        cost_list.append(costs)

    # plot: initial reconstruction, final reconstruction, error images
    
    # compute value of the cost function over iterations
    f, a = plt.subplots()
    for cost, lamda in zip(cost_list, lambdas):
        a.plot(cost, label=f"lambda={lamda}")
    plt.legend()
    plt.xlabel("Iteration")
    plt.ylabel("Cost")
    if save_plots:
        plt.savefig("Results/task_2-3_costs.png")
    plt.show()


