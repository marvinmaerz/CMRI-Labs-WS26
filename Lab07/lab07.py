"""
Computational Magnetic Resonance Imaging (CMRI) 2026/2027 Winter semester

- Author          : Jinho Kim, Haiting Huang
- Email           : <jinho.kim@fau.de>
- Contact         : <haiting.huang@fau.de>
"""

from typing import Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torchkbnufft as tkbn
import utils
from torchkbnufft.modules.kbnufft import KbNufft as NUFFT_Forward_OP
from torchkbnufft.modules.kbnufft import KbNufftAdjoint as NUFFT_Adjoint_OP
from tqdm.auto import tqdm


class Lab07_op:

    def __init__(self):
        self.PI = np.pi

        # For NUFFT operator
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def load_data(self):
        """
        Load data
        kspace: radial kspace data
        sens_maps: receive coil sensitivity maps
        traj: radial trajectory
        dc_weights: used for density compensation
        gt: ground truth image
        """
        # task 2.1
        mat = utils.load_data("data_radial_brain_4ch.mat")
        kspace = mat["kdata"]
        sens_maps = mat["c"]
        traj = mat["k"]  # range of traj: -0.5~0.5
        dc_weights = mat["w"]
        gt = mat["img_senscomb"]

        return kspace, sens_maps, traj, dc_weights, gt

    def get_nufft_ob(self, im_size: Tuple[int, int], grid_size: Tuple[int, int]) -> tkbn.KbNufft:
        """
        Define a NUFFT forward operator

        Args:
            im_size:            Size of image
            grid_size:          Size of grid for interpolation,
                                typically 1.25 to 2 times ``im_size``.

        Returns:
            nufft_ob:           NUFFT operator
        """
        # task 2.3.1
        # Your code here ...
        nufft_ob = NUFFT_Forward_OP(im_size=im_size, grid_size=grid_size).to(self.device)
        return nufft_ob

    def get_nufft_adj_ob(self, im_size: Tuple[int, int], grid_size: Tuple[int, int]) -> tkbn.KbNufftAdjoint:
        """
        Define a adjoint NUFFT operator with the given parameters.
        Don't forget to set the device to self.device.


        Args:
            im_size:            Size of image
            grid_size:          Size of grid for interpolation,
                                typically 1.25 to 2 times ``im_size``.

        Returns:
            nufft_adj_ob:       Adjoint NUFFT operator
        """
        # task 2.3.2
        # Your code here ...
        nufft_adj_ob = NUFFT_Adjoint_OP(im_size=im_size, grid_size=grid_size).to(self.device)
        return nufft_adj_ob

    def get_nufft_kdata(self, kdata: np.ndarray, dc_weights: Optional[np.ndarray] = None) -> torch.Tensor:
        """
        This method converts the k-space data to the format that NUFFT operator can use.
        Don't forget to set the device to self.device.

        Args:
            kdata: k-space data. (shape of [Readout, Spokes, Channels])
            dc_weights: [Optional] Density compensation weights. When dc_weights is given, apply it to kdata. (shape of [Readout, Spokes])

        Returns:
            kdata_nufft: k-space data in the format that NUFFT operator can use. (shape of [Batch(1), Channels, Readout*Spokes])
        """
        kdata_nufft = kdata.copy()

        # task 2.3.3
        # Your code here ...
        R, S, C = kdata.shape
        if dc_weights is not None:
            dc_weights = np.expand_dims(dc_weights, 2)  # shape [Readout, Spokes, 1] for broadcasting with kdata
            kdata_nufft = kdata_nufft * dc_weights

        kdata_nufft = kdata_nufft.transpose((2,0,1))  # [C,R,S]
        kdata_nufft = kdata_nufft.reshape((1, C, R * S))  # first dim is batch
        kdata_nufft = torch.from_numpy(kdata_nufft).to(torch.complex64).to(self.device)
        return kdata_nufft

    def get_nufft_traj(self, traj: np.ndarray) -> torch.Tensor:
        """
        This method converts the trajectory to the format that NUFFT operator can use.
        traj in the provided .mat file is in the range of [-0.5 ~ 0.5], while NUFFT operator requires the range of [-PI ~ PI].
        Don't forget to set the device to self.device.

        Args:
            traj: Trajectory of the k-space data. (shape of [Readout, Spokes])

        Returns:
            traj_stack: Trajectory of the k-space data in the format that NUFFT operator can use. (shape of [2, Readout*Spokes])
        """
        # task 2.3.3
        # TODO Your code here ...
        R, S = traj.shape

        # Required shape
        traj_nufft = traj.copy()
        traj_nufft_real = traj_nufft.real.flatten()  # [R*S]
        traj_nufft_im = traj_nufft.imag.flatten()  # [R*S]
        traj_stack = np.stack((traj_nufft_real, traj_nufft_im), axis=0)  #  [2, R*S]

        # Make the range of traj to [-PI ~ PI]
        traj_stack *= 2  # range [-1, 1]
        traj_stack *= self.PI  # range [-PI, PI]
        traj_stack = torch.from_numpy(traj_stack).to(torch.float32).to(self.device)

        return traj_stack

    def get_nufft_sens_maps(self, sens_maps: np.ndarray) -> torch.Tensor:
        """
        This method converts the sensitivity maps to the format that NUFFT operator can use.
        Don't forget to set the device to self.device.

        Args:
            sens_maps: Sensitivity maps of the k-space data. (shape of [Readout // 2, Readout // 2, Channels])

        Returns:
            sens_maps_nufft: Sensitivity maps of the k-space data in the format that NUFFT operator can use. (shape of [Batch(1), Channels, Readout // 2, Readout // 2])
        """
        # task 2.3.3
        # Your code here ...
        R_half, C = sens_maps.shape[0], sens_maps.shape[2]

        sens_maps_nufft = sens_maps.copy()
        sens_maps_nufft = sens_maps.transpose((2, 0, 1))  # [C, R//2, R//2]
        sens_maps_nufft = np.expand_dims(sens_maps_nufft, axis=0)  # [B(1), C, R//2, R//2]
        sens_maps_nufft = torch.from_numpy(sens_maps_nufft).to(torch.complex64).to(self.device)

        return sens_maps_nufft

    def nufft_recon(
        self,
        kdata: np.ndarray,
        traj: np.ndarray,
        sens_maps: np.ndarray,
        dc_weights: np.ndarray,
        **kwargs,
    ) -> np.ndarray:
        """
        This method reconstructs the image from the k-space data using the NUFFT operator.
        Apply the dc_weights to kdata.
        Reconstruction is done by the adjoint NUFFT operator with orthonormal normalization.

        Args:
            kdata: k-space data. (shape of [Readout, Spokes, Channels])
            traj: Trajectory of the k-space data. (shape of [Readout, Spokes])
            sens_maps: Sensitivity maps of the k-space data. (shape of [Readout // 2, Readout // 2, Channels])
            dc_weights: Density compensation weights. (shape of [Readout, Spokes])

        Returns:
            recon_NUFFT: Reconstructed image from the k-space data using the NUFFT operator. (shape of [Readout // 2, Readout // 2], dtype=float)
        """
        # PLEASE IGNORE HERE AND DO NOT MODIFY THIS PART.
        get_nufft_adj_ob = kwargs.get("get_nufft_adj_ob", self.get_nufft_adj_ob)
        get_nufft_traj = kwargs.get("get_nufft_traj", self.get_nufft_traj)
        get_nufft_sens_maps = kwargs.get("get_nufft_sens_maps", self.get_nufft_sens_maps)
        get_nufft_kdata = kwargs.get("get_nufft_kdata", self.get_nufft_kdata)

        # task 2.3.4
        # Your code here ...
        R = kdata.shape[0]
        im_size = (R // 2, R // 2)
        grid_size = (R, R)

        nufft_adj_ob: tkbn.KbNufftAdjoint = get_nufft_adj_ob(im_size, grid_size)

        nufft_kdata = get_nufft_kdata(kdata, dc_weights)
        nufft_traj = get_nufft_traj(traj)
        nufft_sm = get_nufft_sens_maps(sens_maps)

        # Reconstruction
        recon_NUFFT = nufft_adj_ob(nufft_kdata, nufft_traj, smaps=nufft_sm, norm="ortho")
        recon_NUFFT = recon_NUFFT.squeeze().cpu().numpy()

        return recon_NUFFT

    def calc_grad(
        self,
        nufft_ob: NUFFT_Forward_OP,
        nufft_adj_ob: NUFFT_Adjoint_OP,
        nufft_traj: torch.Tensor,
        nufft_sm: torch.Tensor,
        u: torch.Tensor,
        g: torch.Tensor,
    ) -> torch.Tensor:
        """
        This method calculates the gradient of the objective function for the NUFFT operator.
        Preserve energy by using the orthonormal normalization between transforms.

        Args:
            nufft_ob: NUFFT operator
            nufft_adj_ob: Adjoint NUFFT operator
            nufft_traj: Trajectory of the k-space data for NUFFT operator. (shape of [2, Readout*Spokes])
            nufft_sm: Sensitivity maps of the k-space data for NUFFT operator. (shape of [Batch(1), Channels, Readout // 2, Readout // 2])
            u: Image to be reconstructed. (shape of [Batch(1), Channels, Readout // 2, Readout // 2])
            g: k-space data. (shape of [Batch(1), Channels, Readout*Spokes])

        Returns:
            grad: Gradient of the objective function for the NUFFT operator. (shape of [Batch(1), Channels, Readout // 2, Readout // 2])
        """
        # task 2.4.1
        # Your code here ...
        B, C, R_half, _ = u.shape

        K_times_u = nufft_ob(u, nufft_traj, smaps=nufft_sm, norm="ortho")  # forward prediction K * u
        err = K_times_u - g
        K_T = nufft_adj_ob(err, nufft_traj, smaps=nufft_sm, norm="ortho")  # K^T * (K*u - g)
        grad = 2 * K_T

        return grad

    def nufft_gd_recon(
        self,
        gt: np.ndarray,
        kdata: np.ndarray,
        traj: np.ndarray,
        sens_maps: np.ndarray,
        iter: Optional[int] = 100,
        step_size: Optional[int] = 0.01,
        **kwargs,
    ) -> Tuple[list, list, list]:
        """
        This method reconstructs k-space data using gradient descent method with NUFFT operator

        Args:
            gt: Ground truth image to calculate RMSE. (shape of [Readout // 2, Readout // 2])
            kdata: k-space data. (shape of [Readout, Spokes, Channels])
            traj: Trajectory of the k-space data. (shape of [Readout, Spokes])
            sens_maps: Sensitivity maps of the k-space data. (shape of [Readout // 2, Readout // 2, Channels])
            iter: Number of iterations for the gradient descent method. Default: 100
            step_size: Step size for the gradient descent method. Default: 0.01

        Returns:
            recons_gd: Reconstructed images from the k-space data using the NUFFT operator with the gradient descent method. (List of absolute valued np.ndarray, shape of [Readout // 2, Readout // 2])
            nmse_gd: Normalized mean squared error of the reconstructed images at each iteration. (shape of [iter])
            grad_norms: L2 norm of the gradient at each iteration. (shape of [iter])
        """
        # PLEASE IGNORE HERE AND DO NOT MODIFY THIS PART.
        get_nufft_ob = kwargs.get("get_nufft_ob", self.get_nufft_ob)
        get_nufft_adj_ob = kwargs.get("get_nufft_adj_ob", self.get_nufft_adj_ob)
        get_nufft_traj = kwargs.get("get_nufft_traj", self.get_nufft_traj)
        get_nufft_sens_maps = kwargs.get("get_nufft_sens_maps", self.get_nufft_sens_maps)
        get_nufft_kdata = kwargs.get("get_nufft_kdata", self.get_nufft_kdata)
        calc_grad = kwargs.get("calc_grad", self.calc_grad)

        # task 2.4.2
        # Your code here ...

        R, S, C = kdata.shape
        im_size = (R // 2, R // 2)
        grid_size = (R, R)

        nufft_ob = get_nufft_ob(im_size, grid_size)
        nufft_adj_ob = get_nufft_adj_ob(im_size, grid_size)

        nufft_traj = get_nufft_traj(traj)
        nufft_sm = get_nufft_sens_maps(sens_maps)

        u = torch.zeros((1, 1, R // 2, R // 2), dtype=nufft_sm.dtype, device=self.device)   # [Batch(1), Channels, Readout // 2, Readout // 2]
        g = get_nufft_kdata(kdata)

        stepsize = 0.01

        nmse_gd = []
        grad_norms = []
        recons_gd = []
        with tqdm(total=iter, unit="iter", leave=True) as pbar:
            for ii in range(iter):
                grad = calc_grad(nufft_ob, nufft_adj_ob, nufft_traj, nufft_sm, u, g)
                u = u - stepsize * grad

                grad_norm = torch.norm(grad).cpu().numpy()
                abs_u = np.abs(u.squeeze().cpu().numpy())
                nmse_gd.append(utils.calc_nmse(np.abs(gt), abs_u))
                grad_norms.append(grad_norm)

                pbar.set_description(desc=f"Iteration {ii: 3d}")
                pbar.set_postfix({"L2 norm": f"{grad_norm: .5f}"})
                pbar.update()
                recons_gd.append(abs_u)

        return recons_gd, nmse_gd, grad_norms

    def nufft_cg(
        self,
        nufft_ob: NUFFT_Forward_OP,
        nufft_adj_ob: NUFFT_Adjoint_OP,
        nufft_kdata: torch.Tensor,
        nufft_traj: torch.Tensor,
        nufft_sm: torch.Tensor,
        im_size: tuple,
        iter: int,
        tol: float,
        gt: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, list, list]:
        """
        Conjugate Gradient method using NUFFT operator for non-Cartesian k-space data.
        Preserve energy by using the orthonormal normalization between transforms.

        Args:
            nufft_ob: NUFFT operator
            nufft_adj_ob: Adjoint NUFFT operator
            nufft_kdata: k-space data in the format that NUFFT operator can use. (shape of [Batch(1), Channels, Readout*Spokes])
            nufft_traj: Trajectory of the k-space data for NUFFT operator. (shape of [2, Readout*Spokes])
            nufft_sm: Sensitivity maps of the k-space data for NUFFT operator. (shape of [Batch(1), Channels, Readout // 2, Readout // 2])
            im_size: Size of image with length being the number of dimensions.
            iter: Number of iterations for the conjugate gradient method.
            tol: Tolerance for the residual norm to stop the iteration.
            gt: Ground truth image to calculate RMSE. (shape of [Readout // 2, Readout // 2])

        Returns:
            x_np: Reconstructed image from the k-space data using the NUFFT operator with the conjugate gradient method. (absolute valued np.ndarray, shape of [Readout // 2, Readout // 2])
            gifs: List of reconstructed images at each iteration. (List of absolute valued np.ndarray, shape of [Readout // 2, Readout // 2])
            nmse: Normalized mean squared error of the reconstructed images at each iteration. (shape of [iter])
        """
        # task 3.1
        # TODO Your code here ...
        dtype = nufft_sm.dtype
        x = torch.zeros((1, 1, *im_size), dtype=dtype, device=self.device)
        r = nufft_adj_ob(nufft_kdata, nufft_traj, smaps=nufft_sm, norm="ortho")
        p = r
        rt_r = utils.my_dot(r, r)  # r^t * r = squre norm of residual

        gifs, nmse = [], []
        with tqdm(total=iter, unit="iter", leave=True) as pbar:
            for ii in range(iter):
                Kp = nufft_ob(p, nufft_traj, smaps=nufft_sm, norm="ortho")
                Ap = nufft_adj_ob(Kp, nufft_traj, smaps=nufft_sm, norm="ortho")
                alpha = rt_r / utils.my_dot(p, Ap)
                x = x + alpha * p
                r = r - alpha * Ap
                rt_r_new = utils.my_dot(r, r)
                if torch.sqrt(rt_r_new) < tol:
                    break
                beta = rt_r_new / rt_r
                p = r + beta * p

                # update rt_r for the next iteration
                rt_r = rt_r_new

                pbar.set_description(desc=f"Iteration {ii: 3d}")
                pbar.set_postfix({"residual norm": np.sqrt(rt_r.cpu().numpy())})
                pbar.update()

                x_np = np.abs(x.squeeze().cpu().numpy())
                gifs.append(x_np)
                if gt is not None:
                    nmse.append(utils.calc_nmse(abs(gt), x_np))

        return x_np, gifs, nmse

    def cg_sense(
        self,
        kdata: np.ndarray,
        traj: np.ndarray,
        sens_maps: np.ndarray,
        gt: Optional[np.ndarray] = None,
        iter: Optional[int] = 50,
        tol: Optional[float] = 1e-6,
        title: Optional[str] = None,
        **kwargs,
    ) -> Tuple[np.ndarray, list]:
        """
        Reconstruct subsampled PMRI data using CG SENSE [1]
        uses M. Muckley's torchkbnufft: https://github.com/mmuckley/torchkbnufft

        Args:
            kdata: k-space data. (shape of [Readout, Spokes, Channels])
            traj: Trajectory of the k-space data. (shape of [Readout, Spokes])
            sens_maps: Sensitivity maps of the k-space data. (shape of [Readout // 2, Readout // 2, Channels])
            gt: Ground truth image to calculate RMSE. (shape of [Readout // 2, Readout // 2])
            iter: Number of iterations for the conjugate gradient method. Default: 50
            tol: Tolerance for the residual norm to stop the iteration. Default: 1e-6
            title: Title for the gif. Default: None

        Returns:
            x - Reconstructed image from the k-space data using the CG SENSE method. (absolute valued np.ndarray, shape of [Readout // 2, Readout // 2])
            nmse: Normalized mean squared error of the reconstructed images at each iteration. (shape of [iter])
        """
        # PLEASE IGNORE HERE AND DO NOT MODIFY THIS PART.
        get_nufft_ob = kwargs.get("get_nufft_ob", self.get_nufft_ob)
        get_nufft_adj_ob = kwargs.get("get_nufft_adj_ob", self.get_nufft_adj_ob)
        get_nufft_traj = kwargs.get("get_nufft_traj", self.get_nufft_traj)
        get_nufft_sens_maps = kwargs.get("get_nufft_sens_maps", self.get_nufft_sens_maps)
        get_nufft_kdata = kwargs.get("get_nufft_kdata", self.get_nufft_kdata)
        nufft_cg = kwargs.get("nufft_cg", self.nufft_cg)

        N_ro, *_ = kdata.shape
        im_size = (N_ro // 2, N_ro // 2)
        grid_size = (N_ro, N_ro)

        nufft_ob = get_nufft_ob(im_size, grid_size)
        nufft_adj_ob = get_nufft_adj_ob(im_size, grid_size)

        nufft_traj = get_nufft_traj(traj)
        nufft_sm = get_nufft_sens_maps(sens_maps)
        nufft_kdata = get_nufft_kdata(kdata)

        x, gifs, nmse = nufft_cg(
            nufft_ob=nufft_ob,
            nufft_adj_ob=nufft_adj_ob,
            nufft_kdata=nufft_kdata,
            nufft_traj=nufft_traj,
            nufft_sm=nufft_sm,
            im_size=im_size,
            iter=iter,
            tol=tol,
            gt=gt,
        )

        if title:
            utils.create_gif(gifs, title)

        return x, nmse


if __name__ == "__main__":
    # %% Load modules
    # This import is necessary to run the code cell-by-cell
    from lab07 import *

    save_plots = False
    # %% 2.1 Load data
    op = Lab07_op()
    kdata, sens_maps, traj, dc_weights, gt = op.load_data()

    # 2.2 plot kdata, sampling trajectory, ground truth
    utils.imshow(
        [kdata, traj, gt],
        titles=["kdata", "sampling trajectory", "ground truth"],
        filename="task_2-2_input.png" if save_plots else None
    )

    # %% 2.3 NUFFT reconstruction
    recon_NUFFT = op.nufft_recon(kdata, traj, sens_maps, dc_weights)

    # plot fully sampled ground truth and the single NUFFT reconstruction
    utils.imshow(
        [recon_NUFFT], titles=["Single NUFFT reconstruction"],
        filename="task_2-3_recon_NUFFT.png" if save_plots else None
    )

    # %% 2.4 Gradient descent NUFFT reconstruction
    iters = 100
    stepsize = 1e-2

    recons_gd, nmse_gd, grad_norm = op.nufft_gd_recon(gt, kdata, traj, sens_maps, iter=300)
    utils.imshow(
        [recons_gd[-1]], titles=["Gradient descent nufft reconstruction"],
        filename="task_2-4_gd_recon.png" if save_plots else None
    )

    # %% 2.5 Plot reconstructions
    # 2.5.1 plot fully sampled ground truth, single NUFFT reconstruction, gradient descent NUFFT reconstruction


    # 2.5.2 plot difference images of single NUFFT reconstruction and gradient descent NUFFT reconstruction to ground truth
    recon_imgs = [recon_NUFFT, recons_gd[-1]]
    recon_imgs = [utils.normalization(i) for i in recon_imgs]
    gt_norm = utils.normalization(gt)

    utils.imshow(
        [gt_norm - i for i in recon_imgs],
        titles=["NUFFT", "Gradient Descent"],
        suptitle="Error images",
        filename="task_2-5-2_error_images.png" if save_plots else None
    )

    # 2.5.3 plot RMSE and L2 norm over iterations
    f, a = plt.subplots(1, 2, figsize=(10, 5))
    for i, (d, title) in enumerate(zip([nmse_gd, grad_norm], ["RMSE", "L2 Norm"])):
        a[i].plot(d)
        a[i].set_title(title)
        a[i].set_xlabel("Iterations")
        a[i].set_ylabel(title)
    plt.show()

    # 2.5.4 play around with hyperparameters
    iters = None
    stepsize = None

    recon_gd = None

    # 2.5.6 plot NMSE over iterations for different settings


    # %% 3.1 CG-SENSE
    recon_cg, nmse_cg = op.cg_sense(kdata, traj, sens_maps, gt=gt)

    # 3.2 compare the convergence bahavior of CG and GD using NMSE

    # 3.3 plot fully sampled ground truth, single NUFFT reconstruction, GD and CG reconstructions

    # 3.4 plot difference images of above reconstructions to the ground truth

    # %% 3.5 CG-SENSE reconstruction with noise input
    maxit = 500

    # generate noise in k-space
    knoise = None

    noise_cg, _ = None, None

    # compare to the reconstruction with only one iteration
    maxit = 1
    noise_recon, _ = None, None

    # compare these two noise reconstructions



