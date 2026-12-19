#!/usr/bin/env python
import os
from itertools import cycle

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from DeepONet import DeepONet, OpData, scalarFNO
from MatDataset import MatDataset
from BayesianProblem import BayesianProblem
from NonlinearPoisson import NonlinearPoisson
from util import error_logging_decorator


class NonlinearPoissonOperatorLearning(NonlinearPoisson):
    """Operator-learning version of the nonlinear Poisson problem.

    `fno-init` / `deeponet-init`:
      pretrain a neural operator on synthetic pairs (k, u(x; k)).

    `fno-inv` / `fno-hmc`:
      restore the pretrained operator, freeze its weights, and optimize/sample
      only the PDE parameter `k`.
    """

    def __init__(self, **kwargs):
        self.arch = None
        self.method = None
        super().__init__(**kwargs)

        self.loss_dict['data'] = self.get_data_loss
        self.loss_dict['tdata'] = self.get_test_loss
        self.loss_dict['post_data'] = self.nll_data_inverse

    def config_traintype(self, traintype):
        arch, method = traintype.split('-')
        assert arch in {'fno', 'deeponet'}, 'invalid operator architecture'
        assert method in {'init', 'inv', 'hmc', 'mala', 'sgld', 'psgld', 'map'}, 'invalid traintype'

        self.arch = arch
        self.method = method
        self.is_sampling = 'hmc' in traintype or 'mala' in traintype

        # A restored operator is frozen during inverse optimization / sampling,
        # so there is no lower-level retraining loop.
        self.use_exact_sol = method != 'init'

    def setup_dataset(self, ds_opts, noise_opts=None, device='cuda'):
        if self.method == 'init':
            self.setup_pretrain_dataset(ds_opts, noise_opts=noise_opts, device=device)
            self.validate = self.validate_pretrain
        else:
            self.setup_inverse_dataset(ds_opts, noise_opts=noise_opts, device=device)

    def setup_pretrain_dataset(self, ds_opts, noise_opts=None, device='cuda'):
        self.dataset.to_torch()
        self.dataset.to_device(device)

        X = self.dataset['x'].reshape(-1, 1)
        k = self.dataset['kgrid'].reshape(-1)
        U = self.dataset['ugrid']

        kr = self.opts.get('k_range')
        if kr is not None and len(kr) >= 2:
            lo = kr[0]
            hi = kr[1]
            mask = (k >= lo) & (k <= hi)
            k = k[mask]
            U = U[mask]
        
            print(f"restricted k range from {lo} to {hi}. number of training examples: {len(k)}")


        P = k.reshape(-1, 1)
        self.OpData = OpData(X, P, U)

        n_total = min(len(self.OpData), ds_opts['N_example'])
        total_indices = torch.randperm(len(self.OpData), device=P.device)[:n_total]
        train_size = int(ds_opts['split'] * n_total)
        test_size = n_total - train_size
        train_indices = total_indices[:train_size]
        test_indices = total_indices[train_size:]

        self.train_dataset = OpData(self.OpData.X, self.OpData.P[train_indices], self.OpData.U[train_indices])
        self.test_dataset = OpData(self.OpData.X, self.OpData.P[test_indices], self.OpData.U[test_indices])
        print(f"Training size: {len(self.train_dataset)}, Testing size: {test_size}")

        self.train_loader = cycle(DataLoader(self.train_dataset, batch_size=ds_opts['batch_size'], shuffle=True))

    def setup_inverse_dataset(self, ds_opts, noise_opts=None, device='cuda'):
        super().setup_dataset(ds_opts, noise_opts=noise_opts, device=device)

    def setup_network(self, **kwargs):
        if self.arch == 'fno':
            opnet = scalarFNO(
                param_dim=1,
                X_dim=self.input_dim,
                output_dim=self.output_dim,
                n_modes=kwargs['n_modes'],
                hidden_channels=kwargs['hidden_channels'],
                lambda_transform=lambda x, u: self.lambda_transform(x, u, None),
            )
        elif self.arch == 'deeponet':
            opnet = DeepONet(
                param_dim=1,
                X_dim=self.input_dim,
                output_dim=self.output_dim,
                width=kwargs['width'],
                branch_depth=kwargs['branch_depth'],
                trunk_depth=kwargs['trunk_depth'],
                lambda_transform=lambda x, u: self.lambda_transform(x, u, None),
            )
        else:
            raise ValueError('Invalid operator architecture')

        k0 = self.init_param['k'].reshape(1, 1).to(dtype=torch.float32)
        opnet.pde_params_list = ['k']
        opnet.pde_params_dict = torch.nn.ParameterDict({
            'k': torch.nn.Parameter(k0.clone())
        })
        opnet.all_params_dict = opnet.pde_params_dict
        opnet.trainable_param = ['k']
        opnet.param_pde = list(opnet.pde_params_dict.values())
        opnet.param_pde_trainable = list(opnet.pde_params_dict.values())
        opnet.param_all = list(opnet.pde_params_dict.values())
        opnet.param_net = []
        opnet.with_param = False
        opnet.rank = 0

        if self.method == 'init':
            opnet.param_net = [
                param for name, param in opnet.named_parameters()
                if not name.startswith('pde_params_dict.')
            ]
        else:
            for param in opnet.parameters():
                param.requires_grad = False
            for param in opnet.pde_params_dict.values():
                param.requires_grad = True

        return opnet

    def get_data_loss(self, net):
        P, U = next(self.train_loader)
        U_pred = net(P, self.train_dataset.X)
        return torch.nn.functional.mse_loss(U_pred, U)

    def get_test_loss(self, net):
        U_pred = net(self.test_dataset.P, self.test_dataset.X)
        return torch.nn.functional.mse_loss(U_pred, self.test_dataset.U)

    def get_data_loss_inverse(self, net):
        u_pred = net(net.pde_params_dict, self.dataset['X_dat_train']).reshape(-1, 1)
        return torch.nn.functional.mse_loss(u_pred.flatten(), self.dataset['u_dat_train'].flatten())

    def nll_data_inverse(self, net):
        u_pred = net(net.pde_params_dict, self.dataset['X_dat_train']).reshape(-1, 1)
        err = u_pred - self.dataset['u_dat_train']
        return 0.5 * torch.sum(err ** 2)

    def predict_solution(self, net, X):
        return net(net.pde_params_dict, X).reshape(-1, 1)

    @torch.no_grad()
    def validate_pretrain(self, net):
        return {'tdata': self.get_test_loss(net).item()}

    @torch.no_grad()
    def update_estimator(self, net):
        for pname in net.trainable_param:
            if isinstance(net.all_params_dict[pname], torch.nn.Parameter):
                self.hist[pname].append(net.all_params_dict[pname].item())
                self.estimator.update(net.all_params_dict[pname], pname)
            elif isinstance(net.all_params_dict[pname], torch.nn.Module):
                fpred = net.all_params_dict[pname](self.dataset['X_dat_test'])
                self.estimator.update(fpred, f'{pname}_pred')
            else:
                raise ValueError(f'unknown type of parameter {pname}')

        if 'X_dat_test' in self.dataset:
            self.estimator.update(self.predict_solution(net, self.dataset['X_dat_test']), 'u_pred')

    @torch.no_grad()
    def collect_solution(self, net):
        if 'u' not in self.u_samples:
            self.u_samples['u'] = []
            for pname in net.trainable_param:
                self.u_samples[pname] = []

        if 'X_dat_test' in self.dataset:
            self.u_samples['u'].append(self.predict_solution(net, self.dataset['X_dat_test']).squeeze().cpu().numpy())

        for pname in net.trainable_param:
            if isinstance(net.pde_params_dict[pname], torch.nn.Parameter):
                self.u_samples[pname].append(net.pde_params_dict[pname].item())
            elif isinstance(net.pde_params_dict[pname], torch.nn.Module):
                self.u_samples[pname].append(net.pde_params_dict[pname](self.dataset['X_dat_test']).squeeze().cpu().numpy())
            else:
                raise ValueError(f'unknown type of parameter {pname}')

    @torch.no_grad()
    def collect_solution_MAP(self, net):
        if 'X_dat_test' in self.dataset:
            self.MAP_sample['u'] = self.predict_solution(net, self.dataset['X_dat_test']).squeeze().cpu().numpy()

        for pname in net.trainable_param:
            if isinstance(net.all_params_dict[pname], torch.nn.Parameter):
                self.MAP_sample[pname] = net.all_params_dict[pname].item()
            elif isinstance(net.all_params_dict[pname], torch.nn.Module):
                self.MAP_sample[pname] = net.all_params_dict[pname](self.dataset['X_dat_test']).squeeze().cpu().numpy()
            else:
                raise ValueError(f'unknown type of parameter {pname}')

    def make_prediction(self, net):
        if self.method == 'init':
            self.make_prediction_pretrain(net)
        else:
            self.make_prediction_inverse(net)

    @torch.no_grad()
    def make_prediction_pretrain(self, net):
        P = self.OpData.P
        U_pred = net(P, self.OpData.X)
        mse = torch.mean((U_pred - self.OpData.U) ** 2, dim=1)

        vis_idx = torch.linspace(0, P.shape[0] - 1, min(5, P.shape[0]), dtype=torch.long, device=P.device)
        self.dataset['vis_idx'] = vis_idx
        self.dataset['pretrain_mse'] = mse
        self.dataset['U_pred_vis'] = U_pred[vis_idx]
        self.dataset['U_true_vis'] = self.OpData.U[vis_idx]
        self.dataset['k_vis'] = P[vis_idx]

    @torch.no_grad()
    def make_prediction_inverse(self, net):
        if self.hist:
            for pname in net.trainable_param:
                self.dataset[f'sample_{pname}'] = self.hist[pname]

        self.dataset['u_pred_mean'] = self.estimator.get_mean('u_pred')
        self.dataset['u_pred_var'] = self.estimator.get_population_variance('u_pred')
        self.dataset['upred_dat_test'] = self.predict_solution(net, self.dataset['X_dat_test'])
        self.dataset['upred_res_test'] = self.predict_solution(net, self.dataset['X_res_test'])

        BayesianProblem.save_collected_solution(self, net)

    def visualize(self, savedir=None):
        self.dataset.to_np()
        if self.method == 'init':
            self.visualize_pretrain(savedir=savedir)
        else:
            super().visualize(savedir=savedir)

    @error_logging_decorator
    def visualize_pretrain(self, savedir=None):
        x = self.dataset['x'].reshape(-1)
        fig, ax = plt.subplots()

        for i, idx in enumerate(self.dataset['vis_idx']):
            kval = float(self.dataset['k_vis'][i].reshape(-1)[0])
            ax.plot(x, self.dataset['U_true_vis'][i], linestyle='--', label=f'gt k={kval:.3f}')
            ax.plot(x, self.dataset['U_pred_vis'][i], label=f'pred k={kval:.3f}')

        ax.set_xlabel('x')
        ax.set_ylabel('u')
        ax.legend(loc='best', ncol=2)
        ax.grid(True)

        if savedir is not None:
            path = os.path.join(savedir, 'fig_pretrain_samples.png')
            fig.savefig(path, dpi=300, bbox_inches='tight')
            print(f'fig saved to {path}')

