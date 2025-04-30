import os
import platform

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
from scipy.special import comb
from torch import Tensor

from operators.utils import csr_sparse_dense_matmul


class GraphOp:
    def __init__(self, prop_steps):
        self.prop_steps = prop_steps
        self.adj = None

    def construct_adj(self, adj):
        raise NotImplementedError

    def propagate(self, adj, feature):
        self.adj = self.construct_adj(adj)

        if not isinstance(adj, sp.csr_matrix):
            raise TypeError("The adjacency matrix must be a scipy csr sparse matrix!")
        elif not isinstance(feature, np.ndarray):
            if isinstance(feature, Tensor):
                feature = feature.numpy()
            else:
                raise TypeError("The feature matrix must be a numpy.ndarray!")
        elif self.adj.shape[1] != feature.shape[0]:
            raise ValueError("Dimension mismatch detected for the adjacency and the feature matrix!")

        prop_feat_list = [feature]
        for _ in range(self.prop_steps):
            feat_temp = ada_platform_one_step_propagation(self.adj, prop_feat_list[-1])
            prop_feat_list.append(feat_temp)
        return [torch.FloatTensor(feat) for feat in prop_feat_list]


class PolyGraphOp:
    def __init__(self, conv):
        self.conv = conv
        self.adj = None
        self.conv_fn = None

    def construct_adj(self, adj):
        raise NotImplementedError

    def propagate(self, adj, feature):
        pass

    def init_conv_func(self):
        if self.conv == "power":
            self.conv_fn = self.PowerConv

        if self.conv == "legend":
            self.conv_fn = self.LegendreConv

        if self.conv == "cheby":
            self.conv_fn = self.ChebyshevConv

        if self.conv == "bern":
            self.conv_fn = self.BernsteinConv

        if self.conv == "jacobi":
            self.conv_fn = self.JacobiConv

    '''
    conv_fns to build the polynomial filter.
    Args:
        L (int): the order of polynomial basis.
        xs (List[Tensor]): the node embeddings filtered by the previous bases.
        adj (SparseTensor): adjacency matrix
        alphas (List[Float]): List of polynomial coeffcient.
    '''
    def PowerConv(self, L, xs, adj, alphas):
        if L == 0: return xs[0]
        return alphas[L] * (adj @ xs[-1])

    def LegendreConv(self, L, xs, adj, alphas):
        if L == 0: return xs[0]
        nx = (alphas[L - 1] * (2 - 1 / L)) * (adj @ xs[-1])
        if L > 1:
            nx -= (alphas[L - 1] * alphas[L - 2] * (1 - 1 / L)) * xs[-2]
        return nx

    def ChebyshevConv(self, L, xs, adj, alphas):
        if L == 0: return xs[0]
        nx = (2 * alphas[L - 1]) * (adj @ xs[-1])
        if L > 1:
            nx -= (alphas[L - 1] * alphas[L - 2]) * xs[-2]
        return nx

    def BernsteinConv(self, L, x, adj1, adj2, alphas):
        if L == 0: return x
        tmp = []
        tmp.append(x)
        for i in range(L):
            x = adj2 @ x
            tmp.append(x)

        out = (comb(L, 0) / (2**L)) * alphas[0] * tmp[L]

        for i in range(L):
            x = tmp[L - i - 1]
            x = adj1 @ x
            for _ in range(i):
                x = adj1 @ x  
            out= out + (comb(L, i + 1) / (2**L)) * alphas[i+1] * x

        return out
    
    def JacobiConv(self, L, xs, adj, alphas, a=1.0, b=1.0, l=-1.0, r=1.0):
        if L == 0: return xs[0]
        if L == 1:
            coef1 = (a - b) / 2 - (a + b + 2) / 2 * (l + r) / (r - l)
            coef1 *= alphas[0]
            coef2 = (a + b + 2) / (r - l)
            coef2 *= alphas[0]
            return coef1 * xs[-1] + coef2 * (adj @ xs[-1])
        coef_l = 2 * L * (L + a + b) * (2 * L - 2 + a + b)
        coef_lm1_1 = (2 * L + a + b - 1) * (2 * L + a + b) * (2 * L + a + b - 2)
        coef_lm1_2 = (2 * L + a + b - 1) * (a**2 - b**2)
        coef_lm2 = 2 * (L - 1 + a) * (L - 1 + b) * (2 * L + a + b)
        tmp1 = alphas[L - 1] * (coef_lm1_1 / coef_l)
        tmp2 = alphas[L - 1] * (coef_lm1_2 / coef_l)
        tmp3 = alphas[L - 1] * alphas[L - 2] * (coef_lm2 / coef_l)
        tmp1_2 = tmp1 * (2 / (r - l))
        tmp2_2 = tmp1 * ((r + l) / (r - l)) + tmp2
        nx = tmp1_2 * (adj @ xs[-1]) - tmp2_2 * xs[-1]
        nx -= tmp3 * xs[-2]
        return nx


class MessageOp(nn.Module):
    def __init__(self, start=None, end=None):
        super(MessageOp, self).__init__()
        self.aggr_type = None
        self.start, self.end = start, end

    def aggr_type(self):
        return self.aggr_type

    def combine(self, feat_list):
        return NotImplementedError

    def aggregate(self, feat_list):
        if not isinstance(feat_list, list):
            return TypeError("The input must be a list consists of feature matrices!")
        for feat in feat_list:
            if not isinstance(feat, Tensor):
                raise TypeError("The feature matrices must be tensors!")

        return self.combine(feat_list)
    

class ProximityPprApproxGraphOp:
    def __init__(self, prop_steps):
        self.prop_steps = prop_steps
        self.one_adj = None
        self.two_adj = None

    def construct_adj(self, adj):
        raise NotImplementedError

    def propagate(self, adj, feature):
        self.one_adj, self.two_adj = self.construct_adj(adj)
        one_prop_feat_list = []
        two_prop_feat_list = []

        if not isinstance(adj, sp.csr_matrix):
            raise TypeError("The adjacency matrix must be a scipy csr sparse matrix!")
        elif not isinstance(feature, np.ndarray):
            if isinstance(feature, Tensor):
                feature = feature.numpy()
            else:
                raise TypeError("The feature matrix must be a numpy.ndarray!")
        elif self.one_adj.shape[1] != feature.shape[0] or self.two_adj.shape[1] != feature.shape[0]:
            raise ValueError("Dimension mismatch detected for the adjacency and the feature matrix!")

        one_prop_feat_list = [feature]
        two_prop_feat_list = [feature]

        for _ in range(self.prop_steps):
            one_feat_temp = ada_platform_one_step_propagation(self.one_adj, one_prop_feat_list[-1])
            two_feat_temp = ada_platform_one_step_propagation(self.two_adj, two_prop_feat_list[-1])
            one_prop_feat_list.append(one_feat_temp)
            two_prop_feat_list.append(two_feat_temp)

        return [torch.FloatTensor(feat) for feat in one_prop_feat_list], \
            [torch.FloatTensor(feat) for feat in two_prop_feat_list]


class ProximityPprApproxMessageOp(nn.Module):
    def __init__(self, start=None, end=None):
        super(ProximityPprApproxMessageOp, self).__init__()
        self.aggr_type = None
        self.start, self.end = start, end

    def aggr_type(self):
        return self.aggr_type

    def combine(self, one_feat_list, two_feat_list):
        return NotImplementedError

    def aggregate(self, one_feat_list, two_feat_list):
        if not isinstance(one_feat_list, list) or not isinstance(two_feat_list, list):
            return TypeError("The input must be a list consists of feature matrices!")
        for feat in one_feat_list:
            if not isinstance(feat, Tensor):
                raise TypeError("The one order feature matrices must be tensors!")
        for feat in two_feat_list:
            if not isinstance(feat, Tensor):
                raise TypeError("The two order feature matrices must be tensors!")
            
        return self.combine(one_feat_list, two_feat_list)


class identifyMessageOp(nn.Module):
    def __init__(self, start=None, end=None):
        super(identifyMessageOp, self).__init__()
        self.aggr_type = None

    def aggr_type(self):
        return self.aggr_type

    def combine(self, un_feat_list, in_feat_list, out_feat_list):
        return NotImplementedError

    def aggregate(self, feat_list):
        if not isinstance(feat_list, list):
            return TypeError("The input must be a list consists of feature matrices!")
        for feat in feat_list:
            if not isinstance(feat, Tensor):
                raise TypeError("The un direction feature matrices must be tensors!")
            
        return self.combine(feat_list)


class ComplexGraphOp:
    def __init__(self, model_name, data_name, prop_steps, r=None, q=None):
        self.data_name = data_name
        self.model_name = model_name
        self.prop_steps = prop_steps
        self.r = r 
        self.q = q
        self.real_adj = None
        self.imag_adj = None

    def construct_adj(self, adj):
        raise NotImplementedError

    def propagate(self, adj, feature):
        if not os.path.exists(f"./data_preprocess/{self.model_name}"):
            os.makedirs(f"./data_preprocess/{self.model_name}")
        real_saved = f'./data_preprocess/{self.model_name}/{self.data_name}_realfeat_{self.r}_{self.q}_{self.prop_steps}.pt'
        imag_saved = f'./data_preprocess/{self.model_name}/{self.data_name}_imagfeat_{self.r}_{self.q}_{self.prop_steps}.pt'

        try:
            propagate_real_feature, propagate_imag_feature = torch.load(real_saved), torch.load(imag_saved)

        except:
            self.real_adj, self.imag_adj = self.construct_adj(adj)

            if not isinstance(adj, sp.csr_matrix):
                raise TypeError("The adjacency matrix must be a scipy csr sparse matrix!")
            elif not isinstance(feature, np.ndarray):
                if isinstance(feature, Tensor):
                    feature = feature.numpy()
                else:
                    raise TypeError("The feature matrix must be a numpy.ndarray!")
            elif self.real_adj.shape[1] != feature.shape[0] or self.imag_adj.shape[1] != feature.shape[0]:
                raise ValueError("Dimension mismatch detected for the adjacency and the feature matrix!")

            real_prop_feat_list = [feature]
            imag_prop_feat_list = [feature]

            for steps in range(self.prop_steps):
                if steps == 0:
                    real_real_feat = ada_platform_one_step_propagation(self.real_adj, real_prop_feat_list[-1])
                    real_imag_feat = ada_platform_one_step_propagation(self.real_adj, imag_prop_feat_list[-1])
                    imag_real_feat = ada_platform_one_step_propagation(self.imag_adj, real_prop_feat_list[-1])
                    imag_imag_feat = ada_platform_one_step_propagation(self.imag_adj, imag_prop_feat_list[-1])

                    real_feat = real_real_feat + imag_real_feat
                    imag_feat = real_imag_feat + imag_imag_feat

                    real_prop_feat_list.append(real_feat)
                    imag_prop_feat_list.append(imag_feat)

                else:
                    real_real_feat = ada_platform_one_step_propagation(self.real_adj, real_prop_feat_list[-1])
                    real_imag_feat = ada_platform_one_step_propagation(self.real_adj, imag_prop_feat_list[-1])
                    real_real_feat = ada_platform_one_step_propagation(self.imag_adj, real_prop_feat_list[-1])
                    imag_imag_feat = ada_platform_one_step_propagation(self.imag_adj, imag_prop_feat_list[-1])

                    real_feat = real_real_feat - imag_imag_feat
                    imag_feat = real_imag_feat + real_real_feat

                    real_prop_feat_list.append(real_feat)
                    imag_prop_feat_list.append(imag_feat)
            
            propagate_real_feature = [torch.FloatTensor(feat) for feat in real_prop_feat_list]
            propagate_imag_feature = [torch.FloatTensor(feat) for feat in imag_prop_feat_list]
            torch.save(propagate_real_feature, real_saved)
            torch.save(propagate_imag_feature, imag_saved)
            
        return propagate_real_feature, propagate_imag_feature


class ComplexMessageOp(nn.Module):
    def __init__(self, start=None, end=None):
        super(ComplexMessageOp, self).__init__()
        self.aggr_type = None
        self.start, self.end = start, end

    def aggr_type(self):
        return self.aggr_type

    def combine(self, real_feat_list, imag_feat_list):
        return NotImplementedError

    def aggregate(self, real_feat_list, imag_feat_list):
        if not isinstance(real_feat_list, list) or not isinstance(imag_feat_list, list):
            return TypeError("The input must be a list consists of feature matrices!")
        for feat in real_feat_list:
            if not isinstance(feat, Tensor):
                raise TypeError("The real feature matrices must be tensors!")
        for feat in imag_feat_list:
            if not isinstance(feat, Tensor):
                raise TypeError("The imag feature matrices must be tensors!")
            
        return self.combine(real_feat_list, imag_feat_list)


class LinearRankComplexGraphOp:
    def __init__(self, filter_order, q):
        self.filter_order = filter_order
        self.q = q
        self.adj = None

    def construct_adj(self, adj):
        raise NotImplementedError

    def propagate(self, adj, feature):
        if not isinstance(adj, sp.csr_matrix):
            raise TypeError("The adjacency matrix must be a scipy csr sparse matrix!")
        elif not isinstance(feature, np.ndarray):
            if isinstance(feature, Tensor):
                feature = feature.numpy()
            else:
                raise TypeError("The feature matrix must be a numpy.ndarray!")
            
        self.real_adj, self.imag_adj = self.construct_adj(adj)
        if self.real_adj.shape[1] != feature.shape[0] or self.imag_adj.shape[1] != feature.shape[0]:
            raise ValueError("Dimension mismatch detected for the adjacency and the feature matrix!")

        if self.q != 0 and self.q != 0.25:
            # LinearRank
            if self.filter_order == 1:
                real_feat = feature
            else:
                tmp = 2 / (self.filter_order + 1) * feature
                real_feat = tmp # 0-th term
                for k in range(self.filter_order-1):
                    # (k+1)-th term
                    tmp = (self.filter_order - k - 1) / (self.filter_order - k) * ada_platform_one_step_propagation(self.real_adj, tmp)
                    real_feat = real_feat + tmp

            if self.filter_order == 1:
                imag_feat = feature
            else:
                tmp = 2 / (self.filter_order + 1) * feature
                imag_feat = tmp # 0-th term
                for k in range(self.filter_order-1):
                    # (k+1)-th term
                    tmp = (self.filter_order - k - 1) / (self.filter_order - k) * ada_platform_one_step_propagation(self.imag_adj, tmp)
                    imag_feat = imag_feat + tmp
            
            real_feat, imag_feat = torch.FloatTensor(real_feat), torch.FloatTensor(imag_feat)
            feature = real_feat + 1j * imag_feat
        else:
            if self.filter_order == 1:
                feature = feature
            else:
                tmp = 2 / (self.filter_order + 1) * feature
                feature = tmp # 0-th term
                for k in range(self.filter_order-1):
                    # (k+1)-th term
                    tmp = (self.filter_order - k - 1) / (self.filter_order - k) * ada_platform_one_step_propagation(self.real_adj, tmp)
                    feature = feature + tmp
            feature = torch.FloatTensor(feature)
        return feature
    

class DichotomyGraphOp:
    def __init__(self, prop_steps):
        self.prop_steps = prop_steps
        self.un_adj = None
        self.in_adj = None
        self.out_adj = None

    def construct_adj(self, adj):
        raise NotImplementedError

    def propagate(self, adj, feature):
        self.un_adj, self.in_adj, self.out_adj = self.construct_adj(adj)
        un_prop_feat_list = []
        in_prop_feat_list = []
        out_prop_feat_list = []

        if not isinstance(adj, sp.csr_matrix):
            raise TypeError("The adjacency matrix must be a scipy csr sparse matrix!")
        elif not isinstance(feature, np.ndarray):
            if isinstance(feature, Tensor):
                feature = feature.numpy()
            else:
                raise TypeError("The feature matrix must be a numpy.ndarray!")
        elif self.un_adj.shape[1] != feature.shape[0] or self.in_adj.shape[1] != feature.shape[0] or self.out_adj.shape[1] != feature.shape[0]:
            raise ValueError("Dimension mismatch detected for the adjacency and the feature matrix!")

        un_prop_feat_list = [feature]
        in_prop_feat_list = [feature]
        out_prop_feat_list = [feature]

        for _ in range(self.prop_steps):
            un_feat_temp = ada_platform_one_step_propagation(self.un_adj, un_prop_feat_list[-1])
            in_feat_temp = ada_platform_one_step_propagation(self.in_adj, in_prop_feat_list[-1])
            out_feat_temp = ada_platform_one_step_propagation(self.out_adj, out_prop_feat_list[-1])
            un_prop_feat_list.append(un_feat_temp)
            in_prop_feat_list.append(in_feat_temp)
            out_prop_feat_list.append(out_feat_temp)

        return [torch.FloatTensor(feat) for feat in un_prop_feat_list], \
            [torch.FloatTensor(feat) for feat in in_prop_feat_list], \
                [torch.FloatTensor(feat) for feat in out_prop_feat_list]


class DichotomyMessageOp(nn.Module):
    def __init__(self, start=None, end=None):
        super(DichotomyMessageOp, self).__init__()
        self.aggr_type = None

    def aggr_type(self):
        return self.aggr_type

    def combine(self, un_feat_list, in_feat_list, out_feat_list):
        return NotImplementedError

    def aggregate(self, un_feat_list, in_feat_list, out_feat_list):
        if not isinstance(un_feat_list, list) or not isinstance(in_feat_list, list) or not isinstance(out_feat_list, list):
            return TypeError("The input must be a list consists of feature matrices!")
        for feat in un_feat_list:
            if not isinstance(feat, Tensor):
                raise TypeError("The un direction feature matrices must be tensors!")
        for feat in in_feat_list:
            if not isinstance(feat, Tensor):
                raise TypeError("The in direction feature matrices must be tensors!")
        for feat in out_feat_list:
            if not isinstance(feat, Tensor):
                raise TypeError("The out direction feature matrices must be tensors!")
            
        return self.combine(un_feat_list, in_feat_list, out_feat_list)


class MixPathGraphOp:
    def __init__(self):
        self.adj = None
        self.adj_t = None

    def construct_adj(self, adj):
        raise NotImplementedError

    def propagate(self, adj, feature):
        self.adj, self.adj_t = self.construct_adj(adj)
        feat_list = []

        if not isinstance(adj, sp.csr_matrix):
            raise TypeError("The adjacency matrix must be a scipy csr sparse matrix!")
        elif not isinstance(feature, np.ndarray):
            if isinstance(feature, Tensor):
                feature = feature.numpy()
            else:
                raise TypeError("The feature matrix must be a numpy.ndarray!")
        elif self.un_adj.shape[1] != feature.shape[0] or self.in_adj.shape[1] != feature.shape[0] or self.out_adj.shape[1] != feature.shape[0]:
            raise ValueError("Dimension mismatch detected for the adjacency and the feature matrix!")

        feat_list = [feature]

        return [torch.FloatTensor(feat) for feat in feat_list]


class MixPathMessageOp(nn.Module):
    def __init__(self, start=None, end=None):
        super(MixPathMessageOp, self).__init__()
        self.aggr_type = None
        self.start, self.end = start, end

    def aggr_type(self):
        return self.aggr_type

    def combine(self, feat_list):
        return NotImplementedError

    def aggregate(self, feat_list):
        if not isinstance(feat_list, list):
            return TypeError("The input must be a list consists of feature matrices!")
        for feat in feat_list:
            if not isinstance(feat, Tensor):
                raise TypeError("The un direction feature matrices must be tensors!")
            
        return self.combine(feat_list)


class A2DUGGraphOp:
    def __init__(self, prop_steps, r):
        self.prop_steps = prop_steps
        self.r = r
        self.un_norm = None
        self.a_norm = None
        self.at_norm = None

    def construct_adj(self, adj):
        raise NotImplementedError

    def propagate(self, adj, feature):
        self.un_norm, self.a_norm, self.at_norm = self.construct_adj(adj)

        degrees = np.array(self.un_norm.sum(1))
        r_inv_sqrt_left = np.power(degrees, self.r - 1).flatten()
        r_inv_sqrt_left[np.isinf(r_inv_sqrt_left)] = 0.
        r_mat_inv_sqrt_left = sp.diags(r_inv_sqrt_left)
        r_inv_sqrt_right = np.power(degrees, -self.r).flatten()
        r_inv_sqrt_right[np.isinf(r_inv_sqrt_right)] = 0.
        r_mat_inv_sqrt_right = sp.diags(r_inv_sqrt_right)
        un_norm = r_mat_inv_sqrt_left @ self.un_norm @ r_mat_inv_sqrt_right

        un_loop_norm = self.un_norm+sp.eye(self.un_norm.shape[0])
        degrees_loop = np.array(un_loop_norm.sum(1))
        r_inv_sqrt_left = np.power(degrees_loop, self.r - 1).flatten()
        r_inv_sqrt_left[np.isinf(r_inv_sqrt_left)] = 0.
        r_mat_inv_sqrt_left = sp.diags(r_inv_sqrt_left)
        r_inv_sqrt_right = np.power(degrees_loop, -self.r).flatten()
        r_inv_sqrt_right[np.isinf(r_inv_sqrt_right)] = 0.
        r_mat_inv_sqrt_right = sp.diags(r_inv_sqrt_right)
        un_loop_norm = r_mat_inv_sqrt_left @ un_loop_norm @ r_mat_inv_sqrt_right

        if not isinstance(adj, sp.csr_matrix):
            raise TypeError("The adjacency matrix must be a scipy csr sparse matrix!")
        elif not isinstance(feature, np.ndarray):
            if isinstance(feature, Tensor):
                feature = feature.numpy()
            else:
                raise TypeError("The feature matrix must be a numpy.ndarray!")
        elif self.a_norm.shape[1] != feature.shape[0] or self.at_norm.shape[1] != feature.shape[0]:
            raise ValueError("Dimension mismatch detected for the adjacency and the feature matrix!")

        un_prop_feat_list = [feature]
        a_prop_feat_list = [feature]
        at_prop_feat_list = [feature]
        for _ in range(self.prop_steps):
            un_feat_temp = ada_platform_one_step_propagation(un_norm, un_prop_feat_list[-1])
            un_loop_feat_temp = ada_platform_one_step_propagation(un_loop_norm, un_prop_feat_list[-1])
            a_feat_temp = ada_platform_one_step_propagation(self.a_norm, a_prop_feat_list[-1])
            a_loop_feat_temp = ada_platform_one_step_propagation(self.a_norm+sp.eye(self.a_norm.shape[0]), a_prop_feat_list[-1])
            at_feat_temp = ada_platform_one_step_propagation(self.at_norm, at_prop_feat_list[-1])
            at_loop_feat_temp = ada_platform_one_step_propagation(self.at_norm+sp.eye(self.at_norm.shape[0]), at_prop_feat_list[-1])
            un_prop_feat_list.append(un_feat_temp)
            un_prop_feat_list.append(un_loop_feat_temp)
            a_prop_feat_list.append(a_feat_temp)
            a_prop_feat_list.append(a_loop_feat_temp)
            at_prop_feat_list.append(at_feat_temp)
            at_prop_feat_list.append(at_loop_feat_temp)
        del un_prop_feat_list[0]
        del a_prop_feat_list[0]
        del at_prop_feat_list[0]
        return [torch.FloatTensor(feat) for feat in un_prop_feat_list], \
                [torch.FloatTensor(feat) for feat in a_prop_feat_list], \
            [torch.FloatTensor(feat) for feat in at_prop_feat_list]


def ada_platform_one_step_propagation(adj, x):
    if platform.system() == "Linux":
        one_step_prop_x = csr_sparse_dense_matmul(adj, x)
    else:
        one_step_prop_x = adj.dot(x)
    return one_step_prop_x


def calculate_real_imag_feat(tmp_prop_feat_calculator_out_list):
    real_feat_list = []
    imag_feat_list = []
        
    for k in range(len(tmp_prop_feat_calculator_out_list)):
        tmp_calculator = tmp_prop_feat_calculator_out_list[k]
        if tmp_calculator.i_step & 1 == 0 and tmp_calculator.i_step != 0:
            real_feat_list.append(tmp_calculator.value)
        elif tmp_calculator.i_step == 0:
            real_feat_list.append(tmp_calculator.value)
        else:
            imag_feat_list.append(tmp_calculator.value)

    if len(real_feat_list) != len(imag_feat_list):
        raise RuntimeError("Something wrong!")
    
    for k in range(len(real_feat_list)):
        if k == 0:
            real_feat = real_feat_list[k]
            imag_feat = imag_feat_list[k]
        else:
            real_feat += real_feat_list[k]
            imag_feat += imag_feat_list[k]
    return real_feat, imag_feat
