import torch
import torch.nn as nn
import torch.nn.functional as F
import lpips
from DISTS_pt import DISTS



def tv_loss(x, beta = 0.5, reg_coeff = 5):
    '''Calculates TV loss for an image `x`.
        
    Args:
        x: image, torch.Variable of torch.Tensor
        beta: See https://arxiv.org/abs/1412.0035 (fig. 2) to see effect of `beta` 
    '''
    dh = torch.pow(x[:,:,:,1:] - x[:,:,:,:-1], 2)
    dw = torch.pow(x[:,:,1:,:] - x[:,:,:-1,:], 2)
    a,b,c,d=x.shape
    return reg_coeff*(torch.sum(torch.pow(dh[:, :, :-1] + dw[:, :, :, :-1], beta))/(a*b*c*d))

class TVLoss(nn.Module):
    def __init__(self, tv_loss_weight=1):
        super(TVLoss, self).__init__()
        self.tv_loss_weight = tv_loss_weight

    def forward(self, x):
        batch_size = x.size()[0]
        h_x = x.size()[2]
        w_x = x.size()[3]
        count_h = self.tensor_size(x[:, :, 1:, :])
        count_w = self.tensor_size(x[:, :, :, 1:])
        h_tv = torch.pow((x[:, :, 1:, :] - x[:, :, :h_x - 1, :]), 2).sum()
        w_tv = torch.pow((x[:, :, :, 1:] - x[:, :, :, :w_x - 1]), 2).sum()
        return self.tv_loss_weight * 2 * (h_tv / count_h + w_tv / count_w) / batch_size

    @staticmethod
    def tensor_size(t):
        return t.size()[1] * t.size()[2] * t.size()[3]



class CharbonnierLoss(nn.Module):
    """Charbonnier Loss (L1)"""

    def __init__(self, eps=1e-3):
        super(CharbonnierLoss, self).__init__()
        self.eps = eps

    def forward(self, x, y):
        diff = x - y
        # loss = torch.sum(torch.sqrt(diff * diff + self.eps))
        loss = torch.mean(torch.sqrt((diff * diff) + (self.eps*self.eps)))
        return loss


##########################################
# LPIPS Loss (using the lpips library)   #
##########################################

class LPIPSLoss(nn.Module):
    """
    LPIPS Loss using the pretrained lpips library.
    It expects inputs in [-1,1], so if your images are in [0,1],
    they are rescaled.
    """
    def __init__(self, net='alex', lpips_weight=1.0):
        """
        Args:
            net (str): Backbone network ('alex', 'vgg', or 'squeeze').
            lpips_weight (float): Weight to scale the LPIPS loss term.
        """
        super(LPIPSLoss, self).__init__()
        self.lpips_fn = lpips.LPIPS(net=net)
        self.lpips_weight = lpips_weight

    def forward(self, pred, target):
        # If images are in [0,1], convert them to [-1,1]
        pred = pred * 2 - 1
        target = target * 2 - 1
        with torch.no_grad():  # <-- Prevent gradient calc
            loss = self.lpips_fn(pred, target)
        return self.lpips_weight * loss.mean()
    
class DISTSLoss(nn.Module):
    def __init__(self, dists_weight=1.0):
        super(DISTSLoss, self).__init__()
        self.dists_fn = DISTS().eval() 
        self.dists_weight = dists_weight

    def forward(self, x, y):
        return self.dists_weight * self.dists_fn(x, y)


##########################################
# Combined Loss Module                   #
##########################################

class CombinedLoss(nn.Module):
    """
    Combined loss for cloud removal (Former-CR):
      Total Loss = λ_pixel * Charbonnier Loss +
                   λ_lpips * LPIPS Loss +
                   λ_tv * TV Loss +
                   DISTS Loss
    """
    def __init__(self, 
                 lambda_pixel=1.0, 
                 lpips_net='alex',
                 eps=1e-3,
                 tv_loss_weight=1):
        super(CombinedLoss, self).__init__()

        self.pixel_loss = CharbonnierLoss(eps=eps)
        # self.tv_loss = TVLoss(tv_loss_weight=tv_loss_weight)
        # self.lpips_loss = LPIPSLoss(net=lpips_net)
        self.dists_loss = DISTSLoss()

    def forward(self, pred, target):
        loss_pixel = self.pixel_loss(pred, target)
        # loss_lpips = self.lpips_loss(pred, target) 
        # loss_tv = self.tv_loss(pred)
        loss_dists = self.dists_loss(pred, target)

        return loss_dists, loss_pixel

