import torch
import torch.nn as nn

class Loss(nn.Module):
    def __init__(self):
        super(Loss, self).__init__()
        self.criterion = nn.CrossEntropyLoss(reduction="sum")

    def weighted_BCE_loss(self,pred,label,inc_L_ind,reduction='mean'):
        res=torch.abs((label.mul(torch.log(pred + 1e-5)) \
                                                + (1-label).mul(torch.log(1 - pred + 1e-5))).mul(inc_L_ind))

        if reduction=='mean':
            return torch.sum(res)/torch.sum(inc_L_ind)
        elif reduction=='sum':
            return torch.sum(res)
        elif reduction=='none':
            return res

    def weighted_wmse_loss_sum(self,input, target, weight, reduction='mean'):
        ret = (weight.unsqueeze(1) * (target - input)) ** 2
        if reduction == 'mean':
            return torch.mean(ret, dim=1)
        elif reduction=='sum':
            return torch.sum(ret)
        elif reduction=='none':
            return ret