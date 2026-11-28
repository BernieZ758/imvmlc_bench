from torch.utils.data import Dataset, DataLoader
import scipy.io
import torch
import numpy as np
from sklearn.preprocessing import StandardScaler
import math


def loadMfDIMvMlDataFromMat(mat_path, fold_mat_path, fold_idx=0):
    from common.io import load_dual_missing_mat
    return load_dual_missing_mat(mat_path, fold_mat_path, fold_idx=fold_idx, fill_mode='zero')

class IncDataset(Dataset):
    def __init__(self,mat_path, fold_mat_path, training_ratio=0.7, val_ratio=0.15, fold_idx=0, mode='train',semisup=False):
        inc_mv_data, inc_labels, labels, inc_V_ind, inc_L_ind, total_sample_num= loadMfDIMvMlDataFromMat(mat_path,fold_mat_path,fold_idx)
        self.train_sample_num = math.ceil(total_sample_num * training_ratio)
        self.val_sample_num = math.ceil(total_sample_num * val_ratio)
        self.test_sample_num = total_sample_num - self.train_sample_num - self.val_sample_num
        if mode=='train':
            self.cur_mv_data = [v_data[:self.train_sample_num].copy() for v_data in inc_mv_data]
            self.cur_labels = inc_labels[:self.train_sample_num].copy()
            self.cur_inc_V_ind = inc_V_ind[:self.train_sample_num].copy()
            self.cur_inc_L_ind = inc_L_ind[:self.train_sample_num].copy()
        elif mode=='val':
            self.cur_mv_data = [v_data[self.train_sample_num:self.train_sample_num+self.val_sample_num].copy() for v_data in inc_mv_data]
            self.cur_labels = labels[self.train_sample_num:self.train_sample_num+self.val_sample_num].copy()
            self.cur_inc_V_ind = inc_V_ind[self.train_sample_num:self.train_sample_num+self.val_sample_num].copy()
            self.cur_inc_L_ind = np.ones_like(inc_L_ind[self.train_sample_num:self.train_sample_num+self.val_sample_num])
        else:
            self.cur_mv_data = [v_data[self.train_sample_num+self.val_sample_num:].copy() for v_data in inc_mv_data]
            self.cur_labels = labels[self.train_sample_num+self.val_sample_num:].copy()
            self.cur_inc_V_ind = inc_V_ind[self.train_sample_num+self.val_sample_num:].copy()
            self.cur_inc_L_ind = np.ones_like(inc_L_ind[self.train_sample_num+self.val_sample_num:])

        self.mode = mode
        self.classes_num = labels.shape[1]
        self.d_list = [da.shape[1] for da in self.cur_mv_data]
        del inc_mv_data
        self._t_mv_data = [torch.from_numpy(v) for v in self.cur_mv_data]
        self._t_labels = torch.from_numpy(self.cur_labels)
        self._t_inc_V_ind = torch.from_numpy(self.cur_inc_V_ind)
        self._t_inc_L_ind = torch.from_numpy(self.cur_inc_L_ind)

    def __len__(self):
        if self.mode == 'train':
            return self.train_sample_num 
        elif self.mode == 'val':
            return self.val_sample_num 
        else: return self.test_sample_num 
    
    def __getitem__(self, index):
        return (
            [v[index] for v in self._t_mv_data],
            self._t_labels[index],
            self._t_inc_V_ind[index],
            self._t_inc_L_ind[index],
        )

def getIncDataloader(matdata_path, fold_matdata_path, training_ratio=0.7, val_ratio=0.15, fold_idx=0, mode='train',batch_size=1,num_workers=1,shuffle=False):
    dataset = IncDataset(matdata_path, fold_matdata_path, training_ratio=training_ratio, val_ratio=val_ratio, mode=mode, fold_idx=fold_idx)
    dataloder = DataLoader(dataset=dataset,batch_size=batch_size,shuffle=shuffle,num_workers=num_workers)
    return dataloder,dataset
    
if __name__=='__main__':
    dataloder,dataset = getIncDataloader('/disk/MATLAB-NOUPLOAD/MyMVML-data/corel5k/corel5k_six_view.mat','/disk/MATLAB-NOUPLOAD/MyMVML-data/corel5k/corel5k_six_view_MaskRatios_0.5_LabelMaskRatio_0.5_TraindataRatio_0.7.mat',training_ratio=0.7,mode='train',batch_size=3,num_workers=2)
    print(dataset.test_sample_num)
    labels = torch.tensor(dataset.cur_labels).float()