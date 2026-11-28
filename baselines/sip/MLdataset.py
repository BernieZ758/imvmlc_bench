from torch.utils.data import Dataset, DataLoader
import scipy.io
import torch
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler, normalize, scale
import math,random
# def loadMvSlDataFromMat(mat_path):
#     data = scipy.io.loadmat(mat_path)
#     mv_data = data['X'][0]
#     mv_data = [StandardScaler().fit_transform(v_data.astype(np.float32)) for v_data in mv_data]
#     if 'Y' in data.keys():
#         label = data['Y']
#     elif 'gt' in data.keys():
#         label = data['gt']
#     elif 'truth' in data.keys():
#         label = data['truth']
#     else :
#         raise ValueError('no label index key!!!',data.keys())
#     labels = labels.astype(np.float32)

#     if label.shape[0]!=mv_data[0].shape[0]:
#         for v in range(len(mv_data)):
#             mv_data[v] = mv_data[v].T
#             assert mv_data[v].shape[0]==label.shape[0]
#     return mv_data,label

def loadMvMlDataFromMat(mat_path):
    ################################
    ###load complete dataset from .mat file.
    #################################
    data = scipy.io.loadmat(mat_path)
    mv_data = data['X'][0]
    labels = data['label']
    labels = labels.astype(np.float32)
    if labels.min() == -1:
        labels = (labels + 1) * 0.5
    if labels.shape[0] in mv_data[0].shape:
        total_sample_num = labels.shape[0]
    elif labels.shape[1] in mv_data[0].shape:
        total_sample_num = labels.shape[0]
    if total_sample_num!=mv_data[0].shape[0]:
        mv_data = [v_data.T for v_data in mv_data]
    if total_sample_num!=labels.shape[0]:
        labels = labels.T
    assert mv_data[0].shape[0]==labels.shape[0]==total_sample_num
    ind00 = labels==0
    # mv_data = [np.delete(v_data, ind00,axis=0)) for v_data in mv_data]
    # labels = np.delete(labels,ind00,axis=0))

    mv_data = [StandardScaler().fit_transform(v_data.astype(np.float32)) for v_data in mv_data]
    # shuffle the data list
    random.seed(1)
    rand_index=list(range(total_sample_num))
    random.shuffle(rand_index)
    return [v_data[rand_index] for v_data in mv_data],labels[rand_index],total_sample_num

def loadMfDIMvMlDataFromMat(mat_path, fold_mat_path, fold_idx=0):
    from common.io import load_dual_missing_mat
    return load_dual_missing_mat(mat_path, fold_mat_path, fold_idx=fold_idx, fill_mode='zero')
    
class ComDataset(Dataset):
    #### complete dataset class for unmissing data, not be used in our experiments!
    def __init__(self,mat_path,training_ratio=0.7,val_ratio=0.15,mode='train',semisup=False):
        self.mv_data, self.labels, self.total_sample_num= loadMvMlDataFromMat(mat_path)
        self.train_sample_num = math.ceil(self.total_sample_num * training_ratio)
        self.val_sample_num = math.ceil(self.total_sample_num * val_ratio)
        self.test_sample_num = self.total_sample_num - self.train_sample_num - self.val_sample_num
        if mode=='train':
            self.cur_mv_data = [v_data[:self.train_sample_num] for v_data in self.mv_data]
            self.cur_labels = self.labels[:self.train_sample_num]
        elif mode=='val':
            self.cur_mv_data = [v_data[self.train_sample_num:self.train_sample_num+self.val_sample_num] for v_data in self.mv_data]
            self.cur_labels = self.labels[self.train_sample_num:self.train_sample_num+self.val_sample_num]
        else:
            self.cur_mv_data = [v_data[self.train_sample_num+self.val_sample_num:] for v_data in self.mv_data]
            self.cur_labels = self.labels[self.train_sample_num+self.val_sample_num:]
        # print('is_train:',is_train,'num:',self.cur_mv_data[0].shape)
        self.mode = mode
        self.classes_num = self.labels.shape[1]
        self.d_list = [da.shape[1] for da in self.mv_data]
    def __len__(self):
        if self.mode == 'train':
            return self.train_sample_num 
        elif self.mode == 'val':
            return self.val_sample_num 
        else: return self.test_sample_num 
    
    def __getitem__(self, index):
        # index = index if self.is_train else self.train_sample_num+index
        data = [torch.tensor(v[index],dtype=torch.float) for v in self.cur_mv_data] 
        label = torch.tensor(self.cur_labels[index], dtype=torch.float)
        return data,label, data, label

class IncDataset(Dataset):
    ## incomplete data loader class, you can set parameters for different missing settings
    def __init__(self,mat_path, fold_mat_path, training_ratio=0.7, val_ratio=0.15, fold_idx=0, mode='train',semisup=False):
        inc_mv_data, inc_labels, labels, inc_V_ind, inc_L_ind, total_sample_num= loadMfDIMvMlDataFromMat(mat_path,fold_mat_path,fold_idx)
        # inc_mv_data, inc_labels, labels, inc_V_ind, inc_L_ind, total_sample_num= loadMvMlDataFromMat(mat_path)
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

    def __len__(self):
        if self.mode == 'train':
            return self.train_sample_num 
        elif self.mode == 'val':
            return self.val_sample_num 
        else: return self.test_sample_num 
    
    def __getitem__(self, index):
        ##  data is a list with the tensor elements. dims:[nxd1, nxd2 ,nxd3], d1 d2 d3 are dimensions of various views
        ##  label is matrix by n x c,
        ##  inc_V_ind is n x m,  inc_L_ind is n x c. The element == 1 means the view/category is available.
        data = [torch.tensor(v[index],dtype=torch.float) for v in self.cur_mv_data] 
        label = torch.tensor(self.cur_labels[index], dtype=torch.float)
        inc_V_ind = torch.tensor(self.cur_inc_V_ind[index], dtype=torch.int32)
        inc_L_ind = torch.tensor(self.cur_inc_L_ind[index], dtype=torch.int32)
        return data,label,inc_V_ind,inc_L_ind

def getComDataloader(matdata_path,training_ratio=0.7,val_ratio=0.15,mode='train',batch_size=1,num_workers=1,shuffle=False):
    dataset = ComDataset(matdata_path, training_ratio=training_ratio, val_ratio=val_ratio, mode=mode)
    dataloder = DataLoader(dataset=dataset,batch_size=batch_size,shuffle=shuffle,num_workers=num_workers)
    return dataloder,dataset
 
def getIncDataloader(matdata_path, fold_matdata_path, training_ratio=0.7, val_ratio=0.15, fold_idx=0, mode='train',batch_size=1,num_workers=1,shuffle=False):
    ### you can callback this function to get dataloader
    ### you just need to set training_ratio and val_ratio, the test_ratio is remainder.
    dataset = IncDataset(matdata_path, fold_matdata_path, training_ratio=training_ratio, val_ratio=val_ratio, mode=mode, fold_idx=fold_idx)
    dataloader = DataLoader(dataset=dataset,batch_size=batch_size,shuffle=shuffle,num_workers=num_workers)
    return dataloader,dataset
    
if __name__=='__main__':
    ## you can test the MLdataset.py here
    
    # dataloder,dataset = getComDataloader('/disk/MATLAB-NOUPLOAD/MyMVML-data/corel5k/corel5k_six_view.mat',training_ratio=0.7,mode='train',batch_size=3,num_workers=2)
    dataloder,dataset = getIncDataloader('/disk/MATLAB-NOUPLOAD/MyMVML-data/corel5k/corel5k_six_view.mat','/disk/MATLAB-NOUPLOAD/MyMVML-data/corel5k/corel5k_six_view_MaskRatios_0.5_LabelMaskRatio_0.5_TraindataRatio_0.7.mat',training_ratio=0.7,mode='train',batch_size=3,num_workers=2)
    print(dataset.test_sample_num)
    labels = torch.tensor(dataset.cur_labels).float()
    # total_graph = torch.matmul(labels.T,labels)
    # print(dataset.__getitem__(0)[1])
    # total_graph = torch.zeros([dataset.cur_labels.shape[1],dataset.cur_labels.shape[1]])
    # total_label = []
    # for i,(data,label,inc_V_ind,inc_L_ind) in enumerate(dataloder):
    #     label = label.float()
    #     total_label = torch.cat((total_label,label),dim=0) if len(total_label)>0 else label
    #     valid_labels_sum = torch.matmul(inc_L_ind.T.float(), inc_L_ind.float()) #[c, c]
    #     graph = torch.matmul(label.T, label) 
    #     # print(torch.matmul(label.T, label)[0,0],label_sum_cx1[0,0])
    #     total_graph += graph
    # total_graph = total_graph/(torch.diag(total_graph).unsqueeze(1))
    # np.save('c.npy',total_graph.fill_diagonal_(0).numpy())

    # loadMfDIMvMlDataFromMat('/disk1/lcl/MATLAB-NOUPLOAD/MyMVML-data/corel5k/corel5k_six_view.mat','/disk1/lcl/MATLAB-NOUPLOAD/MyMVML-data/corel5k/corel5k_six_view_MaskRatios_0.5_LabelMaskRatio_0.5_TraindataRatio_0.7.mat',fold_idx=0)
