import time
from models.utils import Data_load
from models.core.models import create_model
import numpy as np
import os
import torch
import torchvision
from torch.utils import data
import torchvision.transforms as transforms
import argparse
from torchmetrics.image import StructuralSimilarityIndexMeasure as SSIM
from PIL import Image

parser = argparse.ArgumentParser()
parser.add_argument('--test_srcdata', type=str, default=r'E:\UPPRTE_PART\test\Image_Src')
parser.add_argument('--test_maskdata', type=str, default=r"E:\UPPRTE_PART\test\Image_Mask")
parser.add_argument('--checkpoints_dir', type=str, default=r"E:\UPPRTE_PART\checkpoints")
parser.add_argument('--save_dir', type=str, default=r"E:\UPPRTE_PART\result")
parser.add_argument('--load_epoch', type=int, default=48)
parser.add_argument('--batchSize', type=int, default=1)
parser.add_argument('--fineSize', type=int, default=256)
parser.add_argument('--input_nc', type=int, default=3)
parser.add_argument('--output_nc', type=int, default=3)
parser.add_argument('--ngf', type=int, default=64)
parser.add_argument('--ndf', type=int, default=64)
parser.add_argument('--which_model_netD', type=str, default='basic')
parser.add_argument('--which_model_netF', type=str, default='feature')
parser.add_argument('--which_model_netP', type=str, default='unet_256')
parser.add_argument('--triple_weight', type=int, default=1)
parser.add_argument('--name', type=str, default='UPPRTE_SPP')
parser.add_argument('--model', type=str, default='UPPRTE_SPP')
parser.add_argument('--n_layers_D', type=str, default='3')
parser.add_argument('--gpu_ids', type=list, default=[0])
parser.add_argument('--norm', type=str, default='instance')
parser.add_argument('--fixed_mask', type=int, default=1)
parser.add_argument('--use_dropout', type=bool, default=False)
parser.add_argument('--init_type', type=str, default='normal')
parser.add_argument('--mask_type', type=str, default='random')
parser.add_argument('--shift_sz', type=int, default=1)
parser.add_argument('--threshold', type=float, default=5 / 16.0)
parser.add_argument('--stride', type=int, default=1)
parser.add_argument('--mask_thred', type=int, default=1)
parser.add_argument('--strength', type=int, default=1)
parser.add_argument('--init_gain', type=float, default=0.02)
parser.add_argument('--gan_type', type=str, default='lsgan')
parser.add_argument('--overlap', type=int, default=4)
parser.add_argument('--skip', type=int, default=0)
parser.add_argument('--continue_train', type=bool, default=False)
parser.add_argument('--epoch_count', type=int, default=1)
parser.add_argument('--niter', type=int, default=20)
parser.add_argument('--niter_decay', type=int, default=100)
parser.add_argument('--beta1', type=float, default=0.5)
parser.add_argument('--lr', type=float, default=0.0002)
parser.add_argument('--lr_policy', type=str, default='lambda')
parser.add_argument('--isTrain', type=bool, default=True)

opt = parser.parse_args()
transform_mask = transforms.Compose(
    [transforms.Resize((opt.fineSize, opt.fineSize)),
     transforms.ToTensor(), ])

transform = transforms.Compose(
    [transforms.Resize((opt.fineSize, opt.fineSize)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])])

dataset_test = Data_load(opt.test_srcdata, opt.test_maskdata, transform, transform_mask)

print(f"测试集样本数: {len(dataset_test)}")
print(f"源文件列表: {os.listdir(opt.test_srcdata)}")
print(f"掩码文件列表: {os.listdir(opt.test_maskdata)}")
iterator_test = (data.DataLoader(dataset_test, batch_size=opt.batchSize, shuffle=True))
print(len(dataset_test))

model = create_model(opt)
model.load(opt.load_epoch)
if os.path.exists(opt.save_dir) is False:
    os.makedirs(opt.save_dir)

for image, mask in iterator_test:
    iter_start_time = time.time()
    image = image.cuda()
    mask = mask.cuda()
    mask = mask.byte()

    model.set_input(image, mask)

    model.test()

    real_A, real_B, fake_P, Syn, Unknowregion, knownregion = model.get_current_visuals()
    img = (torch.cat([real_A, real_B, fake_P], dim=0) + 1) / 2.0

    print(min(fake_P))
    save_name = os.listdir(opt.test_srcdata)
    name_ = save_name[0]
    name = name_[:-4].strip()
    torchvision.utils.save_image(real_A, '%s/%s_real_A.png' % (opt.save_dir, name), normalize=True)
    torchvision.utils.save_image(real_B, '%s/%s_real_B.png' % (opt.save_dir, name), normalize=True)
    torchvision.utils.save_image(fake_P, '%s/%s_fake_P.png' % (opt.save_dir, name), normalize=True)

    torchvision.utils.save_image(Syn, '%s/%s_Syn.png' % (opt.save_dir, name), normalize=True)
    torchvision.utils.save_image(Unknowregion, '%s/%s_Unknowregion.png' % (opt.save_dir, name), normalize=True)
    torchvision.utils.save_image(knownregion, '%s/%s_knownregion.png' % (opt.save_dir, name), normalize=True)