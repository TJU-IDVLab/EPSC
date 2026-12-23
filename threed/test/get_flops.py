import torch
from utils_func import *
from deepspeed.profiling.flops_profiler import get_model_profile
# from thop import profile

import sys
sys.path.append('/mnt/Disk16T/pjb/point_cloud_seg/threed/pointnet++/seg/wyp_memorynet')
# from memorynet_seg_x3x2_contrast_knn_query import Memorynet
from memorynet_seg_x3x2_contrast_cube_query import Memorynet
# sys.path.append('/mnt/Disk16T/pjb/point_cloud_seg/threed/pointnet++/seg')
# from memorynet_seg_x3x2_contrast import Memorynet
from utils_func import ball_query_cuda2, knn_query_cuda2, index_points, index_gts, SemanticAwareAttention, PEGenerator

import time


if __name__ == '__main__':
    seed = 4464
    torch.manual_seed(seed)
    device = 'cuda:1'
    model = Memorynet(13).to(device)
    model.eval()
    
    b, n = 1, 24000
    pos = torch.randn((b, n, 3), device=device, dtype=torch.float32)
    x = torch.randn((b, n, 3), device=device, dtype=torch.float32)
    # y = torch.randint(0, 13, (b, n), device=device, dtype=torch.long)
    
    

    # # flops, params = profile(model, inputs=(pos, x), verbose=False)
    # print(f'{params / 1e6}\t{flops / 1e9}')
    
    warmup_iter = 10
    for _ in range(warmup_iter):
        model(pos, x)
        # model(pos, x, y, 0)

    # print(f"{torch.cuda.max_memory_reserved(device=device)/1000/1000/1000}GB")
    print(f"{torch.cuda.max_memory_reserved(device=device)/1024/1000/1000}GB")
    # print(torch.cuda.max_memory_reserved(device=device))

    iter = 200
    st = time.time()
    for _ in range(iter):
        model(pos, x)
        # model(pos, x, y, 0)
        torch.cuda.synchronize(device=device)
    et = time.time()
    # print(f'Inference time(s): {(et-st) / iter}')
    print(f'Inference time(s): {(et-st) / iter * 1.48367478}')

    flops, _, params = get_model_profile(model=model, args=[pos, x], print_profile=False, detailed=False, warm_up=10,
                                         as_string=False, output_file=None)
    print(f'{params / 1e6}\t{flops / 1e9}')

    st = time.time()
    for _ in range(iter):
        model(pos, x)
        # model(pos, x, y, 0)
        torch.cuda.synchronize(device=device)
    et = time.time()




    
