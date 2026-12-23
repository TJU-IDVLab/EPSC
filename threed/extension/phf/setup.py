from setuptools import setup
from torch.utils.cpp_extension import CUDAExtension, BuildExtension

setup(
    name='phf_cuda',
    ext_modules=[CUDAExtension('phf_cuda', 
                               ['phf.cu'],
                                include_dirs=['/mnt/Disk16T/pjb/point_cloud_seg/home/chenhr/anaconda3/envs/pytorch1.10/include/python3.8'],
                                library_dirs=['/mnt/Disk16T/pjb/point_cloud_seg/home/chenhr/anaconda3/envs/pytorch1.10/lib'])
    ],
    cmdclass={'build_ext': BuildExtension}
)