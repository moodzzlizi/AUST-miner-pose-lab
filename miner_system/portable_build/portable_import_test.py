import os,sys
sys.path.insert(0, os.getcwd())
print('exe',sys.executable)
print('prefix',sys.prefix)
import torch, torchvision, torchlight, numpy
print('torch',torch.__version__,'cuda',torch.cuda.is_available(),'version',torch.version.cuda)
print('torch_file',torch.__file__)
print('torchlight',torchlight.__file__)
from miner_demo.vision.mmpose_bootstrap import bootstrap_mmpose
bootstrap_mmpose()
import mmpose
print('mmpose',mmpose.__file__)
from miner_demo.config import load_config
c=load_config()
print('paths',c['paths'])
print('vendor_dir',os.path.isdir(c['paths']['vendor']))
print('pose_config_exists',os.path.isfile(c['pose']['config']))
print('pose_ckpt_exists',os.path.isfile(c['pose']['checkpoint']))
from miner_demo.pipeline import DemoRuntime
print('imports_ok')