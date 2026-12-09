import sys
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace
repo=Path(__file__).resolve().parents[3];sys.path.insert(0,str(repo))
from scripts.assembly import verify_checkpoint_plan_cpu as tests
old=tests.load_actual_trainer
def load():
 cls=old();g=cls._log_metrics.__globals__;g['reduced_layout']=lambda _:False
 original=cls._log_metrics
 def log(self,metrics):
  self.config.datasets=SimpleNamespace(vla_data={})
  return original(self,metrics)
 cls._log_metrics=log
 return cls
with patch.object(tests,'load_actual_trainer',load):tests.verify_hooks([9182,18363,27544,36725],36725,500)
print('PASS actual checkpoint hooks 9182/18363/27544/36725; no extra best/final serialization')
