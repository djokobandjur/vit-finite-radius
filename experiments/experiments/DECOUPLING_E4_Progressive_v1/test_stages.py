import json,tempfile
from pathlib import Path
from stages import run_case,digest
from policy import T
class Mock:
    device='cpu'
    def measure(self,f,y,t,device):
        assert t in T
        return dict(CE=1.,grad=f,G=f,H=f)
    def benchmark(self,*args):
        assert (self.folder/'01_early.json').exists()
        return dict(P=.001,D=-1.,accepted=self.accept,pred=True if self.accept else None)
    def integrate(self,c,fn):
        assert (self.folder/'02_B.json').exists()
        assert set(c)==set(T)
        return dict(L=c[0]['grad'],IG=0.,D=-c[0]['grad'],status=self.status)
p=Path(__file__).parent/'output/candidate.json'
with tempfile.TemporaryDirectory() as root:
    for i,(accept,status) in enumerate([(True,'PASS'),(False,'PASS'),(True,'REVIEW')]):
        e=Mock()
        e.folder=Path(root)/str(i)
        e.accept,e.status=accept,status
        run_case(e.folder,dict(model='test',image_id='1',metric='raw',manifest_sha256='mock'),
                 [0.,1.],e,p,digest(p.read_bytes()),e)
        a,b,r=sorted(e.folder.glob('*.json'))
        assert json.loads(b.read_text())['previous']==digest(a.read_bytes())
        assert json.loads(r.read_text())['previous']==digest(b.read_bytes())
        assert json.loads(r.read_text())['B_error'] is (False if i==0 else None)
        assert (json.loads(b.read_text())['screen'] is None)==(not accept)
print('Mock stage tests passed')
