"""CPU-ready prediction versions, bounded to one latest/first row per event."""
import threading


class RollingSink:
    def __init__(self):
        self.lock=threading.Lock();self.request_id=None;self.first={};self.latest={}
        self.count=0

    def reset(self,request_id):
        if not isinstance(request_id,str) or not request_id:raise ValueError('Request ID required')
        with self.lock:
            self.request_id=request_id;self.first={};self.latest={};self.count=0

    def __call__(self,metadata,ids):
        key=(metadata.get('decode_step'),metadata.get('target_layer'))
        version=metadata.get('version');ids=tuple(ids)
        if (metadata.get('request_id')!=self.request_id or type(key[0]) is not int or not 0<=key[0]<64
                or type(key[1]) is not int or not 2<=key[1]<=26 or type(version) is not int or version<0
                or len(ids)!=6 or len(set(ids))!=6 or any(type(x) is not int or not 0<=x<64 for x in ids)):
            raise ValueError('Invalid delivered rolling prediction')
        with self.lock:
            if key in self.latest and version<=self.latest[key]['version']:
                raise ValueError('Prediction versions must increase')
            row={'version':version,'ids':ids,'ready_ns':metadata.get('ready_ns'),
                 'launch_ns':metadata.get('launch_ns')}
            self.first.setdefault(key,row);self.latest[key]=row;self.count+=1

    def get(self,step,layer):
        with self.lock:return list(self.latest[(step,layer)]['ids'])

    def check_complete(self,steps,*,expected=None):
        if type(steps) is not int or not 0<=steps<=64:raise ValueError('Invalid decode length')
        with self.lock:
            if any(t>=steps for t,_ in self.latest):raise ValueError('Prediction exceeds decoded tokens')
            if expected is not None and expected!=self.count:raise ValueError('Prediction count differs')
