import threading, unittest

class IPCIntegration(unittest.TestCase):
    def test_actual_transient_protocol_d0_d1(self):
        import socket,torch
        from moe_am.coarse1000_layer1_eval_worker import transient_send,transient_receive
        from moe_am.coarse1000_layer1_eval import REVISION
        identity='a'*64;secret='b'*64
        left,right=socket.socketpair();errors=[]
        def row_trace(n):
            row={'id':'case'+str(n),'n_decode':n,'trace_sha256':'f'*64}
            ids=torch.arange(n,dtype=torch.int64);steps=torch.arange(n,dtype=torch.int64)
            b=torch.zeros((n,2048),dtype=torch.bfloat16)
            trace={'input_token_ids':ids,'decode_steps':steps,'dense_m0':b,
                   'a':torch.zeros((n,26,2048),dtype=torch.bfloat16),
                   'router_residual':torch.zeros((n,26,2048),dtype=torch.bfloat16)}
            out={'embedding':b,'attention_a0':b,'dense_m0':b,'residual_z0':b,
                 'attention_a1':b,'residual_z1':b,'decode_steps':steps,'input_token_ids':ids}
            return row,trace,out
        def send():
            try:
                for n in (0,1):
                    row,t,out=row_trace(n)
                    transient_send(left,row,t,out,identity=identity,secret=secret)
            except BaseException as e:errors.append(e)
            finally:left.close()
        thread=threading.Thread(target=send);thread.start()
        try:
            for n in (0,1):
                row,t,_=row_trace(n)
                a,proof=transient_receive(right,row,t,identity=identity,secret=secret)
                self.assertEqual(tuple(a.shape),(n,2048));self.assertEqual(proof['model_revision'],REVISION)
                right.sendall(b'OK')
        finally:right.close();thread.join(timeout=5)
        self.assertFalse(thread.is_alive());self.assertEqual(errors,[])
if __name__=='__main__':unittest.main()
