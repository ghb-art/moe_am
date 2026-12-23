import gzip
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from . import report


class ReportTests(unittest.TestCase):
    def test_render_reports_true_oracle_scope_and_rejects_incomplete(self):
        counts={c:25 for c in report.CATEGORIES}
        selection={'passed':True,'selected_count':200,'selected_by_category':counts}
        datum={'total':1,'missing':0,'valid':1,'at_or_above_reference':1,
               'weighted_fraction_at_or_above':1.,'p05':.2,'median':.3,'p95':.4}
        coverage={'reference':.15,'overall':datum,'by_category':{c:datum for c in report.CATEGORIES},
                  'by_layer':[dict(datum,layer=i) for i in range(1,27)]}
        bank=lambda n:{'records':n,'numeric_payload_bytes':10,'padding_bytes':2}
        cpu={'passed':True,'request_count':80,'cuda_initialized':False,'model_forward':False,
             'banks':{'baseline':bank(1000),'candidate':bank(200)}}
        summary=[{'arm':arm,'scope':scope,'layer_span':span,'category':'all','requests':'79',
                  'recall_at_6':'.7','exact_match':'.3','fallback_rate':'.1'}
                 for arm in report.ARMS for scope in ('main','first_decode') for span in report.SPANS]
        paired=[{'mode':mode,'scope':scope,'layer_span':span,'metric':metric,'draws':'2000','seed':'17',
                 'paired_requests':'79','baseline':'.3','candidate':'.4','difference':'.1',
                 'ci95_low':'0','ci95_high':'.2'} for mode in ('coarse_only','fifo64')
                for scope in ('main','first_decode') for span in report.SPANS for metric in report.METRICS]
        oracle={'passed':True,'scope_complete':True,'checked_events':48,'failed_events':0}
        with patch('moe_am.coarse1000_layer1_report._population_lines',return_value=[]):
            text=report.render(selection,coverage,cpu,{'smoke_prediction_oracle_verified':True},
                               {'smoke_a0_bitwise_verified':True},oracle,summary,paired,
                               {'new_bytes':1,'global_bytes':2,'free_bytes':3})
        self.assertIn('覆盖 48 个事件',text)
        self.assertIn('不是全新独立确认',text)
        self.assertIn('不是预测准确率门槛',text)
        self.assertIn('不代表全量逐事件核验',text)
        paired[0]['difference']='.7'
        with patch('moe_am.coarse1000_layer1_report._population_lines',return_value=[]):
            with self.assertRaises(ValueError):
                report.render(selection,coverage,cpu,{}, {},None,summary,paired,
                              {'new_bytes':1,'global_bytes':2,'free_bytes':3})

    def test_verify_smoke_rejects_modified_oracle_before_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);phase=root/'validation_v2/smoke';(phase/'requests').mkdir(parents=True)
            config={'mode':'smoke','identity':'1'*64,'smoke_ids':['a','b'],
                    'validation_manifest_sha256':'2'*64}
            rows=[{'id':x,'category':'math','trace_sha256':'3'*64,'n_decode':2} for x in ('a','b')]
            outputs={};completed=[];prefix='validation_v2/smoke/'
            for i,row in enumerate(rows):
                name=hashlib.sha256(row['id'].encode()).hexdigest()[:24]+'.json.gz'
                path=phase/'requests'/name
                record={'schema':'coarse1000-validation-request-v1','identity':config['identity'],
                        'stream_index':i,'summary':{'request_id':row['id'],'category':'math',
                        'source_trace_sha256':row['trace_sha256'],'transient_a0_sha256':'4'*64}}
                path.write_bytes(gzip.compress(json.dumps(record).encode(),mtime=0))
                digest=hashlib.sha256(path.read_bytes()).hexdigest();outputs[prefix+'requests/'+name]=digest
                completed.append({'request_id':row['id'],'source_trace_sha256':row['trace_sha256'],
                                  'n_decode':2,'cpu_request_receipt_sha256':digest,
                                  'input_token_sha256':'5'*64,'transient_a0_sha256':'4'*64})
            events=[{'arm':arm,'request_id':row['id'],'decode_step':step,'target_layer':target,
                     'passed':True,'checks':{k:True for k in ('candidate','source','fallback','state_bits','top6_set')}}
                    for arm in report.ARMS for row in rows for step in (0,1) for target in (1,12,26)]
            oracle={'schema':'coarse1000-validation-scalar-oracle-v1','passed':True,'scope_complete':True,
                    'checked_events':len(events),'expected_events':len(events),'failed_events':0,'events':events}
            op=phase/'scalar_oracle.json';op.write_text(json.dumps(oracle));outputs[prefix+op.name]=hashlib.sha256(op.read_bytes()).hexdigest()
            common={'passed':True,'identity':config['identity'],'mode':'smoke','ordered_ids':['a','b'],
                    'request_count':2,'ack_count':2,'pending':0,'raw_a0_persisted':False,
                    'owner_release_verified':False,'nonce_sha256':'6'*64,
                    'validation_manifest_sha256':config['validation_manifest_sha256']}
            cpu=dict(common,cuda_initialized=False,model_forward=False,outputs=outputs,smoke_prediction_oracle_verified=True)
            gpu=dict(common,ack_after_seal=True,smoke_a0_bitwise_verified=True,completed=completed)
            for name,doc in (('cpu',cpu),('gpu',gpu)):(phase/(name+'_complete.json')).write_text(json.dumps(doc))
            owner={'schema':'coarse1000-validation-owner-v2','passed':True,'identity':config['identity'],
                   'mode':'smoke','ordered_ids':['a','b'],'gpu_release_verified':True,
                   'peer_sha256':{name:hashlib.sha256((phase/(name+'_complete.json')).read_bytes()).hexdigest()
                                  for name in ('cpu','gpu')}}
            (phase/'owner_complete.json').write_text(json.dumps(owner))
            with patch.object(report.study,'ROOT',root), patch.object(report.launcher,'_verify_recovered'), \
                 patch('coarse1000_validation_v2.producer.ordered_rows',return_value=rows), \
                 patch('coarse1000_validation_v2.ipc_adapter.source_token_hash',return_value='5'*64), \
                 patch.object(report.study.preflight,'VALIDATION',root/'manifest.json'):
                (root/'manifest.json').write_text('{}')
                result=report._verified_peers(config,guard=lambda:None)
                self.assertEqual(result[3]['checked_events'],48)
                op.write_text('{}')
                with self.assertRaises(RuntimeError):report._verified_peers(config,guard=lambda:None)


if __name__=='__main__':unittest.main()
