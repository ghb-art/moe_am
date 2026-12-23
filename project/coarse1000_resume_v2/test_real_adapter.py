"""CPU-only integration contracts using real Torch and safetensors I/O."""
import hashlib
from pathlib import Path
import tempfile
from unittest import TestCase
from unittest.mock import patch

import torch
from safetensors.torch import load_file, save_file
from moe_am import adapters as model_adapters
from moe_am import coarse1000_layer1_supplement as supplement
from moe_am import coarse1000_layer1_worker as old
from moe_am import coarse_1000_layer1 as study
from moe_am import common
from coarse1000_resume_v2 import real_adapter, resume


def raw(tensor):
    return tensor.contiguous().view(torch.uint8).numpy().tobytes()


class AdapterIntegrationTests(TestCase):
    def test_real_tensor_old_receipt_short_variant_commit_resume_and_embedding_failure(self):
        """No model or GPU: preserve the exact per-step bits across real files."""
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp); legacy=base/'supplement'/'build_keys'; build=base/'build.json'
            build.write_text('{}')
            (base/'run_config.json').write_text('{}')
            embedding=torch.nn.Embedding(186,2048,dtype=torch.bfloat16)
            with torch.no_grad():
                embedding.weight.zero_(); embedding.weight[185].fill_(0.25)
            class Model:
                def get_input_embeddings(self): return embedding
            model=Model()
            e=embedding(torch.tensor([185])).detach().contiguous()
            old_key=torch.full((64,),0.25,dtype=torch.float32)
            later_keys=torch.stack([old_key, torch.full((64,),0.5,dtype=torch.float32)])
            first={'id':'legacy','n_decode':2,'trace_sha256':'1'*64}
            second={'id':'short','n_decode':2,'trace_sha256':'2'*64}
            config={'identity':'a'*64,'input_manifest_sha256':{str(build):common.sha_file(build)}}
            job={'stage':'supplement','identity':'a'*64,'lease_path':'/fake'}
            def coords(row, guard):
                guard(); return torch.arange(row['n_decode'],dtype=torch.int64),torch.full((row['n_decode'],),185,dtype=torch.int64)
            def redirect(path):
                return base if str(path)=='/opt/moe/data/results/deepseek_coarse1000_layer1_v1' else Path(path)
            with patch.object(old,'ROOT',base), patch.object(old,'BUILD',build), \
                 patch.object(old,'validate_job',return_value=config), patch.object(study,'verify_config',return_value=config), \
                 patch.object(study,'completed',return_value=True), patch.object(study,'budget'), \
                 patch.object(old,'manifests',return_value=({'traces':[first,second]},{})), \
                 patch.object(common,'check_lease'), patch.object(supplement,'check_lease'), \
                 patch.object(supplement,'Path',side_effect=redirect), \
                 patch.object(old,'_source_coordinates',side_effect=coords), \
                 patch.object(model_adapters,'input_device',return_value='cpu'):
                binding=old.identity(job,'build_keys')
                sha=torch.tensor([list(hashlib.sha256(raw(e)).digest())],dtype=torch.uint8)
                legacy_payload={'decode_steps':torch.arange(2,dtype=torch.int64),
                    'input_token_ids':torch.full((2,),185,dtype=torch.int64),
                    'keys_a1':torch.stack([old_key,old_key]),'flags_1':torch.full((2,),85,dtype=torch.uint8),
                    'embedding_new_ids':torch.tensor([185],dtype=torch.int64),
                    'embedding_new_keys':old_key.unsqueeze(0),'embedding_sha256':sha}
                supplement.commit_request(legacy,'legacy',binding,legacy_payload,lease='/fake',
                                          budget=lambda _:None,save_tensor=save_file)
                rows, new_binding, cb=real_adapter.adapters(job,model,None,core_path=Path(resume.__file__),
                    adapter_path=Path(real_adapter.__file__),source_binding={'source':'sha'})
                old_data=cb['load_legacy_verified'](first)
                self.assertEqual(old_data['input_token_ids'],[185,185])
                tid,embedding_sha,key=old_data['embedding_first_occurrences'][0]
                self.assertEqual((tid,embedding_sha,key),(185,hashlib.sha256(raw(e)).digest(),raw(old_key)))
                catalog={185:(embedding_sha,key)}
                output={'embedding':e.repeat(2,1),'keys_a1':torch.stack([old_key,old_key]),
                        'keys_e1':later_keys,'flags_1':torch.full((2,),85,dtype=torch.uint8),
                        'decode_steps':torch.arange(2,dtype=torch.int64),
                        'input_token_ids':torch.full((2,),185,dtype=torch.int64)}
                with patch.object(old,'source_request',return_value=(object(),{})), \
                     patch.object(supplement,'replay_request',return_value=output):
                    payload,diagnostics=resume.late_request(second,cb['replay'],cb['checkpoint_embedding'],catalog,cb['guard'])
                    self.assertEqual(payload['keys_e1'],(raw(old_key),raw(later_keys[1])))
                    self.assertTrue(diagnostics[0]['fp32_bitwise_equal'])
                    self.assertFalse(diagnostics[1]['fp32_bitwise_equal'])
                    committed=cb['publish_exclusive'](second,new_binding,payload,diagnostics)
                    self.assertEqual(cb['load_committed'](second,new_binding),committed)
                    stored=next((base/'supplement'/'build_keys_v2').glob('*.safetensors'))
                    self.assertTrue(torch.equal(load_file(str(stored))['keys_e1'],later_keys))
                    output['embedding']=e.repeat(2,1); output['embedding'][0,0]=1
                    with self.assertRaises(resume.EmbeddingMismatch):
                        resume.late_request(second,cb['replay'],cb['checkpoint_embedding'],catalog,cb['guard'])
